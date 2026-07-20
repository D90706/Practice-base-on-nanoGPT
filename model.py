"""
GPT 语言模型的完整定义，所有代码均包含在此单个文件中。
参考：
1) OpenAI 官方发布的 GPT-2 TensorFlow 实现：
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers 的 PyTorch 实现：
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


class LayerNorm(nn.Module):
    """带有可选偏置的 LayerNorm。PyTorch 原生不支持简单的 bias=False。"""

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))          # 缩放参数
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None  # 偏置参数（可选）

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    """因果自注意力机制（掩码自注意力），确保每个位置只能关注到其左侧的位置。"""

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # 对所有注意力头进行 key、query、value 的线性投影（批处理方式）
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # 输出投影
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # 正则化（dropout）
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head          # 注意力头数
        self.n_embd = config.n_embd          # 嵌入维度
        self.dropout = config.dropout        # dropout 比率
        # Flash Attention 需要 PyTorch >= 2.0，可大幅加速 GPU 计算
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("警告：使用慢速注意力。Flash Attention 需要 PyTorch >= 2.0")
            # 因果掩码，确保注意力只应用于输入序列的左侧位置
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()  # 批次大小、序列长度、嵌入维度 (n_embd)

        # 计算所有注意力头的 query、key、values，并将头维度移到批次维度之后
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

        # 因果自注意力：(B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # 使用 Flash Attention CUDA 内核的高效注意力计算
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=None,
                dropout_p=self.dropout if self.training else 0,
                is_causal=True
            )
        else:
            # 手动实现注意力机制
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        # 重新组合所有注意力头的输出
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # 输出投影
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """前馈神经网络（多层感知机），包含两层线性变换和 GELU 激活函数。"""

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)   # 升维
        self.gelu = nn.GELU()                                                         # GELU 激活
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)  # 降维
        self.dropout = nn.Dropout(config.dropout)                                     # dropout 正则化

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """Transformer 解码器块：层归一化 -> 自注意力 -> 残差连接 -> 层归一化 -> MLP -> 残差连接。"""

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)   # 第一个层归一化
        self.attn = CausalSelfAttention(config)                   # 因果自注意力
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)   # 第二个层归一化
        self.mlp = MLP(config)                                    # 前馈神经网络

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))  # 自注意力 + 残差连接
        x = x + self.mlp(self.ln_2(x))   # MLP + 残差连接
        return x


@dataclass
class GPTConfig:
    """GPT 模型的超参数配置。"""
    block_size: int = 1024          # 最大序列长度（上下文窗口）
    vocab_size: int = 50304         # GPT-2 词表大小 50257，向上填充到 64 的倍数以提高效率
    n_layer: int = 12               # Transformer 层数
    n_head: int = 12                # 注意力头数
    n_embd: int = 768               # 嵌入维度
    dropout: float = 0.0            # dropout 比率
    bias: bool = True               # True: Linear 和 LayerNorm 使用偏置（如 GPT-2）；False: 略好且更快


class GPT(nn.Module):
    """GPT 语言模型主类。"""

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        # Transformer 主体结构
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),   # 词元嵌入
            wpe=nn.Embedding(config.block_size, config.n_embd),   # 位置嵌入
            drop=nn.Dropout(config.dropout),                       # 嵌入 dropout
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),  # Transformer 块列表
            ln_f=LayerNorm(config.n_embd, bias=config.bias),      # 最终层归一化
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)  # 语言模型头

        # 权重绑定：词嵌入与输出层共享权重
        # 使用 torch.compile() 时可能会产生一些警告，目前看来无害
        self.transformer.wte.weight = self.lm_head.weight  # https://paperswithcode.com/method/weight-tying

        # 初始化所有权重
        self.apply(self._init_weights)
        # 对残差投影应用特殊缩放初始化（参考 GPT-2 论文）
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        # 打印模型参数量
        print("模型参数量: %.2fM" % (self.get_num_params() / 1e6,))

    def get_num_params(self, non_embedding=True):
        """
        返回模型参数量。
        默认排除位置嵌入（non_embedding=True）。
        词嵌入虽然共享但实际用作输出层权重，因此包含在内。
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        """权重初始化函数。"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        前向传播。
        idx: 输入序列索引，形状 (b, t)
        targets: 目标序列索引（可选），用于计算损失
        返回: (logits, loss)
        """
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, \
            f"无法处理长度为 {t} 的序列，块大小仅为 {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device)  # 位置索引，形状 (t)

        # GPT 模型前向传播
        tok_emb = self.transformer.wte(idx)      # 词元嵌入，形状 (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos)      # 位置嵌入，形状 (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)  # 嵌入求和 + dropout
        for block in self.transformer.h:          # 逐层通过 Transformer 块
            x = block(x)
        x = self.transformer.ln_f(x)              # 最终层归一化

        if targets is not None:
            # 如果有目标值，计算交叉熵损失
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
        else:
            # 推理时优化：只对最后一个位置计算 lm_head
            logits = self.lm_head(x[:, [-1], :])  # 使用 [-1] 保留时间维度
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        """
        模型手术：减小块大小（序列长度）。
        例如加载 GPT-2 预训练检查点（块大小 1024）后，
        想用于更小的模型时可以裁剪。
        """
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:, :, :block_size, :block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        """
        从 HuggingFace 加载预训练的 GPT-2 模型权重。
        model_type: 'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl' 之一
        override_args: 可覆盖的参数（目前仅支持 dropout）
        """
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {}  # 默认为空字典
        # 目前仅允许覆盖 dropout
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("正在从预训练模型加载权重: %s" % model_type)

        # 根据模型类型确定 n_layer、n_head 和 n_embd
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),   # 124M 参数
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024),  # 350M 参数
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280),  # 774M 参数
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600),  # 1558M 参数
        }[model_type]
        print("强制设置 vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257   # GPT 模型检查点固定为 50257
        config_args['block_size'] = 1024    # GPT 模型检查点固定为 1024
        config_args['bias'] = True          # GPT 模型检查点固定为 True
        # 如果需要，覆盖 dropout 率
        if 'dropout' in override_args:
            print(f"覆盖 dropout 率为 {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # 创建从零初始化的 minGPT 模型
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')]  # 丢弃掩码/缓冲区，非参数

        # 初始化 HuggingFace/transformers 模型
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # 复制权重，确保所有参数名称和形状对齐
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')]  # 忽略缓冲区
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')]         # 忽略掩码
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight',
                      'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # OpenAI 检查点使用 Conv1D 模块，而我们使用普通的 Linear，
        # 因此导入时需要转置这些权重
        assert len(sd_keys_hf) == len(sd_keys), \
            f"键数量不匹配: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # Conv1D 权重的特殊处理：需要转置
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # 其他参数直接复制
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        """
        配置优化器（AdamW），对 2D 参数应用权重衰减，对 1D 参数（偏置、层归一化）不应用。
        """
        # 获取所有候选参数
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # 过滤掉不需要梯度的参数
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # 创建优化组：2D 参数（权重矩阵+嵌入）应用权重衰减，1D 参数（偏置+层归一化）不应用
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"应用权重衰减的参数张量数: {len(decay_params)}，共 {num_decay_params:,} 个参数")
        print(f"不应用权重衰减的参数张量数: {len(nodecay_params)}，共 {num_nodecay_params:,} 个参数")
        # 创建 AdamW 优化器，如果可用则使用融合版本
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"使用融合版 AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """
        估计模型 FLOPs 利用率（MFU），以 A100 bfloat16 峰值 FLOPS 为单位。
        参考 PaLM 论文附录 B：https://arxiv.org/abs/2204.02311
        """
        # 首先估计每次迭代的 FLOPs 数量
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        flops_per_token = 6 * N + 12 * L * H * Q * T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # 计算实际 FLOPs 吞吐量占 A100 bfloat16 峰值 FLOPs 的比例
        flops_achieved = flops_per_iter * (1.0 / dt)  # 每秒 FLOPs
        flops_promised = 312e12  # A100 GPU bfloat16 峰值 FLOPs 为 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        给定条件序列 idx（形状为 (b, t) 的 LongTensor），
        自回归生成 max_new_tokens 个新词元，每次将预测结果反馈回模型。
        通常需要先将模型设置为 model.eval() 模式。
        """
        for _ in range(max_new_tokens):
            # 如果序列上下文过长，裁剪到 block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size \
                else idx[:, -self.config.block_size:]
            # 前向传播获取 logits
            logits, _ = self(idx_cond)
            # 取最后一步的 logits 并按温度缩放
            logits = logits[:, -1, :] / temperature
            # 可选：只保留概率最高的 top_k 个选项
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # softmax 转换为概率分布
            probs = F.softmax(logits, dim=-1)
            # 从分布中采样
            idx_next = torch.multinomial(probs, num_samples=1)
            # 将采样结果追加到序列中继续
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
