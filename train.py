"""
这个训练脚本可以用于：
- 单 GPU 调试模式
- 多 GPU 分布式训练（DDP）
- 多机多卡训练

示例：
单 GPU:
  python train.py --batch_size=32 --compile=False

单机 4 卡 DDP:
  torchrun --standalone --nproc_per_node=4 train.py

两机 8 卡（每机 4 卡）：
  主节点:
  torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
  从节点:
  torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
（如果没有 Infiniband 互联，需设置 NCCL_IB_DISABLE=1）
"""

import os
import time
import math
import pickle
import json
from contextlib import nullcontext

# 导入 loss 曲线绘制函数（训练结束后自动生成曲线图）
from plot_loss import plot_loss_from_log

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
# 默认配置：这些参数控制训练的所有方面，可以通过命令行或 configurator.py 覆盖
# 默认配置为训练一个 124M 参数的 GPT-2 模型（12层，768维，12头）

# 输入/输出
out_dir = 'out'                      # 检查点保存目录
eval_interval = 2000                 # 每多少步评估一次验证损失
log_interval = 1                     # 每多少步打印一次训练日志
eval_iters = 200                     # 评估时平均多少个批次的损失
eval_only = False                    # 如果为 True，只评估一次就退出
always_save_checkpoint = True        # 每次评估后都保存检查点（即使验证损失没下降）
init_from = 'scratch'                # 可选: 'scratch'（从头） / 'resume'（续训） / 'gpt2*'（加载预训练）
log_loss_file = 'loss_log.jsonl'     # loss 记录文件（每行一个 JSON）

# wandb 日志（默认关闭）
wandb_log = False
wandb_project = 'owt'
wandb_run_name = 'gpt2'

# 数据
dataset = 'openwebtext'              # 数据集名称（对应 data/ 下的子目录）
gradient_accumulation_steps = 5 * 8  # 梯度累积步数，用于模拟更大的批次
batch_size = 12                      # 微批次大小（实际每个 GPU 每次前向的样本数）
block_size = 1024                    # 上下文长度（每次看多少个 token）

# 模型架构
n_layer = 12                         # Transformer 层数
n_head = 12                          # 多头注意力头数
n_embd = 768                         # 嵌入维度
dropout = 0.0                        # Dropout 比率（预训练时通常为0，微调时可用0.1+）
bias = False                         # LayerNorm 和 Linear 层是否使用偏置（GPT-2 不用）

# AdamW 优化器
learning_rate = 6e-4                 # 最大学习率
max_iters = 600000                   # 总训练步数
weight_decay = 1e-1                  # 权重衰减系数
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0                      # 梯度裁剪阈值（设为0则禁用）

# 学习率衰减（余弦退火 + 预热）
decay_lr = True
warmup_iters = 2000                  # 预热步数（线性上升）
lr_decay_iters = 600000              # 衰减总步数（通常等于 max_iters）
min_lr = 6e-5                        # 最小学习率（通常为 learning_rate/10）

# DDP 设置
backend = 'nccl'                     # 分布式后端

# 系统
device = 'cuda'                      # 训练设备（cpu / cuda / mps）
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
                                     # 数据类型：float32 / bfloat16 / float16
compile = True                       # 是否使用 torch.compile 加速（PyTorch 2.0+）

# 下面的代码会收集上面定义的所有可覆盖参数，然后执行 configurator.py 来解析命令行覆盖
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read())   # 从命令行或配置文件读取覆盖值
config = {k: globals()[k] for k in config_keys}  # 保存最终配置用于日志
# -----------------------------------------------------------------------------

# -------------------- 分布式训练环境初始化 --------------------
ddp = int(os.environ.get('RANK', -1)) != -1   # 检查是否在 DDP 环境下运行
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ['RANK'])          # 全局进程编号
    ddp_local_rank = int(os.environ['LOCAL_RANK'])  # 本机 GPU 编号
    ddp_world_size = int(os.environ['WORLD_SIZE'])  # 总进程数
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0              # 只有 rank 0 负责日志和保存检查点
    seed_offset = ddp_rank                      # 每个进程使用不同的随机种子
    # 调整梯度累积步数，使得总体批次大小在 DDP 下保持不变
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    master_process = True
    seed_offset = 0
    ddp_world_size = 1

# 打印每次迭代实际处理的 token 数量（用于估算 MFU）
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")

if master_process:
    os.makedirs(out_dir, exist_ok=True)

# 设置随机种子和 TF32 加速（Ampere GPU 适用）
torch.manual_seed(1337 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# 根据设备类型选择自动混合精度上下文
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# -------------------- 数据加载器 --------------------
data_dir = os.path.join('data', dataset)

def get_batch(split):
    """
    从训练或验证集随机采样一个批次的数据。
    使用 np.memmap 直接映射二进制文件，避免一次性读入内存。
    返回 x (输入序列) 和 y (目标序列，即 x 向右偏移一位)。
    """
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    else:
        data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    # 随机选择 batch_size 个起始位置
    ix = torch.randint(len(data) - block_size, (batch_size,))
    # 构造输入 x 和标签 y
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    # 将数据移至设备（支持异步传输）
    if device_type == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# -------------------- 模型初始化 --------------------
iter_num = 0
best_val_loss = 1e9

# 尝试从 meta.pkl 读取词汇表大小
meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

# 构建模型参数（初始值来自命令行/配置文件）
model_args = dict(
    n_layer=n_layer,
    n_head=n_head,
    n_embd=n_embd,
    block_size=block_size,
    bias=bias,
    vocab_size=None,
    dropout=dropout
)

if init_from == 'scratch':
    # ---- 从头训练 ----
    print("Initializing a new model from scratch")
    if meta_vocab_size is None:
        print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)

elif init_from == 'resume':
    # ---- 从检查点恢复 ----
    print(f"Resuming training from {out_dir}")
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    # 强制使用检查点中的模型架构参数（防止配置不一致）
    checkpoint_model_args = checkpoint['model_args']
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint_model_args[k]
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    # 加载权重（移除可能的前缀 _orig_mod.）
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']

elif init_from.startswith('gpt2'):
    # ---- 从 OpenAI GPT-2 预训练权重初始化（微调场景） ----
    print(f"Initializing from OpenAI GPT-2 weights: {init_from}")
    override_args = dict(dropout=dropout)
    model = GPT.from_pretrained(init_from, override_args)
    # 更新 model_args 以匹配加载的模型
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = getattr(model.config, k)

# 如果指定的 block_size 小于模型默认值，进行裁剪（模型外科手术，减少上下文长度）
if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args['block_size'] = block_size

model.to(device)

# -------------------- 优化器和梯度缩放器 --------------------
# 用于 float16 训练的梯度缩放
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

# 配置优化器（AdamW，支持权重衰减）
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None  # 释放内存

# -------------------- 编译模型（PyTorch 2.0） --------------------
if compile:
    print("compiling the model... (takes a ~minute)")
    unoptimized_model = model
    model = torch.compile(model)   # 在 GPU 上可显著加速

# -------------------- 分布式数据并行包装 --------------------
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

# -------------------- 评估函数 --------------------
@torch.no_grad()
def estimate_loss():
    """
    在训练集和验证集上分别计算平均损失，用于监控过拟合。
    """
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# -------------------- 学习率调度器（余弦退火 + 预热） --------------------
def get_lr(it):
    """
    根据当前迭代步数计算学习率：
    - 前 warmup_iters 步线性上升
    - 之后余弦衰减到 min_lr
    """
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

# -------------------- wandb 日志（可选） --------------------
if wandb_log and master_process:
    import wandb
    wandb.init(project=wandb_project, name=wandb_run_name, config=config)

# -------------------- 主训练循环 --------------------
X, Y = get_batch('train')   # 预先获取第一个批次
t0 = time.time()
local_iter_num = 0          # 当前进程的迭代计数（用于 MFU 估计）
raw_model = model.module if ddp else model   # 解包 DDP 以获取原始模型
running_mfu = -1.0

while True:
    # 1. 设置当前学习率
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # 2. 定期评估损失并保存检查点
    if iter_num % eval_interval == 0 and master_process:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        # 记录 loss 到文件
        loss_record = {
            "iter": iter_num,
            "train_loss": round(losses['train'].item(), 4),
            "val_loss": round(losses['val'].item(), 4),
            "lr": round(lr, 8),
        }
        with open(os.path.join(out_dir, log_loss_file), 'a', encoding='utf-8') as lf:
            lf.write(json.dumps(loss_record, ensure_ascii=False) + '\n')
        if wandb_log:
            wandb.log({
                "iter": iter_num,
                "train/loss": losses['train'],
                "val/loss": losses['val'],
                "lr": lr,
                "mfu": running_mfu*100,
            })
        # 如果验证损失降低或 always_save_checkpoint 为 True，则保存检查点
        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses['val']
            if iter_num > 0:
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': config,
                }
                print(f"saving checkpoint to {out_dir}")
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
    if iter_num == 0 and eval_only:
        break

    # 3. 梯度累积循环（多个微批次）
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            # DDP 下只在最后一个微批次同步梯度，提高通信效率
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps   # 缩放损失，使得累积后的梯度相当于一个大批次
        # 异步预取下一个批次（重叠计算和 I/O）
        X, Y = get_batch('train')
        # 反向传播（支持 float16 梯度缩放）
        scaler.scale(loss).backward()

    # 4. 梯度裁剪
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    # 5. 优化器更新
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)   # 释放梯度内存

    # 6. 计时与日志输出
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        # 还原真实损失（未缩放）
        lossf = loss.item() * gradient_accumulation_steps
        # 从第5步开始估计 MFU（Model FLOPs Utilization）
        if local_iter_num >= 5:
            mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
        # 记录每步的 loss 到文件（用于细粒度曲线）
        step_record = {
            "iter": iter_num,
            "step_loss": round(lossf, 4),
            "lr": round(lr, 8),
        }
        with open(os.path.join(out_dir, log_loss_file), 'a', encoding='utf-8') as lf:
            lf.write(json.dumps(step_record, ensure_ascii=False) + '\n')

    iter_num += 1
    local_iter_num += 1

    # 7. 终止条件
    if iter_num > max_iters:
        break

# -------------------- 训练结束：自动生成 loss 曲线图 --------------------
if master_process:
    try:
        # 自动生成带时间戳的唯一文件名，不同训练结果互不覆盖
        saved_path = plot_loss_from_log(log_dir=out_dir)
        print(f"训练完成！loss 曲线图已保存至: {saved_path}")
    except Exception as e:
        print(f"生成 loss 曲线图时出错: {e}")

# 分布式训练结束清理
if ddp:
    destroy_process_group()