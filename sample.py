"""
从训练好的模型中采样生成文本
"""
import os
import pickle
from contextlib import nullcontext
import torch
import tiktoken  # OpenAI 的 BPE 分词器，用于 GPT-2 编码/解码
import re         # 新增导入，用于正则表达式
from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
# 超参数配置（可通过 configurator.py 从命令行或配置文件覆盖）
init_from = 'resume'          # 模型初始化方式：'resume'（从 out_dir 恢复检查点）或 GPT-2 变体（如 'gpt2-xl'）
out_dir = 'out'               # 输出目录（仅当 init_from='resume' 时有效）
start = "\n"                  # 起始提示文本，也可设为 "FILE:prompt.txt" 等；支持 "FILE:文件路径" 格式从文件读取
num_samples = 10              # 生成的样本数量
max_new_tokens = 500          # 每个样本生成的最大 token 数
temperature = 0.8             # 采样温度：1.0=不变，<1.0=更确定，>1.0=更随机
top_k = 200                   # top-k 采样：仅保留概率最高的 k 个 token，其余置零
seed = 1337                   # 随机种子，确保结果可复现
device = 'cuda'               # 运行设备：'cpu'、'cuda'、'cuda:0'、'cuda:1' 等
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'  # 精度类型：'float32'、'bfloat16' 或 'float16'
compile = False               # 是否使用 PyTorch 2.0 编译模型以加速推理
exec(open('configurator.py').read())  # 从命令行或配置文件覆盖上述超参数
# -----------------------------------------------------------------------------

# 设置随机种子，确保可复现性
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
# 启用 TF32 精度加速矩阵运算（在 Ampere 架构 GPU 上有效）
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# 判断设备类型，用于后续的自动混合精度上下文
device_type = 'cuda' if 'cuda' in device else 'cpu'
# 根据 dtype 字符串获取对应的 PyTorch 数据类型
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
# 创建自动混合精度上下文（CPU 上使用空上下文）
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# 模型加载
if init_from == 'resume':
    # 从指定目录恢复训练好的模型检查点
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    # 从检查点中读取模型配置参数并创建模型
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    # 加载模型权重，并处理 torch.compile 可能添加的 '_orig_mod.' 前缀
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            # 去除前缀后重新插入状态字典
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
elif init_from.startswith('gpt2'):
    # 从预训练的 GPT-2 模型初始化（如 'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'）
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))

# 切换到评估模式（关闭 dropout 等训练专用层）
model.eval()
model.to(device)
if compile:
    # 使用 PyTorch 2.0 的 torch.compile 加速推理（可选）
    model = torch.compile(model)

# 尝试加载数据集的元数据（字符到索引的映射），用于自定义编码/解码
load_meta = False
tokenizer_type = None  # 记录分词器类型

if init_from == 'resume' and 'config' in checkpoint and 'dataset' in checkpoint['config']:
    # 较旧的检查点可能没有这些字段
    meta_path = os.path.join('data', checkpoint['config']['dataset'], 'meta.pkl')
    load_meta = os.path.exists(meta_path)
    if load_meta:
        print(f"正在从 {meta_path} 加载元数据...")
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        tokenizer_type = meta.get('tokenizer_type', 'unknown')

# 根据分词器类型选择编码/解码方式
if tokenizer_type == 'tiktoken_gpt2':
    # GPT-2 标准分词器（使用 tiktoken）
    print("使用 GPT-2 标准分词器 (tiktoken)...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"\n"})
    decode = lambda l: enc.decode(l)
elif load_meta and 'stoi' in meta and 'itos' in meta:
    # 自定义字符级或 BPE 分词器（如 BPE_sql）
    print(f"使用自定义分词器从 {meta_path}...")
    stoi, itos = meta['stoi'], meta['itos']

    # ========== 修正后的 BPE 编码函数 ==========
    # 使用与 prepare_bpe.py 完全相同的正则表达式（包含 \s+ 捕获空白）
    TOKEN_REGEX = r"'[s']|[\w]+|\s+|[^\w\s]"

    def encode_bpe_custom(text):
        """
        BPE 编码：将文本转换为 token ID 序列
        使用与 prepare_bpe.py 完全相同的贪心合并逻辑
        """
        # 1. 按正则分割为初始 token 字符串（包括空格、标点等）
        word_tokens = re.findall(TOKEN_REGEX, text, re.UNICODE)
        all_token_strings = []

        for token_str in word_tokens:
            # 将每个单词拆分为字符列表
            chars = list(token_str)
            # 贪心合并：能合并就合并
            merged = True
            while merged:
                merged = False
                new_chars = []
                i = 0
                while i < len(chars):
                    if i < len(chars) - 1:
                        pair = chars[i] + chars[i+1]
                        if pair in stoi:      # 合并后的词在词表中
                            new_chars.append(pair)
                            i += 2
                            merged = True
                        else:
                            new_chars.append(chars[i])
                            i += 1
                    else:
                        new_chars.append(chars[i])
                        i += 1
                chars = new_chars
            all_token_strings.extend(chars)

        # 2. 将所有 token 字符串转换为整数 ID，未知 token 用 0 代替（与训练时一致）
        return [stoi.get(t, 0) for t in all_token_strings]

    encode = encode_bpe_custom
    decode = lambda l: ''.join([itos[i] for i in l])
else:
    # 未找到 meta.pkl 或无法加载，默认使用 GPT-2 的 BPE 编码
    print("未找到 meta.pkl，默认使用 GPT-2 编码...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"\n"})
    decode = lambda l: enc.decode(l)

# 编码起始提示文本
if start.startswith('FILE:'):
    # 支持从文件读取提示文本（格式：'FILE:文件路径'）
    with open(start[5:], 'r', encoding='utf-8') as f:
        start = f.read()
# 将提示文本编码为 token ID 序列
start_ids = encode(start)
# 转换为 PyTorch 张量，添加 batch 维度 [1, seq_len]
x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

# 执行文本生成
with torch.no_grad():       # 关闭梯度计算，节省内存和计算
    with ctx:               # 自动混合精度上下文
        for k in range(num_samples):
            # 调用模型生成文本
            y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
            # 解码并打印生成的文本
            print(decode(y[0].tolist()))
            print('---------------')