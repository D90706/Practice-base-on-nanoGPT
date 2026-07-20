"""
GPT2_BPE.py
===========
GPT-2 标准分词器（Byte-level BPE）实现与数据预处理

功能：
  1. 使用 OpenAI 预训练的 GPT-2 分词器
  2. 将语料编码为 GPT-2 格式的 train.bin/val.bin
  3. 保存 meta.pkl 元数据文件

与自定义 BPE 分词器（prepare_bpe.py）的关键区别：
  1. 基于字节（Byte-level）而非字符级
  2. 词表大小固定为 49406（OpenAI 预定义）
  3. 完全确定性，不依赖训练语料
  4. 支持所有 UTF-8 字符，无需担心未知字符

参考：
  1. OpenAI GPT-2 的 tokenizer 实现
     https://github.com/openai/gpt-2/blob/master/src/tokenizer.py
  2. 自定义 BPE 分词器
     data/BPE_sql/prepare_bpe.py
"""

import os
import pickle
import json
import re
import random
import sys
import unicodedata
from collections import Counter, defaultdict
import numpy as np
import tiktoken

# ========== 配置路径和参数 ==========
# 从命令行或环境变量获取输入/输出路径
INPUT_TXT = os.path.join(os.path.dirname(__file__), 'extracted_sql_only.txt')
OUTPUT_DIR = os.path.dirname(__file__)

# 数据集划分比例
TRAIN_RATIO = 0.9

# ========== GPT-2 标准配置 ==========
# 词表大小（固定）
# GPT-2 原始词表: 49406
# tiktoken 实际词表: 50257 (包含所有 token ID 0-50256)
# 项目兼容值: 50304 (50257 向上取整到 8 的倍数)
VOCAB_SIZE = 50257

# 特殊 token（使用字符串常量，避免实际换行）
ENDOFTEXT = "\n"  # GPT-2 的 end-of-text token
PADDING = "<|padding|>"


# ========== 1. 基础编码器（UTF-8 字节编码）==========
class ByteEncoder:
    """
    GPT-2 的字节编码器
    将字符转换为 UTF-8 字节序列，每个字节映射到一个整数 ID
    """
    
    def __init__(self):
        # 创建字节到整数的映射
        self.byte_encoder = {}
        self.byte_decoder = {}
        
        # 初始映射：所有字节值 0-255
        for i in range(256):
            self.byte_encoder[i] = chr(i) if i != 92 and i != 96 else f"\\{i:04d}"
            self.byte_decoder[chr(i) if i != 92 and i != 96 else f"\\{i:04d}"] = i
        
        # 处理特殊字符（反引号和反斜杠）
        for i in [92, 96]:
            self.byte_encoder[i] = f"\\{i:04d}"
            self.byte_decoder[f"\\{i:04d}"] = i
    
    def encode(self, text: str) -> str:
        """
        将字符串编码为字节序列（空格分隔的十六进制字符串）
        用于后续 BPE 合并
        """
        return ' '.join([str(b) for b in text.encode('utf-8')])
    
    def decode(self, text: str) -> str:
        """
        将字节序列解码为字符串
        """
        return bytes([int(b) for b in text.split()]).decode('utf-8')


# ========== 2. GPT-2 分词器类 ==========
class GPT2Tokenizer:
    """
    GPT-2 标准分词器
    
    使用 Byte-level BPE 算法：
    1. 将文本编码为 UTF-8 字节序列
    2. 在字节级别进行 BPE 合并
    3. 输出 token ID 序列
    
    与自定义 BPE 的区别：
    - 词表大小：49406（固定）vs 可配置（约 3000）
    - 初始分词：字节级别 vs 正则表达式
    - 未知字符：所有 UTF-8 字节都有表示 vs 可能丢失
    """
    
    def __init__(self, merges_path=None):
        """
        初始化分词器
        
        参数:
            merges_path: 合并规则文件路径（JSON 格式）
                        如果为 None，使用预定义的合并规则
        """
        self.encoder = None
        self.decoder = None
        self.merges = {}  # {pair: rank}  字符对 -> 合并优先级
        
        if merges_path and os.path.exists(merges_path):
            self.load_merges(merges_path)
        else:
            # 使用 tiktoken 库加载预训练的 GPT-2 分词器
            try:
                self.enc = tiktoken.get_encoding("gpt2")
                self.encoder = self.enc.encode
                self.decoder = self.enc.decode
            except ImportError:
                raise ImportError(
                    "请先安装 tiktoken 库：pip install tiktoken\n"
                    "或者提供合并规则文件路径"
                )
    
    def load_merges(self, merges_path: str):
        """
        从 JSON 文件加载合并规则
        
        文件格式：
        {
            "merges": [
                ["a", "b"],
                ["ab", "c"],
                ...
            ]
        }
        """
        with open(merges_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        merges_list = data.get('merges', [])
        
        # 构建合并字典：pair -> rank
        self.merges = {}
        for rank, (first, second) in enumerate(merges_list):
            self.merges[(first, second)] = rank
        
        print(f"加载了 {len(self.merges)} 条合并规则")
    
    def save_merges(self, merges_path: str):
        """
        保存合并规则到 JSON 文件
        """
        merges_list = [list(pair) for pair in self.merges.keys()]
        data = {"merges": merges_list}
        
        with open(merges_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"合并规则已保存到: {merges_path}")
    
    def encode(self, text: str) -> list:
        """
        编码：将文本转换为 token ID 序列
        
        参数:
            text: 输入文本字符串
        
        返回:
            token_ids: token ID 列表
        """
        if self.encoder:
            # 使用 tiktoken 编码
            return self.encoder(text)
        else:
            # 使用自定义合并规则编码
            return self._encode_custom(text)
    
    def _encode_custom(self, text: str) -> list:
        """
        使用自定义合并规则编码（备用方法）
        """
        # 1. 字节编码
        byte_enc = ByteEncoder()
        byte_text = byte_enc.encode(text)
        
        # 2. 初始 token 分割（空格分隔的字节值）
        tokens = byte_text.split()
        
        # 3. 应用 BPE 合并
        merged = True
        while merged:
            merged = False
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1:
                    pair = (tokens[i], tokens[i+1])
                    if pair in self.merges:
                        # 合并为新的 token（这里简化处理）
                        new_tokens.append(tokens[i] + tokens[i+1])
                        i += 2
                        merged = True
                    else:
                        new_tokens.append(tokens[i])
                        i += 1
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        
        # 4. 映射到 ID（简化版本，实际需要完整的词表）
        # 这里仅作为示例，实际使用 tiktoken 更可靠
        raise NotImplementedError("建议使用 tiktoken 库进行编码")
    
    def decode(self, token_ids: list) -> str:
        """
        解码：将 token ID 序列还原为文本
        
        参数:
            token_ids: token ID 列表
        
        返回:
            还原后的文本字符串
        """
        if self.decoder:
            # 使用 tiktoken 解码
            return self.decoder(token_ids)
        else:
            raise NotImplementedError("请使用 tiktoken 库进行解码")
    
    def encode_ids(self, text: str) -> list:
        """
        编码为整数 ID 列表（别名方法）
        """
        return self.encode(text)
    
    def decode_ids(self, token_ids: list) -> str:
        """
        解码整数 ID 列表为文本（别名方法）
        """
        return self.decode(token_ids)


# ========== 3. BPE 训练函数（可选）==========
def train_bpe(corpus_files: list, vocab_size: int = 49406, num_iterations: int = 1000):
    """
    训练 GPT-2 风格的 BPE 分词器
    
    注意：GPT-2 的官方分词器使用预定义的合并规则，
    此函数用于从自定义语料训练类似的 BPE 分词器。
    
    参数:
        corpus_files: 训练语料文件列表
        vocab_size: 目标词表大小
        num_iterations: 最大合并迭代次数
    
    返回:
        tokenizer: 训练好的分词器对象
    """
    # 读取所有语料
    corpus = ""
    for file in corpus_files:
        if os.path.exists(file):
            with open(file, 'r', encoding='utf-8') as f:
                corpus += f.read()
    
    print(f"语料总长度: {len(corpus):,} 字符")
    
    # 字节编码
    byte_enc = ByteEncoder()
    byte_corpus = byte_enc.encode(corpus)
    
    # 初始 token 分割
    words = byte_corpus.split()
    
    # 统计词频
    word_freq = Counter(words)
    
    print(f"初始唯一 token 数: {len(word_freq)}")
    
    # 迭代合并
    merges = {}
    for i in range(num_iterations):
        if len(word_freq) <= vocab_size:
            break
        
        # 统计相邻 token 对频率
        pairs = Counter()
        for word, freq in word_freq.items():
            tokens = word.split()
            for j in range(len(tokens) - 1):
                pairs[(tokens[j], tokens[j+1])] += freq
        
        if not pairs:
            break
        
        # 找到最频繁的合并对
        most_common_pair = max(pairs, key=pairs.get)
        most_common_count = pairs[most_common_pair]
        
        # 记录合并规则
        merges[most_common_pair] = i
        
        if i % 100 == 0:
            print(f"迭代 {i}: 最频繁合并对 {most_common_pair}, 频率 {most_common_count}")
        
        # 执行合并
        new_word_freq = Counter()
        for word, freq in word_freq.items():
            tokens = word.split()
            new_tokens = []
            j = 0
            while j < len(tokens):
                if j < len(tokens) - 1 and (tokens[j], tokens[j+1]) == most_common_pair:
                    new_tokens.append(tokens[j] + tokens[j+1])
                    j += 2
                else:
                    new_tokens.append(tokens[j])
                    j += 1
            new_word_freq[' '.join(new_tokens)] = freq
        
        word_freq = new_word_freq
    
    print(f"\n训练完成！共 {len(merges)} 条合并规则")
    print(f"最终词表大小: {len(word_freq)}")
    
    # 创建分词器
    tokenizer = GPT2Tokenizer()
    tokenizer.merges = merges
    
    return tokenizer, merges


# ========== 4. 数据预处理函数 ==========
def prepare_data(input_path: str = None, output_dir: str = None):
    """
    使用 GPT-2 分词器预处理语料数据
    
    生成：
      - train.bin: 训练集 token IDs
      - val.bin: 验证集 token IDs
      - meta.pkl: 元数据文件
    
    参数:
        input_path: 输入文本文件路径
        output_dir: 输出目录路径
    
    返回:
        meta: 包含 vocab_size, tokenizer 等信息的字典
    """
    # 使用默认路径
    if input_path is None:
        input_path = INPUT_TXT
    if output_dir is None:
        output_dir = OUTPUT_DIR
    
    # ========== 1. 读取训练语料 ==========
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"找不到输入文件：{input_path}，请检查路径")
    
    with open(input_path, 'r', encoding='utf-8') as f:
        data = f.read()
    
    print(f"语料总长度: {len(data):,} 字符")
    print(f"语料前 200 字符: {repr(data[:200])}")
    
    # ========== 2. 初始化 GPT-2 分词器 ==========
    print("\n初始化 GPT-2 分词器...")
    enc = tiktoken.get_encoding("gpt2")
    
    def encode_gpt2(text: str) -> list:
        """使用 tiktoken 编码文本"""
        return enc.encode(text, allowed_special={"\n"})
    
    def decode_gpt2(ids: list) -> str:
        """使用 tiktoken 解码 token IDs"""
        return enc.decode(ids)
    
    # ========== 3. 划分训练集和验证集 ==========
    print("\n划分训练集和验证集...")
    lines = data.split('\n')
    lines = [line for line in lines if line.strip()]
    
    random.seed(42)
    random.shuffle(lines)
    
    n = len(lines)
    train_lines = lines[:int(n * TRAIN_RATIO)]
    val_lines = lines[int(n * TRAIN_RATIO):]
    
    train_data = '\n'.join(train_lines)
    val_data = '\n'.join(val_lines)
    
    print(f"\n训练集行数: {len(train_lines):,}")
    print(f"验证集行数: {len(val_lines):,}")
    print(f"训练集字符数: {len(train_data):,}")
    print(f"验证集字符数: {len(val_data):,}")
    
    # ========== 4. 编码并保存 ==========
    print("\n编码训练集...")
    train_ids = encode_gpt2(train_data)
    print(f"训练集 token 数: {len(train_ids):,}")
    print(f"训练集前 20 个 token IDs: {train_ids[:20]}")
    
    # 验证解码是否正常
    sample_text = train_data[:100]
    sample_ids = encode_gpt2(sample_text)
    decoded = decode_gpt2(sample_ids)
    print(f"\n编码-解码验证:")
    print(f"原始: {repr(sample_text)}")
    print(f"解码: {repr(decoded)}")
    assert sample_text == decoded, "ERROR: 编码解码不一致！"
    print("OK: 编码解码验证通过！")
    
    print("\n编码验证集...")
    val_ids = encode_gpt2(val_data)
    print(f"验证集 token 数: {len(val_ids):,}")
    print(f"验证集前 20 个 token IDs: {val_ids[:20]}")
    
    # 保存为 .bin 文件
    train_bin = os.path.join(output_dir, 'train.bin')
    val_bin = os.path.join(output_dir, 'val.bin')
    
    train_ids_arr = np.array(train_ids, dtype=np.uint16)
    val_ids_arr = np.array(val_ids, dtype=np.uint16)
    
    train_ids_arr.tofile(train_bin)
    val_ids_arr.tofile(val_bin)
    
    print(f"\n[OK] 训练集已保存: {train_bin}")
    print(f"[OK] 验证集已保存: {val_bin}")
    
    # ========== 5. 保存元数据 ==========
    # GPT-2 分词器不需要 itos/stoi，但保存 tokenizer 信息以便后续使用
    meta = {
        'vocab_size': VOCAB_SIZE,
        'tokenizer_type': 'tiktoken_gpt2',
        'encode': 'tiktoken.encode',
        'decode': 'tiktoken.decode',
        # 记录实际数据中的 token 范围（用于调试）
        'min_token_id': 0,
        'max_token_id': 50256,
    }
    
    meta_pkl = os.path.join(output_dir, 'meta.pkl')
    with open(meta_pkl, 'wb') as f:
        pickle.dump(meta, f)
    
    print(f"[OK] 词表元信息已保存: {meta_pkl}")
    
    # ========== 6. 输出统计信息 ==========
    print("\n" + "=" * 50)
    print("[OK] GPT-2 数据准备完成！")
    print(f"   词表大小: {VOCAB_SIZE}")
    print(f"   训练集: {len(train_ids):,} tokens")
    print(f"   验证集: {len(val_ids):,} tokens")
    print("=" * 50)
    
    return meta


# ========== 5. 测试和示例 ==========
def test_tokenizer():
    """
    测试 GPT-2 分词器的编码-解码功能
    """
    print("=" * 50)
    print("GPT-2 标准分词器测试")
    print("=" * 50)
    
    # 创建分词器
    tokenizer = GPT2Tokenizer()
    
    # 测试文本
    test_texts = [
        "Hello, world!",
        "This is a test sentence.",
        "GPT-2 uses Byte-level BPE tokenization.",
        "你好世界",
        "SQL: SELECT * FROM table WHERE id = 1",
    ]
    
    print("\n--- 编码-解码测试 ---")
    for text in test_texts:
        # 编码
        token_ids = tokenizer.encode(text)
        # 解码
        decoded = tokenizer.decode(token_ids)
        
        print(f"\n原始文本: {repr(text)}")
        print(f"Token IDs: {token_ids[:10]}{'...' if len(token_ids) > 10 else ''}")
        print(f"解码文本: {repr(decoded)}")
        print(f"Token 数量: {len(token_ids)}")
    
    # 统计信息
    print("\n--- 词表信息 ---")
    print(f"词表大小: {VOCAB_SIZE}")
    print(f"特殊 token: {repr(ENDOFTEXT)}, {PADDING}")
    
    # 与自定义 BPE 的对比
    print("\n--- 与自定义 BPE 的对比 ---")
    print("GPT-2 BPE:")
    print("  - 词表大小: 49406（固定）")
    print("  - 初始分词: 字节级别（UTF-8）")
    print("  - 未知字符: 所有 UTF-8 字节都有表示")
    print("  - 确定性: 完全确定，不依赖语料")
    print("\n自定义 BPE:")
    print("  - 词表大小: 可配置（约 3000）")
    print("  - 初始分词: 正则表达式（字符/单词）")
    print("  - 未知字符: 可能丢失或用默认 ID 代替")
    print("  - 确定性: 依赖训练语料")


def main():
    """
    主函数：根据参数选择运行测试或数据预处理
    """
    # 检查命令行参数
    if '--prepare' in sys.argv or '--data' in sys.argv:
        # 运行数据预处理
        print("\n>>> 运行数据预处理模式 <<<\n")
        prepare_data()
    else:
        # 运行测试
        test_tokenizer()


if __name__ == "__main__":
    main()