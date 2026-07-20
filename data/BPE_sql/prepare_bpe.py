"""
prepare_bpe.py
==============
为 SQL 语料训练 BPE（Byte Pair Encoding）分词器

与字符级 prepare.py 的关键区别：
  1. 实现 BPE 算法，统计并合并高频字符对
  2. 词表大小可控制（目标约 3000）
  3. 保存 BPE 编码的 train.bin/val.bin 和 meta.pkl
"""

import os
import pickle
import re
import numpy as np
import random
from collections import Counter

# ========== 配置路径和参数 ==========
INPUT_TXT = os.path.join(os.path.dirname(__file__), 'extracted_sql_only.txt')
OUTPUT_DIR = os.path.dirname(__file__)

# BPE 参数
VOCAB_SIZE_TARGET = 3000  # 目标词表大小
MERGE_COUNT = 2900        # 合并次数 = 目标词表 - 基础字符数

# ========== 统一的正则表达式 ==========
# 关键修复：添加 \s+ 捕获空格/换行/制表符
TOKEN_REGEX = r"'[s']|[\w]+|\s+|[^\w\s]"

# ========== 1. 读取训练语料 ==========
if not os.path.exists(INPUT_TXT):
    raise FileNotFoundError(f"找不到输入文件：{INPUT_TXT}，请检查路径")

with open(INPUT_TXT, 'r', encoding='utf-8') as f:
    data = f.read()

print(f"语料总长度: {len(data):,} 字符")
print(f"语料前 200 字符: {data[:200]}")

# ========== 2. BPE 核心算法 ==========

def get_word_tokens(text):
    """
    将文本分割为单词列表（用于初始化 BPE 词表）
    使用统一的正则表达式提取所有 token（包括空格）
    """
    return re.findall(TOKEN_REGEX, text, re.UNICODE)

def get_stats(counter):
    """
    统计相邻 token 对的频率
    返回: {(token1, token2): count}
    """
    pairs = Counter()
    for words, count in counter.items():
        if len(words) < 2:
            continue
        for i in range(len(words) - 1):
            pairs[(words[i], words[i+1])] += count
    return pairs

def merge_pair(pair, vocab):
    """
    合并指定的字符对
    参数:
        pair: (first, second) 要合并的字符对
        vocab: Counter{tuple(word_tokens): count} 当前词表
    返回: 合并后的新词表
    """
    first, second = pair
    new_bigram = (first, second)
    new_vocab = Counter()
    for words, count in vocab.items():
        new_words = []
        i = 0
        while i < len(words):
            if i < len(words) - 1 and (words[i], words[i+1]) == new_bigram:
                new_words.append(first + second)  # 合并为新的 token 字符串
                i += 2
            else:
                new_words.append(words[i])
                i += 1
        new_vocab[tuple(new_words)] = count
    return new_vocab

def bpe_train(text, vocab_size_target, merge_count):
    """
    训练 BPE 分词器

    参数:
        text: 训练文本
        vocab_size_target: 目标词表大小
        merge_count: 合并次数

    返回:
        itos: {token_id: token_string} 索引到字符串的映射
        stoi: {token_string: token_id} 字符串到索引的映射
        pair_freq: 最频繁合并对的频率（用于调试）
    """
    # 1. 将文本分割为单词频率统计
    words = get_word_tokens(text)
    vocab = Counter()
    for word in words:
        vocab[tuple(list(word))] += 1

    # 2. 获取基础字符集
    all_chars = set()
    for word in words:
        all_chars.update(word)
    base_chars = sorted(list(all_chars))
    print(f"基础字符集大小: {len(base_chars)}")

    # 3. 记录每次合并的频率
    pair_freq = {}

    # 4. 迭代合并
    for i in range(merge_count):
        stats = get_stats(vocab)
        if not stats:
            print(f"第 {i+1} 次合并：没有更多可合并的字符对")
            break

        most_common = max(stats, key=stats.get)
        pair_count = stats[most_common]
        pair_freq[f"{most_common[0]}+{most_common[1]}"] = pair_count

        vocab = merge_pair(most_common, vocab)

        if (i + 1) % 500 == 0:
            print(f"合并 {i+1}/{merge_count} 次，当前唯一 token 数: {len(vocab)}, 本次合并频率: {pair_count}")

    # 5. 构建最终词表
    stoi = {}
    itos = {}

    # 首先添加基础字符
    for i, char in enumerate(base_chars):
        stoi[char] = i
        itos[i] = char

    # 然后添加合并产生的新 token（按频率排序，保留高频的）
    merged_tokens = []
    for words_tuple, count in vocab.items():
        if len(words_tuple) == 1 and words_tuple[0] in base_chars:
            continue
        if len(words_tuple) > 1:
            token_str = ''.join(words_tuple)
            if token_str not in stoi:
                merged_tokens.append((token_str, count))

    merged_tokens.sort(key=lambda x: x[1], reverse=True)

    current_id = len(base_chars)
    for token_str, count in merged_tokens:
        if current_id >= vocab_size_target:
            break
        if token_str not in stoi:
            stoi[token_str] = current_id
            itos[current_id] = token_str
            current_id += 1

    vocab_size = len(stoi)
    print(f"\n训练完成！最终词表大小: {vocab_size}")
    print(f"  - 基础字符: {len(base_chars)}")
    print(f"  - 合并 token: {vocab_size - len(base_chars)}")

    return itos, stoi, pair_freq

# ========== 3. 训练 BPE 分词器 ==========
print("\n开始训练 BPE 分词器...")
itos, stoi, pair_freq = bpe_train(data, VOCAB_SIZE_TARGET, MERGE_COUNT)
vocab_size = len(stoi)

# 打印一些示例 token
print(f"\n词表示例（前 20 个）:")
for i, token in sorted(list(itos.items()))[:20]:
    print(f"  {i}: {repr(token)}")

# ========== 4. 定义编码和解码函数 ==========
def encode_bpe(text, stoi):
    """
    BPE 编码：将文本转换为 token ID 序列

    【关键修复】全程操作字符串，合并完成后统一转整数

    参数:
        text: 待编码的文本
        stoi: {token_string: token_id} 字符串到索引的映射

    返回:
        token_ids: token ID 列表
    """
    # 使用与训练相同的正则分割（包含空格）
    word_tokens = re.findall(TOKEN_REGEX, text, re.UNICODE)

    all_token_strings = []  # 存放最终的所有 token 字符串

    for token_str in word_tokens:
        # 将每个单词拆分为字符列表（全部是字符串）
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
                        new_chars.append(pair)  # 存储字符串，不是整数！
                        i += 2
                        merged = True
                    else:
                        new_chars.append(chars[i])
                        i += 1
                else:
                    new_chars.append(chars[i])
                    i += 1
            chars = new_chars

        # 将这个单词合并后的所有 token 字符串加入总列表
        all_token_strings.extend(chars)

    # 【关键修复】所有合并完成后，统一转换为整数 ID
    # 如果某个 token 不在词表中（极少情况），用 0 代替（0 是第一个字符 '!'）
    ids = [stoi.get(t, 0) for t in all_token_strings]
    return ids

def decode_bpe(ids, itos):
    """
    BPE 解码：将 token ID 序列还原为文本

    参数:
        ids: token ID 列表
        itos: {token_id: token_string} 索引到字符串的映射

    返回:
        还原后的文本字符串
    """
    return ''.join([itos.get(idx, '') for idx in ids])

# ========== 5. 划分训练集和验证集 ==========
lines = data.split('\n')
lines = [line for line in lines if line.strip()]

random.seed(42)
random.shuffle(lines)

n = len(lines)
train_lines = lines[:int(n * 0.9)]
val_lines = lines[int(n * 0.9):]

train_data = '\n'.join(train_lines)
val_data = '\n'.join(val_lines)

print(f"\n训练集行数: {len(train_lines):,}")
print(f"验证集行数: {len(val_lines):,}")
print(f"训练集字符数: {len(train_data):,}")
print(f"验证集字符数: {len(val_data):,}")

# ========== 6. 编码并保存 ==========
print("\n编码训练集...")
train_ids = encode_bpe(train_data, stoi)
print(f"训练集 token 数: {len(train_ids):,}")
print(f"训练集前 20 个 token IDs: {train_ids[:20]}")

# 验证解码是否正常（包含空格）
sample_text = train_data[:100]
sample_ids = encode_bpe(sample_text, stoi)
decoded = decode_bpe(sample_ids, itos)
print(f"\n编码-解码验证:")
print(f"原始: {repr(sample_text)}")
print(f"解码: {repr(decoded)}")
assert sample_text == decoded, "❌ 编码解码不一致！"
print("✅ 编码解码验证通过！")

print("\n编码验证集...")
val_ids = encode_bpe(val_data, stoi)
print(f"验证集 token 数: {len(val_ids):,}")
print(f"验证集前 20 个 token IDs: {val_ids[:20]}")

# 保存为 .bin 文件
train_bin = os.path.join(OUTPUT_DIR, 'train.bin')
val_bin = os.path.join(OUTPUT_DIR, 'val.bin')

train_ids_arr = np.array(train_ids, dtype=np.uint16)
val_ids_arr = np.array(val_ids, dtype=np.uint16)

train_ids_arr.tofile(train_bin)
val_ids_arr.tofile(val_bin)

print(f"\n[OK] 训练集已保存: {train_bin}")
print(f"[OK] 验证集已保存: {val_bin}")

# ========== 7. 保存元数据 ==========
meta = {
    'vocab_size': vocab_size,
    'itos': itos,
    'stoi': stoi,
    'pair_freq': pair_freq,
}

meta_pkl = os.path.join(OUTPUT_DIR, 'meta.pkl')
with open(meta_pkl, 'wb') as f:
    pickle.dump(meta, f)

print(f"[OK] 词表元信息已保存: {meta_pkl}")

# ========== 8. 输出统计信息 ==========
print("\n" + "="*50)
print("[OK] BPE 数据准备完成！")
print(f"   词表大小: {vocab_size}")
print(f"   训练集: {len(train_ids):,} tokens")
print(f"   验证集: {len(val_ids):,} tokens")
print("="*50)

# ========== 9. 额外验证：检查空格是否在词表中 ==========
if ' ' in stoi:
    print(f"\n✅ 空格字符已包含在词表中，ID: {stoi[' ']}")
else:
    print("\n❌ 警告：空格字符不在词表中！")