"""
prepare_sql.py
==============
为 SQL 语料生成 nanoGPT 所需的 train.bin / val.bin / meta.pkl

与 Shakespeare 的 prepare.py 关键区别：
  1. 按行读取（每条 SQL 是独立样本），而非按字符位置一刀切
  2. 随机打乱后再划分，避免相同 SQL 扎堆
  3. 保证每条 SQL 的完整性，不被截断
"""

import os
import pickle
import random
import numpy as np

# ========== 配置路径 ==========
INPUT_TXT = 'cleaned_sqls.txt'   # 清洗后的 SQL 文件（每行一条 SQL）
OUTPUT_DIR = '.'                 # 输出目录（当前目录）

# ========== 1. 按行读取 SQL ==========
if not os.path.exists(INPUT_TXT):
    raise FileNotFoundError(f"找不到输入文件：{INPUT_TXT}，请检查路径")

with open(INPUT_TXT, 'r', encoding='utf-8') as f:
    lines = f.readlines()

print(f"原始 SQL 总条数: {len(lines):,}")

# 去除空行和首尾空白
lines = [line.strip() for line in lines if line.strip()]
print(f"有效 SQL 条数: {len(lines):,}")

# ========== 2. 随机打乱（保证分布均匀） ==========
random.seed(42)  # 固定种子，保证可复现
random.shuffle(lines)

# ========== 3. 合并回文本（用于字符级编码） ==========
# 每条 SQL 末尾加换行符，保持独立样本边界
text = '\n'.join(lines) + '\n'
print(f"合并后文本长度: {len(text):,} 字符")

# ========== 4. 构建字符词表 ==========
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"词表大小 (vocab_size): {vocab_size}")
print(f"所有字符: {''.join(chars)}")

# 创建映射
stoi = {ch: i for i, ch in enumerate(chars)}   # 字符 -> 索引
itos = {i: ch for i, ch in enumerate(chars)}   # 索引 -> 字符

# ========== 5. 编码整个文本为整数序列 ==========
data = np.array([stoi[ch] for ch in text], dtype=np.uint16)
print(f"编码后数据长度: {len(data):,}")

# ========== 6. 划分训练集和验证集（90% / 10%） ==========
n = len(data)
train_data = data[:int(n * 0.9)]
val_data = data[int(n * 0.9):]
print(f"训练集字符数: {len(train_data):,}")
print(f"验证集字符数: {len(val_data):,}")

# ========== 7. 保存为 .bin 文件 ==========
os.makedirs(OUTPUT_DIR, exist_ok=True)

train_bin = os.path.join(OUTPUT_DIR, 'train.bin')
val_bin = os.path.join(OUTPUT_DIR, 'val.bin')

train_data.tofile(train_bin)
val_data.tofile(val_bin)

print(f"[OK] 训练数据已保存: {train_bin}")
print(f"[OK] 验证数据已保存: {val_bin}")

# ========== 8. 保存词表元信息（meta.pkl） ==========
meta = {
    'vocab_size': vocab_size,
    'itos': itos,
    'stoi': stoi,
}
meta_pkl = os.path.join(OUTPUT_DIR, 'meta.pkl')
with open(meta_pkl, 'wb') as f:
    pickle.dump(meta, f)

print(f"[OK] 词表元信息已保存: {meta_pkl}")
print("\n[OK] SQL 数据准备完成！")
print(f"   训练集: {len(train_data):,} 字符")
print(f"   验证集: {len(val_data):,} 字符")
print(f"   词表大小: {vocab_size}")