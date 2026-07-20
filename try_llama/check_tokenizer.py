"""检查分词器文件是否匹配"""
import json

# 加载 vocab.json
with open('hf_model/vocab.json', 'r', encoding='utf-8') as f:
    vocab = json.load(f)

# 检查 merges.txt 中的 token 是否在 vocab.json 中
with open('hf_model/merges.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()[1:10]  # 跳过第一行注释

print(f"词表大小: {len(vocab)}")
print("\n前 10 条合并规则:")
for line in lines:
    parts = line.strip().split(' ')
    in_vocab = [p for p in parts if p in vocab]
    not_in_vocab = [p for p in parts if p not in vocab]
    print(f"  {parts} -> 在词表中: {in_vocab}, 不在词表中: {not_in_vocab}")

# 检查 world 和 Hello
print(f"\nworld 在词表中: {'world' in vocab}")
print(f"Hello 在词表中: {'Hello' in vocab}")

# 检查编码
print("\n检查编码问题:")
print(f"  'Hello' 编码: {vocab.get('Hello', '不存在')}")
print(f"  'world' 编码: {vocab.get('world', '不存在')}")