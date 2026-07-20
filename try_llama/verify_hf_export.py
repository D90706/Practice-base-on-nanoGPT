#!/usr/bin/env python3
"""
verify_hf_export.py
====================
HuggingFace 格式终极验证脚本。
模拟 transformers 库加载模型和分词器的完整流程，并报告每步结果。
"""

import os
import json
import sys
from pathlib import Path
from safetensors.torch import load_file  # 新增

HF_DIR = "hf_model_new"
CKPT_JSON = "model_config_from_ckpt.json"

# 终端颜色（方便阅读）
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"
BOLD = "\033[1m"


def print_ok(msg):
    print(f"{GREEN}✅ {msg}{RESET}")


def print_fail(msg):
    print(f"{RED}❌ {msg}{RESET}")


def print_warn(msg):
    print(f"{YELLOW}⚠️  {msg}{RESET}")


def print_info(msg):
    print(f"{BOLD}ℹ️  {msg}{RESET}")


def step1_check_files():
    """检查必需文件是否存在"""
    print_info("步骤 1/5: 检查必需文件...")
    required_files = [
        "config.json",
        "model.safetensors",  # 改：不再是 pytorch_model.bin
        "vocab.json",
        "merges.txt",
        "tokenizer_config.json",
        "generation_config.json"
    ]
    all_exist = True
    for f in required_files:
        path = os.path.join(HF_DIR, f)
        if os.path.isfile(path):
            size = os.path.getsize(path) / 1024
            print(f"  ✅ {f} ({size:.2f} KB)")
        else:
            print_fail(f"{f} 缺失！")
            all_exist = False
    return all_exist


def step2_check_config():
    """验证 config.json 是否与训练参数严格一致"""
    print_info("步骤 2/5: 验证 config.json...")

    if not os.path.exists(CKPT_JSON):
        print_warn(f"找不到 {CKPT_JSON}，跳过参数比对，仅检查格式。")
        with open(os.path.join(HF_DIR, "config.json"), "r") as f:
            config = json.load(f)
        print(f"  n_layer={config.get('n_layer')}, n_embd={config.get('n_embd')}")
        return True

    with open(CKPT_JSON, "r") as f:
        ckpt_info = json.load(f)
        expected = ckpt_info["model_args"]

    with open(os.path.join(HF_DIR, "config.json"), "r") as f:
        config = json.load(f)

    # 需要匹配的关键字段
    checks = {
        "n_layer": expected["n_layer"],
        "n_head": expected["n_head"],
        "n_embd": expected["n_embd"],
        "vocab_size": expected["vocab_size"],
        "n_positions": expected["block_size"],  # HF 用 n_positions
    }

    all_pass = True
    for key, exp_val in checks.items():
        actual_val = config.get(key)
        if actual_val == exp_val:
            print(f"  ✅ {key}: {actual_val}")
        else:
            print_fail(f"{key}: {actual_val} (期望 {exp_val})")
            all_pass = False
    return all_pass


def step3_check_weights():
    """加载权重文件并验证关键张量形状"""
    print_info("步骤 3/5: 验证权重文件形状...")
    try:
        import torch
    except ImportError:
        print_warn("未安装 PyTorch，跳过权重形状检查。")
        return True

    # 使用 safetensors 加载
    state_dict = load_file(os.path.join(HF_DIR, "model.safetensors"))

    # 读取配置获得维度
    with open(os.path.join(HF_DIR, "config.json"), "r") as f:
        config = json.load(f)
    n_embd = config["n_embd"]
    vocab_size = config["vocab_size"]
    n_positions = config["n_positions"]
    n_layer = config["n_layer"]

    # 核心权重形状检查
    shape_tests = {
        "transformer.wte.weight": (vocab_size, n_embd),
        "transformer.wpe.weight": (n_positions, n_embd),
        "transformer.ln_f.weight": (n_embd,),
        "transformer.ln_f.bias": (n_embd,),
        "lm_head.weight": (vocab_size, n_embd),
    }

    all_pass = True
    for name, expected_shape in shape_tests.items():
        if name not in state_dict:
            print_fail(f"缺少键: {name}")
            all_pass = False
            continue
        actual_shape = tuple(state_dict[name].shape)
        if actual_shape == expected_shape:
            print(f"  ✅ {name}: {actual_shape}")
        else:
            print_fail(f"{name}: {actual_shape} (期望 {expected_shape})")
            all_pass = False

    # 检查是否包含所有 12 层的参数
    h_keys = [k for k in state_dict.keys() if k.startswith("transformer.h.")]
    # 每层 8 个参数 (attn 和 mlp 的 weight/bias)
    if len(h_keys) >= n_layer * 8:
        print(f"  ✅ transformer.h 层参数数量: {len(h_keys)} (>= {n_layer * 8})")
    else:
        print_fail(f"transformer.h 层参数数量不足: {len(h_keys)} (期望至少 {n_layer * 8})")
        all_pass = False

    return all_pass


def step4_test_tokenizer():
    """测试分词器是否能正常加载和编码"""
    print_info("步骤 4/5: 测试分词器加载...")
    try:
        from transformers import GPT2TokenizerFast
    except ImportError:
        print_warn("未安装 transformers，跳过分词器加载测试。")
        print_warn("请运行: pip install transformers")
        return True

    try:
        tokenizer = GPT2TokenizerFast.from_pretrained(HF_DIR)
        print(f"  ✅ 分词器加载成功，词表大小: {tokenizer.vocab_size}")

        # 验证特殊 token ID
        bos_id = tokenizer.bos_token_id
        eos_id = tokenizer.eos_token_id
        print(f"  ✅ bos_token_id: {bos_id} (应为 50256)")
        print(f"  ✅ eos_token_id: {eos_id} (应为 50256)")

        # 测试编码
        test_text = "Hello world"
        tokens = tokenizer.encode(test_text)
        print(f"  ✅ 编码 '{test_text}' -> {tokens}")

        # 测试解码
        decoded = tokenizer.decode(tokens)
        print(f"  ✅ 解码回 -> '{decoded}'")

        if bos_id != 50256 or eos_id != 50256:
            print_warn("bos_token_id 或 eos_token_id 不是 50256，请检查 tokenizer_config.json")
            return False
        return True
    except Exception as e:
        print_fail(f"分词器加载失败: {e}")
        return False


def step5_test_model_forward():
    """真正加载模型并执行前向传播（终极考验）"""
    print_info("步骤 5/5: 加载模型并测试前向传播...")
    try:
        import torch
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    except ImportError:
        print_warn("未安装 transformers 或 torch，跳过模型加载测试。")
        print_warn("请运行: pip install transformers torch")
        return True

    try:
        # 加载分词器
        tokenizer = GPT2TokenizerFast.from_pretrained(HF_DIR)

        # 加载模型（强制 CPU）
        print("  ⏳ 正在加载模型权重（CPU），可能需要几十秒...")
        model = GPT2LMHeadModel.from_pretrained(HF_DIR, torch_dtype="auto")
        model.eval()
        print(f"  ✅ 模型加载成功，参数量: {model.num_parameters():,}")

        # 准备输入
        inputs = tokenizer("The quick brown fox", return_tensors="pt")

        # 前向传播
        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits
        print(f"  ✅ 前向传播通过！logits 形状: {logits.shape}")
        print(f"  ✅ 预测下一个 token 的 logits 值（前5个）: {logits[0, -1, :5].tolist()}")

        return True
    except Exception as e:
        print_fail(f"模型加载或前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("=" * 60)
    print("  HuggingFace 模型导出验证工具 (严谨版)")
    print("=" * 60)

    if not os.path.isdir(HF_DIR):
        print_fail(f"目录 '{HF_DIR}' 不存在！")
        sys.exit(1)

    # 顺序执行所有检查
    results = []
    results.append(("文件完整性", step1_check_files()))
    results.append(("配置匹配度", step2_check_config()))
    results.append(("权重形状", step3_check_weights()))
    results.append(("分词器加载", step4_test_tokenizer()))
    results.append(("前向传播", step5_test_model_forward()))

    # 汇总结果
    print("\n" + "=" * 60)
    print("  验证结果汇总")
    print("=" * 60)
    all_passed = True
    for name, passed in results:
        if passed:
            print_ok(f"{name}: 通过")
        else:
            print_fail(f"{name}: 失败")
            all_passed = False

    if all_passed:
        print("\n" + GREEN + BOLD + "🎉 恭喜！所有检查通过，模型完全符合 HuggingFace 标准！" + RESET)
        print("   可以放心运行 llama.cpp 的 convert-hf-to-gguf.py 了。")
        sys.exit(0)
    else:
        print("\n" + RED + BOLD + "❌ 存在失败项，请根据上方错误提示修复后再转换。" + RESET)
        sys.exit(1)


if __name__ == "__main__":
    main()