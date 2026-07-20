"""
export_model.py
===============
将训练好的 GPT-2 模型转换为 HuggingFace 格式（输出 model.safetensors）。

使用方式：
  python export_model.py --ckpt_path out-GPT2_BPE_bias/ckpt.pt --output_dir hf_model_new
"""

import argparse
import os
import json
import torch
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from model import GPTConfig, GPT
from safetensors.torch import save_file


def load_checkpoint(ckpt_path):
    print(f"正在加载检查点: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    return checkpoint


def extract_model(checkpoint):
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)

    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

    model.load_state_dict(state_dict, strict=True)
    return model, gptconf


def export_to_hf(model, gptconf, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print(f"正在导出模型到: {output_dir}")

    # 获取 state_dict 并处理共享张量
    state_dict = model.state_dict()
    # 克隆 lm_head.weight 以解除共享
    if 'lm_head.weight' in state_dict:
        state_dict['lm_head.weight'] = state_dict['lm_head.weight'].clone()

    # ---- 关键修复：转置权重以匹配 Hugging Face 格式 ----
    # 你的模型存储的是 [in_features, out_features]，而 HF 期望 [out_features, in_features]
    for key in list(state_dict.keys()):
        if any(x in key for x in ['attn.c_attn.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']):
            state_dict[key] = state_dict[key].t().contiguous()

    print("保存 model.safetensors...")
    save_file(state_dict, os.path.join(output_dir, 'model.safetensors'),
              metadata={'format': 'pt'})

    # 以下 config.json, generation_config.json, tokenizer_config.json 保持不变
    config = {
        '_name_or_path': 'custom_gpt2',
        'architectures': ['GPT2LMHeadModel'],
        'attn_pdrop': 0.0,
        'bos_token_id': 50256,
        'embd_pdrop': 0.0,
        'eos_token_id': 50256,
        'gradient_checkpointing': False,
        'initializer_range': 0.02,
        'intermediate_size': 4 * gptconf.n_embd,
        'layer_norm_epsilon': 1e-5,
        'model_type': 'gpt2',
        'n_ctx': gptconf.block_size,
        'n_embd': gptconf.n_embd,
        'n_head': gptconf.n_head,
        'n_inner': None,
        'n_layer': gptconf.n_layer,
        'n_positions': gptconf.block_size,
        'resid_pdrop': 0.0,
        'scale_attn_weights': True,
        'summary_type': 'cls_index',
        'torch_dtype': 'float32',
        'transformers_version': '4.40.0',
        'use_cache': True,
        'vocab_size': gptconf.vocab_size,
    }
    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    generation_config = {
        '_from_model_config': True,
        'bos_token_id': 50256,
        'eos_token_id': 50256,
    }
    with open(os.path.join(output_dir, 'generation_config.json'), 'w') as f:
        json.dump(generation_config, f, indent=2)

    tokenizer_config = {
        'add_prefix_space': False,
        'added_tokens_decoder': {
            '50256': {
                'content': '<|endoftext|>',
                'lstrip': False,
                'normalized': False,
                'rstrip': False,
                'single_word': False,
                'special': True,
            }
        },
        'bos_token': '<|endoftext|>',
        'clean_up_tokenization_spaces': True,
        'eos_token': '<|endoftext|>',
        'model_input_names': ['input_ids', 'attention_mask'],
        'tokenizer_class': 'GPT2Tokenizer',
    }
    with open(os.path.join(output_dir, 'tokenizer_config.json'), 'w') as f:
        json.dump(tokenizer_config, f, indent=2)

    print(f"模型导出完成！")
    print(f"  - 权重文件: model.safetensors")
    print(f"  - 参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    print(f"  - 词表大小: {gptconf.vocab_size}")
    print(f"  - 层数: {gptconf.n_layer}")
    print(f"  - 隐藏层维度: {gptconf.n_embd}")
    print(f"  - 注意力头数: {gptconf.n_head}")
    print(f"  - 序列长度: {gptconf.block_size}")

    return output_dir


def main():
    parser = argparse.ArgumentParser(description='导出 GPT-2 模型到 HuggingFace 格式')
    parser.add_argument('--ckpt_path', type=str, default='out-GPT2_BPE_bias/ckpt.pt',
                        help='检查点文件路径')
    parser.add_argument('--output_dir', type=str, default='hf_model_new',
                        help='输出目录')
    args = parser.parse_args()

    checkpoint = load_checkpoint(args.ckpt_path)
    model, gptconf = extract_model(checkpoint)
    export_to_hf(model, gptconf, args.output_dir)


if __name__ == '__main__':
    main()