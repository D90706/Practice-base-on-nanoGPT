"""
read_ckpt.py
============
读取训练好的检查点文件，输出模型配置信息。

使用方式：
  python read_ckpt.py --ckpt_path out-GPT2_BPE/ckpt.pt
"""

import torch
import json


def read_checkpoint(ckpt_path):
    """读取检查点文件并输出模型配置"""
    print(f"正在读取检查点: {ckpt_path}")
    
    # 加载检查点
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    
    # 输出模型配置
    print("\n" + "="*50)
    print("模型配置信息")
    print("="*50)
    
    if 'model_args' in checkpoint:
        model_args = checkpoint['model_args']
        print(f"\nmodel_args:")
        for k, v in model_args.items():
            print(f"  {k}: {v}")
    
    if 'config' in checkpoint:
        config = checkpoint['config']
        print(f"\nconfig.dataset: {config.get('dataset', 'N/A')}")
    
    # 计算参数量
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
        total_params = sum(p.numel() for p in state_dict.values())
        print(f"\n总参数量: {total_params:,}")
        print(f"总参数量: {total_params / 1e6:.2f}M")
        
        # 打印权重形状
        print("\n权重形状:")
        for k, v in state_dict.items():
            print(f"  {k}: {v.shape}")
    
    print("\n" + "="*50)
    
    # 保存为 JSON 文件
    output = {
        'model_args': checkpoint.get('model_args', {}),
        'config': checkpoint.get('config', {}),
        'total_params': total_params if 'model' in checkpoint else 0,
    }
    
    with open('model_config_from_ckpt.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print("\n配置已保存到: model_config_from_ckpt.json")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='读取检查点文件')
    parser.add_argument('--ckpt_path', type=str, default='out-GPT2_BPE/ckpt.pt',
                        help='检查点文件路径')
    args = parser.parse_args()
    
    read_checkpoint(args.ckpt_path)
