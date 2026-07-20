"""
SQL 续写编辑器 - 后端 API
=========================
加载训练好的 nanoGPT 模型，提供 HTTP API 接口。
前端编辑器检测到光标停留 2 秒后，调用此 API 续写 SQL。

用法：
    python app.py --out_dir=../out-sql --port=5000
"""

import os
import sys
import json
import pickle
import argparse
import threading
from contextlib import nullcontext

import torch
from flask import Flask, request, jsonify, render_template

# 添加项目根目录到路径，以便导入 model.py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from model import GPTConfig, GPT

# ========== 解析参数 ==========
parser = argparse.ArgumentParser(description='SQL 续写编辑器后端')
parser.add_argument('--out_dir', type=str, default='../out-sql', help='模型检查点目录')
parser.add_argument('--port', type=int, default=5000, help='服务端口')
parser.add_argument('--device', type=str, default='cpu', help='运行设备')
parser.add_argument('--max_new_tokens', type=int, default=100, help='每次续写最大 token 数')
parser.add_argument('--temperature', type=float, default=0.3, help='生成温度')
parser.add_argument('--top_k', type=int, default=50, help='Top-K 采样')
args = parser.parse_args()

# ========== 全局变量 ==========
app = Flask(__name__)
model = None
encode = None
decode = None
device = args.device
model_lock = threading.Lock()

# ========== 加载模型 ==========
def load_model():
    global model, encode, decode, device
    
    out_dir = os.path.abspath(args.out_dir)
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"找不到检查点: {ckpt_path}")
    
    print(f"加载模型: {ckpt_path}")
    print(f"设备: {device}")
    
    # 加载检查点
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    # 创建模型
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    
    # 加载词表
    if 'config' in checkpoint and 'dataset' in checkpoint['config']:
        meta_path = os.path.join(os.path.dirname(out_dir), 'data', checkpoint['config']['dataset'], 'meta.pkl')
        if os.path.exists(meta_path):
            with open(meta_path, 'rb') as f:
                meta = pickle.load(f)
            stoi, itos = meta['stoi'], meta['itos']
            encode = lambda s: [stoi.get(c, 0) for c in s]  # 未知字符映射到 0
            decode = lambda l: ''.join([itos.get(i, '') for i in l])
            print(f"词表大小: {meta['vocab_size']}")
    
    print("模型加载完成！")

# ========== API: 续写 ==========
@app.route('/api/complete', methods=['POST'])
def complete():
    """
    接收当前编辑器中的文本，返回续写结果。
    
    请求体:
        {"text": "SELECT * FROM", "max_tokens": 100}
    
    响应:
        {"completion": " users WHERE id = ?", "truncated": false}
    """
    global model, encode, decode, device
    
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': '缺少 text 参数'}), 400
    
    prompt = data['text']
    max_tokens = data.get('max_tokens', args.max_new_tokens)
    
    if not prompt.strip():
        return jsonify({'completion': '', 'truncated': False})
    
    with model_lock:
        try:
            # 编码
            start_ids = encode(prompt)
            if not start_ids:
                return jsonify({'completion': '', 'truncated': False})
            
            x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
            
            # 生成
            ctx = nullcontext() if device == 'cpu' else torch.amp.autocast(device_type=device)
            with torch.no_grad():
                with ctx:
                    y = model.generate(x, max_tokens, temperature=args.temperature, top_k=args.top_k)
            
            # 解码（去掉输入部分，只返回新生成的部分）
            generated_ids = y[0].tolist()
            new_ids = generated_ids[len(start_ids):]
            completion = decode(new_ids)
            
            # 截断到第一个换行符（保持单条 SQL 完整）
            truncated = False
            if len(completion) > 200:
                completion = completion[:200]
                truncated = True
            
            return jsonify({
                'completion': completion,
                'truncated': truncated
            })
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500

# ========== API: 健康检查 ==========
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})

# ========== 前端页面 ==========
@app.route('/')
def index():
    return render_template('index.html')

# ========== 启动 ==========
if __name__ == '__main__':
    load_model()
    print(f"\n启动服务: http://127.0.0.1:{args.port}")
    print("打开浏览器访问即可使用 SQL 续写编辑器")
    app.run(host='127.0.0.1', port=args.port, debug=False, threaded=True)