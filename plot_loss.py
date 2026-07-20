"""
plot_loss.py
============
读取训练过程中记录的 loss_log.jsonl 文件，绘制 loss 曲线图。

可作为独立脚本运行：
    python plot_loss.py --log_dir=out-sql --save=loss_curve.png

也可作为模块被 train.py 导入调用：
    from plot_loss import plot_loss_from_log
    plot_loss_from_log(log_dir='out-sql', save_path='loss_curve.png')

参数：
    --log_dir : 训练输出目录（包含 loss_log.jsonl 文件），默认 out-sql
    --save    : 保存图片路径（不指定则自动生成带时间戳的文件名）
"""

import os
import json
import argparse
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.font_manager as fm


# ========== 设置中文字体（全局生效） ==========
def _setup_chinese_font():
    """尝试设置中文字体，返回是否成功。"""
    zh_fonts = [
        'Microsoft YaHei',        # Windows 微软雅黑
        'SimHei',                 # Windows 黑体
        'SimSun',                 # Windows 宋体
        'FangSong',               # Windows 仿宋
        'KaiTi',                  # Windows 楷体
        'DengXian',               # Windows 等线
        'STHeiti',                # macOS 华文黑体
        'STSong',                 # macOS 华文宋体
        'WenQuanYi Micro Hei',    # Linux 文泉驿微米黑
        'Noto Sans CJK SC',       # Google Noto 中文字体
    ]
    for font_name in zh_fonts:
        try:
            font_path = fm.findfont(font_name, fallback_to_default=False)
            if font_path:
                plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
                plt.rcParams['axes.unicode_minus'] = False
                print(f"使用中文字体: {font_name}")
                return True
        except Exception:
            continue
    print("警告：未找到中文字体，中文标签可能无法正常显示")
    return False


def generate_loss_plot_path(log_dir: str) -> str:
    """
    根据当前时间戳生成唯一的 loss 曲线图保存路径。
    格式: {log_dir}/loss_curve_YYYYMMDD_HHMMSS.png
    如果文件已存在，则在末尾追加序号 (_1, _2, ...)。
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_path = os.path.join(log_dir, f'loss_curve_{timestamp}.png')
    if not os.path.exists(base_path):
        return base_path
    # 极低概率下文件名冲突，追加序号
    counter = 1
    while True:
        candidate = os.path.join(log_dir, f'loss_curve_{timestamp}_{counter}.png')
        if not os.path.exists(candidate):
            return candidate
        counter += 1


def plot_loss_from_log(log_dir: str, save_path: str = None) -> str:
    """
    读取 log_dir 下的 loss_log.jsonl，绘制 loss 曲线并保存。

    参数：
        log_dir  : 训练输出目录（包含 loss_log.jsonl 文件）
        save_path: 保存图片路径。若为 None，则自动生成带时间戳的唯一文件名。

    返回：
        保存的图片路径（字符串）。
    """
    # 设置中文字体
    _setup_chinese_font()

    log_path = os.path.join(log_dir, 'loss_log.jsonl')

    if not os.path.exists(log_path):
        raise FileNotFoundError(f"找不到 loss 日志文件: {log_path}")

    # ========== 读取 loss 日志 ==========
    step_iters = []      # 每步的迭代次数
    step_losses = []     # 每步的损失值
    eval_iters_list = [] # 评估点的迭代次数
    train_losses = []    # 评估点的训练损失
    val_losses = []      # 评估点的验证损失

    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)

            if 'step_loss' in record:
                step_iters.append(record['iter'])
                step_losses.append(record['step_loss'])

            if 'train_loss' in record and 'val_loss' in record:
                eval_iters_list.append(record['iter'])
                train_losses.append(record['train_loss'])
                val_losses.append(record['val_loss'])

    if not step_iters and not eval_iters_list:
        raise ValueError(f"日志文件 {log_path} 中没有有效的 loss 记录。")

    print(f"读取到 {len(step_iters):,} 条步级记录，{len(eval_iters_list)} 条评估记录")

    # ========== 创建图形 ==========
    plt.style.use('ggplot')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    fig.suptitle('训练损失曲线', fontsize=16, fontweight='bold')

    # ---- 子图1：步级损失（细粒度） ----
    if step_iters:
        ax1.plot(step_iters, step_losses, alpha=0.6, linewidth=0.8, label='步级损失')
        ax1.set_ylabel('损失值', fontsize=12)
        ax1.set_title('每步训练损失', fontsize=13)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

    # ---- 子图2：评估损失（训练 vs 验证） ----
    if eval_iters_list:
        ax2.plot(eval_iters_list, train_losses, 'o-', color='#2E86AB', linewidth=2, markersize=4, label='训练损失')
        ax2.plot(eval_iters_list, val_losses, 's-', color='#A23B72', linewidth=2, markersize=4, label='验证损失')
        ax2.set_xlabel('迭代次数', fontsize=12)
        ax2.set_ylabel('损失值', fontsize=12)
        ax2.set_title('训练 vs 验证损失（评估点）', fontsize=13)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)

        # 标注最佳验证损失
        if val_losses:
            best_idx = val_losses.index(min(val_losses))
            best_iter = eval_iters_list[best_idx]
            best_val = val_losses[best_idx]
            ax2.annotate(f'最佳验证损失: {best_val:.4f} @ 迭代 {best_iter}',
                         xy=(best_iter, best_val),
                         xytext=(best_iter + len(eval_iters_list)*0.05, best_val + 0.1),
                         arrowprops=dict(arrowstyle='->', color='darkred', lw=1.5),
                         fontsize=10, color='darkred', fontweight='bold')

    # 美化 x 轴
    for ax in [ax1, ax2]:
        ax.xaxis.set_major_formatter(ticker.EngFormatter())
        ax.tick_params(axis='both', labelsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # ========== 确定保存路径 ==========
    if save_path is None:
        save_path = generate_loss_plot_path(log_dir)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图片已保存到: {save_path}")
    plt.close(fig)  # 关闭图形释放内存
    return save_path


# ========== 命令行入口 ==========
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='绘制训练 loss 曲线')
    parser.add_argument('--log_dir', type=str, default='out-sql',
                        help='训练输出目录（包含 loss_log.jsonl）')
    parser.add_argument('--save', type=str, default=None,
                        help='保存图片路径（不指定则自动生成带时间戳的文件名）')
    args = parser.parse_args()

    try:
        saved = plot_loss_from_log(log_dir=args.log_dir, save_path=args.save)
        print(f"完成！图片保存至: {saved}")
    except (FileNotFoundError, ValueError) as e:
        print(f"错误：{e}")
        exit(1)