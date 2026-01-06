"""
脚本名称: 09_check_buffer.py (修正版)
功能: 检查 dataset_snapshot_iter20.pt 的数据质量
"""
import torch
import os
import matplotlib.pyplot as plt
import numpy as np

def main():
    # 这里改成了你的快照文件名
    filename = "dataset_snapshot_v2_iter15.pt" 

    if not os.path.exists(filename):
        # 如果没跑完20轮，试试找找有没有 iter15, iter10...
        print(f"❌ 没找到 {filename}")
        print("请检查目录下有没有 dataset_snapshot_iterX.pt 格式的文件")
        return

    print(f"正在解剖 {filename} ...")
    data = torch.load(filename)
    
    # 提取速度数据
    if "gt_vel" in data:
        gt_vel = data["gt_vel"]
    else:
        # 兼容旧格式，万一名字不一样
        print("Keys found:", data.keys())
        return

    vel_x = gt_vel[:, 0].numpy()
    
    avg = np.mean(vel_x)
    fast_count = np.sum(vel_x > 0.3)
    stop_count = np.sum(np.abs(vel_x) < 0.05) # 几乎不动的
    total = len(vel_x)
    
    print("\n" + "="*40)
    print("【数据尸检报告】")
    print(f"总样本数: {total}")
    print(f"平均速度: {avg:.4f} m/s (目标是 0.8)")
    print(f"高速样本 (>0.3m/s): {fast_count} ({fast_count/total*100:.1f}%)")
    print(f"静止样本 (<0.05m/s): {stop_count} ({stop_count/total*100:.1f}%)")
    print(f"倒车样本 (<0.0m/s): {np.sum(vel_x < 0)} ({np.sum(vel_x < 0)/total*100:.1f}%)")
    print("="*40)


    print("\n【诊断结果】")
    if avg < 0.2:
        print("❌ 确诊：【摸鱼综合症】")
        print("   机器人发现'趴着不动'虽然没分，但也不会扣分(不摔)。")
        print("   它学会了'苟活'而不是'奔跑'。")
        print("   -> 必须重新跑 04，并大幅提高速度权重 + 降低风险敏感度。")
    elif avg > 0.4:
        print("✅ 确诊：【数据没问题】")
        print("   机器人确实跑起来了。")
        print("   -> 问题出在 MPC 推理阶段的参数不匹配。")
        print("   -> 建议立刻运行 06_distill_policy.py 把这个好策略提现！")

if __name__ == "__main__":
    main()