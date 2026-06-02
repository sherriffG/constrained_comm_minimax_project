#!/usr/bin/env python3
"""单独运行 Toy3/Exp3：阈值设计实验。"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 从源码目录导入本工程包，便于不安装包时直接执行脚本。
sys.path.insert(0, str(ROOT / "src"))

from wgn_minimax_repro.experiments import toy3_threshold_design


parser = argparse.ArgumentParser(description="Run Toy3/Exp3 threshold-design experiment.")
parser.add_argument("--out", default="results/toy3_exp3", help="输出目录。")
parser.add_argument("--full", action="store_true", help="使用完整 Monte Carlo 设置。")
parser.add_argument("--seed", type=int, default=4, help="随机种子。")
parser.add_argument("--jobs", type=int, default=1, help="并行进程数；0 表示使用所有 CPU 核。")
args = parser.parse_args()

# 扫描 delta/delta_star，检查预算通信率和 MSE 的变化。
toy3_threshold_design(args.out, quick=not args.full, seed=args.seed, jobs=args.jobs)
print("done")
