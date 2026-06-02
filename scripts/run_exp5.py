#!/usr/bin/env python3
"""单独运行 Exp5：不同触发统计量的校准比较。"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 从源码目录导入本工程包，便于不安装包时直接执行脚本。
sys.path.insert(0, str(ROOT / "src"))

from wgn_minimax_repro.experiments import exp5_trigger_comparison


parser = argparse.ArgumentParser(description="Run Exp5 calibrated trigger comparison.")
parser.add_argument("--out", default="results/exp5", help="输出目录。")
parser.add_argument("--full", action="store_true", help="使用完整 Monte Carlo 设置。")
parser.add_argument("--seed", type=int, default=6, help="随机种子。")
parser.add_argument("--jobs", type=int, default=1, help="并行进程数；0 表示使用所有 CPU 核。")
args = parser.parse_args()

# 对 observation/innovation/state 触发先校准阈值，再比较 MSE。
exp5_trigger_comparison(args.out, quick=not args.full, seed=args.seed, jobs=args.jobs)
print("done")
