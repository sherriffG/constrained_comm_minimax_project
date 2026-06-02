#!/usr/bin/env python3
"""单独运行 Exp1：通信率扫描与理论界比较。"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 从源码目录导入本工程包，便于不安装包时直接执行脚本。
sys.path.insert(0, str(ROOT / "src"))

from wgn_minimax_repro.experiments import exp1_matched_bounds


parser = argparse.ArgumentParser(description="Run Exp1 matched-bound comparison.")
parser.add_argument("--out", default="results/exp1", help="输出目录。")
parser.add_argument("--full", action="store_true", help="使用完整 Monte Carlo 设置。")
parser.add_argument("--seed", type=int, default=2, help="随机种子。")
parser.add_argument("--jobs", type=int, default=1, help="并行进程数；0 表示使用所有 CPU 核。")
args = parser.parse_args()

# quick=True 用于快速检查；--full 会切换到报告对齐的较大规模。
exp1_matched_bounds(args.out, quick=not args.full, seed=args.seed, jobs=args.jobs)
print("done")
