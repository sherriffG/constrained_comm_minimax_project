#!/usr/bin/env python3
"""单独运行 Toy1：标量删失观测下的未触发处理方式比较。"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 从源码目录导入本工程包，便于不安装包时直接执行脚本。
sys.path.insert(0, str(ROOT / "src"))

from wgn_minimax_repro.experiments import toy1_scalar_censoring


parser = argparse.ArgumentParser(description="Run Toy1 scalar censoring experiment.")
parser.add_argument("--out", default="results/toy1", help="输出目录。")
parser.add_argument("--full", action="store_true", help="使用完整 Monte Carlo 设置。")
parser.add_argument("--seed", type=int, default=1, help="随机种子。")
parser.add_argument("--jobs", type=int, default=1, help="并行进程数；0 表示使用所有 CPU 核。")
args = parser.parse_args()

# 比较 intermittent、set_valued_center、truncated_moment 三种 no-send 更新。
toy1_scalar_censoring(args.out, quick=not args.full, seed=args.seed, jobs=args.jobs)
print("done")
