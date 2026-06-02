#!/usr/bin/env python3
"""单独运行 Exp4：kappa proxy 鲁棒性实验。"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 从源码目录导入本工程包，便于不安装包时直接执行脚本。
sys.path.insert(0, str(ROOT / "src"))

from wgn_minimax_repro.experiments import exp4_robustness


parser = argparse.ArgumentParser(description="Run Exp4 kappa-proxy robustness experiment.")
parser.add_argument("--out", default="results/exp4", help="输出目录。")
parser.add_argument("--full", action="store_true", help="使用完整随机实例数量。")
parser.add_argument("--seed", type=int, default=5, help="随机种子。")
parser.add_argument("--jobs", type=int, default=1, help="并行进程数；0 表示使用所有 CPU 核。")
args = parser.parse_args()

# Exp4 包含固定 q=r=1 的 a 扫描，以及随机 (a,q,r) 实例。
exp4_robustness(args.out, quick=not args.full, seed=args.seed, jobs=args.jobs)
print("done")
