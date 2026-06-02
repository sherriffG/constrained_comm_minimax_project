#!/usr/bin/env python3
"""单独运行 Exp7：三维 (a,q,r) kappa proxy 映射。"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 从源码目录导入本工程包，便于不安装包时直接执行脚本。
sys.path.insert(0, str(ROOT / "src"))

from wgn_minimax_repro.experiments import exp7_kappa_mapping


parser = argparse.ArgumentParser(description="Run Exp7 kappa-proxy mapping.")
parser.add_argument("--out", default="results/exp7", help="输出目录。")
parser.add_argument("--full", action="store_true", help="使用完整 (a,q,r) 网格。")
parser.add_argument("--seed", type=int, default=8, help="随机种子。")
parser.add_argument("--jobs", type=int, default=1, help="并行进程数；0 表示使用所有 CPU 核。")
args = parser.parse_args()

# 在多个 r 切片上输出 kappa_proxy 热力图和 CSV。
exp7_kappa_mapping(args.out, quick=not args.full, seed=args.seed, jobs=args.jobs)
print("done")
