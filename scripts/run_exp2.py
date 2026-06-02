#!/usr/bin/env python3
"""单独运行 Exp2：MJLS 采样率相变实验。"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 从源码目录导入本工程包，便于不安装包时直接执行脚本。
sys.path.insert(0, str(ROOT / "src"))

from wgn_minimax_repro.experiments import exp2_mjls_phase_transition


parser = argparse.ArgumentParser(description="Run Exp2 MJLS phase-transition experiment.")
parser.add_argument("--out", default="results/exp2", help="输出目录。")
parser.add_argument("--full", action="store_true", help="使用完整 Monte Carlo 设置。")
parser.add_argument("--seed", type=int, default=3, help="随机种子。")
parser.add_argument("--jobs", type=int, default=1, help="并行进程数；0 表示使用所有 CPU 核。")
args = parser.parse_args()

# Exp2 会同时输出理论临界率、经验临界率和多 horizon 曲线。
exp2_mjls_phase_transition(args.out, quick=not args.full, seed=args.seed, jobs=args.jobs)
print("done")
