#!/usr/bin/env python3
"""单独运行 Exp6/12.1：eta 与卡方收缩常数解析验证。"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 从源码目录导入本工程包，便于不安装包时直接执行脚本。
sys.path.insert(0, str(ROOT / "src"))

from wgn_minimax_repro.experiments import exp6_eta_chi


parser = argparse.ArgumentParser(description="Run Exp6 eta/chi-square analytic check.")
parser.add_argument("--out", default="results/exp6_12_1", help="输出目录。")
parser.add_argument("--seed", type=int, default=7, help="随机种子；当前解析实验仅保留接口一致性。")
args = parser.parse_args()

# Exp6 使用解析公式，不依赖 Monte Carlo 规模；quick 参数保留为统一接口。
exp6_eta_chi(args.out, quick=True, seed=args.seed)
print("done")
