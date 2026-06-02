#!/usr/bin/env python3
"""单独运行 12.2：新旧 eta 理论线比较。"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 从源码目录导入本工程包，便于不安装包时直接执行脚本。
sys.path.insert(0, str(ROOT / "src"))

from wgn_minimax_repro.experiments import add_theory_line_comparison


parser = argparse.ArgumentParser(description="Run old/new eta theory-line comparison.")
parser.add_argument("--out", default="results/theory_12_2", help="输出目录。")
parser.add_argument("--seed", type=int, default=9, help="随机种子；当前解析实验仅保留接口一致性。")
args = parser.parse_args()

# 输出 eta_old、eta_new 及其对应 1/eta 下界形状。
add_theory_line_comparison(args.out, quick=True, seed=args.seed)
print("done")
