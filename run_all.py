#!/usr/bin/env python3
"""命令行入口：一次性运行全部复现实验。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# 允许直接从源码树运行脚本，无需先安装成 Python 包。
sys.path.insert(0, str(ROOT / "src"))

from wgn_minimax_repro.experiments import run_all


def main() -> None:
    """解析命令行参数，并调用 experiments.run_all 生成所有结果。"""
    parser = argparse.ArgumentParser(description="Run all communication-limited state-estimation experiments.")
    parser.add_argument("--out", type=str, default="results", help="Output directory.")
    parser.add_argument("--seed", type=int, default=20260528, help="Random seed base.")
    parser.add_argument("--quick", action="store_true", help="Run a fast smoke-test version.")
    parser.add_argument("--full", action="store_true", help="Run a heavier version with longer Monte Carlo simulation.")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel worker processes. Use 0 to use all CPU cores.")
    args = parser.parse_args()
    # 默认走 quick 模式；只有显式 --full 时才运行更重的 Monte Carlo 设置。
    quick = True if not args.full else False
    if args.quick:
        quick = True
    run_all(args.out, quick=quick, seed=args.seed, jobs=args.jobs)
    print(f"Finished. Results saved to {args.out}")


if __name__ == "__main__":
    main()
