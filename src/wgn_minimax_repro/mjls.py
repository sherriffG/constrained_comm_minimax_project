"""MJLS（Markov Jump Linear System）相变实验的仿真和理论临界率计算。"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np


@dataclass
class MjlsResult:
    """MJLS 扫描结果容器；当前主流程主要直接返回 rows/meta。"""

    rows: list[dict]
    rho_star_iid: float
    rho_star_markov: float


# 与报告对齐的二模 MJLS 参数：a1=1.2, a2=0.8，模式等概率，
# 过程噪声 q=0.1，发散截断阈值为 1e6。
REPORT_MJLS_A_MODES = np.array([1.2, 0.8], dtype=float)
REPORT_MJLS_PI = np.array([0.5, 0.5], dtype=float)
REPORT_MJLS_Q = 0.10
REPORT_MJLS_R = 1.00
REPORT_MJLS_GUARD = 1e6


def _resolve_jobs(jobs: int | None, n_tasks: int) -> int:
    """把用户传入的 jobs 参数转换成实际 worker 数。"""
    if jobs is None or jobs == 1 or n_tasks <= 1:
        return 1
    if jobs <= 0:
        jobs = os.cpu_count() or 1
    return max(1, min(int(jobs), int(n_tasks)))


def spectral_radius_iid(A_modes: np.ndarray, pi: np.ndarray) -> float:
    """标量 i.i.d. MJLS 的二阶矩增长谱半径。"""
    return float(np.sum(pi * (A_modes ** 2)))


def spectral_radius_markov(A_modes: np.ndarray, Pi: np.ndarray) -> float:
    """标量 Markov MJLS 的二阶矩增长谱半径。

    这是 (Pi^T \\otimes I) diag(A_i \\otimes A_i) 在标量情形下的简化形式。
    """
    M = Pi.T @ np.diag(A_modes ** 2)
    return float(max(abs(np.linalg.eigvals(M))))


def critical_from_spectral_radius(lam: float) -> float:
    """由谱半径 lam 计算理论临界通信率 rho*=max(0, 1-1/lam)。"""
    return max(0.0, 1.0 - 1.0 / lam) if lam > 0 else 0.0


def critical_iid(A_modes: np.ndarray, pi: np.ndarray) -> float:
    """i.i.d. 模式过程对应的理论临界通信率。"""
    return critical_from_spectral_radius(spectral_radius_iid(A_modes, pi))


def critical_markov(A_modes: np.ndarray, Pi: np.ndarray) -> float:
    """Markov 模式过程对应的理论临界通信率。"""
    return critical_from_spectral_radius(spectral_radius_markov(A_modes, Pi))


def simulate_mjls_covariance(
    A_modes: np.ndarray,
    q: float,
    r: float,
    rho: float,
    horizon: int,
    n_mc: int,
    mode_type: str,
    pi: np.ndarray,
    Pi: np.ndarray,
    seed: int = 0,
    p0: float = 1.0,
    divergence_guard: float = REPORT_MJLS_GUARD,
) -> float:
    """仿真 MJLS 的协方差递推，估计给定通信率和 horizon 下的末端 MSE。"""
    rng = np.random.default_rng(seed)
    n_modes = len(A_modes)
    vals = []
    for m in range(n_mc):
        P = p0
        if mode_type == "iid":
            mode = int(rng.choice(n_modes, p=pi))
        else:
            mode = int(rng.choice(n_modes, p=pi))
        for k in range(horizon):
            # 根据模式类型更新跳变模式：iid 每步重采样，Markov 按转移矩阵跳转。
            if mode_type == "iid":
                mode = int(rng.choice(n_modes, p=pi))
            else:
                mode = int(rng.choice(n_modes, p=Pi[mode]))
            a = A_modes[mode]
            P_pred = a * a * P + q
            # Bernoulli 通信：收到观测时做标量 Kalman 方差更新，否则只保留预测方差。
            if rng.random() < rho:
                P = P_pred * r / (P_pred + r)
            else:
                P = P_pred
            if P > divergence_guard:
                P = divergence_guard
                break
        vals.append(P)
    return float(np.mean(vals))


def _run_mjls_grid_point(args: tuple) -> tuple[float, int, float]:
    """并行 worker：计算单个 (rho, horizon) 网格点。"""
    A_modes, Pi, pi, rho, h, n_mc, seed, mode_type = args
    mse = simulate_mjls_covariance(
        A_modes,
        q=REPORT_MJLS_Q,
        r=REPORT_MJLS_R,
        rho=float(rho),
        horizon=int(h),
        n_mc=n_mc,
        mode_type=("iid" if mode_type == "iid" else "markov"),
        pi=pi,
        Pi=Pi,
        seed=seed + int(10000 * rho) + int(h),
        divergence_guard=REPORT_MJLS_GUARD,
    )
    return float(rho), int(h), float(mse)


def run_mjls_grid(
    rhos: np.ndarray,
    horizons: list[int],
    n_mc: int = 200,
    seed: int = 0,
    mode_type: str = "iid",
    jobs: int | None = 1,
) -> tuple[list[dict], dict]:
    """扫描通信率和 horizon，输出相变曲线数据及理论临界率元信息。"""
    A_modes = REPORT_MJLS_A_MODES.copy()
    pi = REPORT_MJLS_PI.copy()
    # Markov 变体使用相同模式值，只改变模式持续性；报告主结论 rho*=0.0385 对应 iid 分支。
    Pi_markov = np.array([[0.90, 0.10], [0.10, 0.90]], dtype=float)
    if mode_type == "markov":
        Pi = Pi_markov
    elif mode_type == "persistent":
        Pi = np.array([[0.985, 0.015], [0.015, 0.985]], dtype=float)
    else:
        Pi = Pi_markov

    rows: list[dict] = []
    grid_tasks = [
        (A_modes, Pi, pi, float(rho), int(h), n_mc, seed, mode_type)
        for rho in rhos
        for h in horizons
    ]
    worker_count = _resolve_jobs(jobs, len(grid_tasks))
    if worker_count > 1:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            grid_results = list(executor.map(_run_mjls_grid_point, grid_tasks))
        mse_lookup = {(rho, h): mse for rho, h, mse in grid_results}
    else:
        mse_lookup = {}

    for rho in rhos:
        mse_by_h = []
        for h in horizons:
            if worker_count > 1:
                mse = mse_lookup[(float(rho), int(h))]
            else:
                mse = simulate_mjls_covariance(A_modes, q=REPORT_MJLS_Q, r=REPORT_MJLS_R, rho=float(rho), horizon=int(h), n_mc=n_mc, mode_type=("iid" if mode_type == "iid" else "markov"), pi=pi, Pi=Pi, seed=seed + int(10000 * rho) + h, divergence_guard=REPORT_MJLS_GUARD)
            mse_by_h.append(mse)
            rows.append(dict(mode_type=mode_type, rho=float(rho), horizon=int(h), mse=float(mse)))
        # 用 log(MSE)-log(T) 斜率做有限 horizon 的稳定/发散诊断。
        xs = np.log(np.asarray(horizons, dtype=float))
        ys = np.log(np.maximum(np.asarray(mse_by_h), 1e-12))
        slope = float(np.polyfit(xs, ys, deg=1)[0]) if len(horizons) >= 2 else float("nan")
        for row in rows[-len(horizons):]:
            row["loglog_slope"] = slope
            row["divergence_indicator"] = bool(slope > 0.05)
    if mode_type == "iid":
        formula_type = "iid: rho*=max(0,1-1/sum_i pi_i A_i^2)"
        lam_current = spectral_radius_iid(A_modes, pi)
    else:
        formula_type = "markov: rho*=max(0,1-1/radius(Pi^T diag(A_i^2)))"
        lam_current = spectral_radius_markov(A_modes, Pi)
    meta = dict(
        rho_star_iid=critical_iid(A_modes, pi),
        rho_star_markov=critical_markov(A_modes, Pi_markov),
        rho_star_current=critical_from_spectral_radius(lam_current),
        spectral_radius_current=float(lam_current),
        formula_type=formula_type,
        mode_process="iid" if mode_type == "iid" else "markov",
        A0=float(A_modes[0]), A1=float(A_modes[1]),
        pi0=float(pi[0]), pi1=float(pi[1]),
        q=float(REPORT_MJLS_Q), r=float(REPORT_MJLS_R), divergence_guard=float(REPORT_MJLS_GUARD),
        Pi00=float(Pi[0,0]), Pi01=float(Pi[0,1]), Pi10=float(Pi[1,0]), Pi11=float(Pi[1,1]),
    )
    return rows, meta
