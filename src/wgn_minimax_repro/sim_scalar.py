"""标量 AR(1) 通信受限滤波仿真与触发阈值校准工具。"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

from .kalman import scalar_steady_cov, stationary_state_var_scalar

TriggerType = Literal["observation", "innovation", "state"]
EstimatorType = Literal["intermittent", "set_valued_center", "truncated_moment"]


@dataclass
class ScalarRunResult:
    """一次标量滤波 Monte Carlo 实验的汇总结果和时间路径均值。"""

    mse: float
    full_mse: float
    rho_emp: float
    mse_path_mean: np.ndarray
    full_mse_path_mean: np.ndarray
    trigger_path_mean: np.ndarray


def _resolve_jobs(jobs: int | None, n_tasks: int) -> int:
    """根据任务数量和用户参数确定实际并行 worker 数。"""
    if jobs is None or jobs == 1 or n_tasks <= 1:
        return 1
    if jobs <= 0:
        jobs = os.cpu_count() or 1
    return max(1, min(int(jobs), int(n_tasks)))


def _simulate_scalar_chunk(args: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """并行模式下处理一批 Monte Carlo 轨迹。"""
    (
        indices,
        a,
        q,
        r,
        n_steps,
        seed,
        trigger,
        estimator,
        delta,
        state_var,
    ) = args
    P_inf, Pm_inf, K_inf, Abar, Kbar = scalar_steady_cov(a, q, 1.0, r)
    err = np.zeros((len(indices), n_steps))
    full_err = np.zeros((len(indices), n_steps))
    trig = np.zeros((len(indices), n_steps))

    for row_idx, m in enumerate(indices):
        rng = np.random.default_rng(seed + int(m) * 1_000_003)
        x = rng.normal(0.0, np.sqrt(state_var)) if abs(a) < 1 else 0.0
        mu = 0.0
        P = state_var if abs(a) < 1 else q
        mu_full = 0.0
        P_full = P
        for k in range(n_steps):
            # 生成真实状态和带噪观测。
            if k > 0:
                x = a * x + rng.normal(0.0, np.sqrt(q))
            y = x + rng.normal(0.0, np.sqrt(r))

            # 完整通信基线：每一步都收到观测，作为最优参考。
            mu_full_pred = a * mu_full if k > 0 else mu_full
            P_full_pred = a * a * P_full + q if k > 0 else P_full
            K_full = P_full_pred / (P_full_pred + r)
            mu_full = mu_full_pred + K_full * (y - mu_full_pred)
            P_full = (1.0 - K_full) * P_full_pred

            # 事件触发滤波：先预测，再根据触发统计量决定是否发送观测。
            mu_pred = a * mu if k > 0 else mu
            P_pred = a * a * P + q if k > 0 else P
            K = P_pred / (P_pred + r)
            if trigger == "observation":
                stat = abs(y)
            elif trigger == "innovation":
                stat = abs(y - mu_pred)
            else:
                stat = abs(K * (y - mu_pred))
            gamma = float(stat > delta)
            trig[row_idx, k] = gamma
            if gamma > 0.5:
                mu = mu_pred + K * (y - mu_pred)
                P = (1.0 - K) * P_pred
            else:
                mu, P = _update_no_trigger(mu_pred, P_pred, r, delta, trigger, estimator, K)

            err[row_idx, k] = (x - mu) ** 2
            full_err[row_idx, k] = (x - mu_full) ** 2

    return err, full_err, trig


def threshold_for_target(a: float, q: float, r: float, rho: float, trigger: TriggerType) -> float:
    """用稳态高斯近似为目标通信率 rho 计算触发阈值。"""
    P, Pm, K, Abar, Kbar = scalar_steady_cov(a, q, 1.0, r)
    if trigger == "observation":
        sigma = np.sqrt(stationary_state_var_scalar(a, q) + r)
    else:
        sigma = np.sqrt(Pm + r)
        if trigger == "state":
            sigma *= abs(K)
    return float(sigma * norm.isf(rho / 2.0))


def truncated_normal_mean_var(mu: float, sigma2: float, lo: float, hi: float) -> tuple[float, float]:
    """计算一维高斯分布被截断到 [lo, hi] 后的均值和方差。"""
    sigma = np.sqrt(max(sigma2, 1e-15))
    alpha = (lo - mu) / sigma
    beta = (hi - mu) / sigma
    Z = norm.cdf(beta) - norm.cdf(alpha)
    if Z < 1e-14:
        return float(np.clip(mu, lo, hi)), 0.0
    mean = mu + sigma * (norm.pdf(alpha) - norm.pdf(beta)) / Z
    term = (alpha * norm.pdf(alpha) - beta * norm.pdf(beta)) / Z
    var = sigma2 * (1.0 + term - ((norm.pdf(alpha) - norm.pdf(beta)) / Z) ** 2)
    return float(mean), float(max(var, 1e-15))


def _update_no_trigger(mu_pred: float, P_pred: float, r: float, delta: float, trigger: TriggerType, estimator: EstimatorType, K: float) -> tuple[float, float]:
    """未触发发送时，根据“没有发送”这一信息更新事件滤波器。"""
    S = P_pred + r
    if estimator == "intermittent":
        return mu_pred, P_pred

    if trigger == "observation":
        center = 0.0
        lo, hi = -delta, delta
    else:
        center = mu_pred
        if trigger == "innovation":
            lo, hi = mu_pred - delta, mu_pred + delta
        else:
        # state 触发统计量是 |K * innovation|，因此反推 innovation 区间宽度为 delta / K。
            width = delta / max(abs(K), 1e-12)
            lo, hi = mu_pred - width, mu_pred + width

    if estimator == "set_valued_center":
        mu = mu_pred + K * (center - mu_pred)
        P = (1.0 - K) * P_pred
        return float(mu), float(max(P, 1e-15))

    # truncated_moment：利用删失条件下观测的条件一、二阶矩来更新。
    y_mean, y_var = truncated_normal_mean_var(mu_pred, S, lo, hi)
    mu = mu_pred + K * (y_mean - mu_pred)
    P = (1.0 - K) * P_pred + K * K * y_var
    return float(mu), float(max(P, 1e-15))


def run_scalar_filter(
    a: float = 0.90,
    q: float = 1.00,
    r: float = 1.00,
    rho: float = 0.2,
    n_steps: int = 3000,
    n_mc: int = 100,
    seed: int = 0,
    trigger: TriggerType = "observation",
    estimator: EstimatorType = "truncated_moment",
    burn_frac: float = 0.25,
    delta: float | None = None,
    jobs: int | None = 1,
) -> ScalarRunResult:
    """运行标量事件触发 Kalman 滤波 Monte Carlo，并返回 MSE 与经验通信率。"""
    rng = np.random.default_rng(seed)
    if delta is None:
        delta = threshold_for_target(a, q, r, rho, trigger)
    else:
        delta = float(delta)
    P_inf, Pm_inf, K_inf, Abar, Kbar = scalar_steady_cov(a, q, 1.0, r)
    state_var = stationary_state_var_scalar(a, q)

    worker_count = _resolve_jobs(jobs, n_mc)
    if worker_count > 1:
        # 多进程时按 Monte Carlo 轨迹切块；每条轨迹使用可复现的派生随机种子。
        chunks = [chunk.tolist() for chunk in np.array_split(np.arange(n_mc), worker_count) if len(chunk) > 0]
        tasks = [
            (chunk, a, q, r, n_steps, seed, trigger, estimator, delta, state_var)
            for chunk in chunks
        ]
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            parts = list(executor.map(_simulate_scalar_chunk, tasks))
        err = np.concatenate([part[0] for part in parts], axis=0)
        full_err = np.concatenate([part[1] for part in parts], axis=0)
        trig = np.concatenate([part[2] for part in parts], axis=0)
        burn = int(n_steps * burn_frac)
        return ScalarRunResult(
            mse=float(err[:, burn:].mean()),
            full_mse=float(full_err[:, burn:].mean()),
            rho_emp=float(trig[:, burn:].mean()),
            mse_path_mean=err.mean(axis=0),
            full_mse_path_mean=full_err.mean(axis=0),
            trigger_path_mean=trig.mean(axis=0),
        )

    err = np.zeros((n_mc, n_steps))
    full_err = np.zeros((n_mc, n_steps))
    trig = np.zeros((n_mc, n_steps))

    for m in range(n_mc):
        # 单进程路径与并行 worker 保持同一套滤波逻辑，便于调试。
        x = rng.normal(0.0, np.sqrt(state_var)) if abs(a) < 1 else 0.0
        mu = 0.0
        P = state_var if abs(a) < 1 else q
        mu_full = 0.0
        P_full = P
        for k in range(n_steps):
            # 第 k 步状态和观测。
            if k > 0:
                x = a * x + rng.normal(0.0, np.sqrt(q))
            y = x + rng.normal(0.0, np.sqrt(r))

            # 完整通信 Kalman 基线。
            mu_full_pred = a * mu_full if k > 0 else mu_full
            P_full_pred = a * a * P_full + q if k > 0 else P_full
            K_full = P_full_pred / (P_full_pred + r)
            mu_full = mu_full_pred + K_full * (y - mu_full_pred)
            P_full = (1.0 - K_full) * P_full_pred

            # 通信受限事件触发滤波器。
            mu_pred = a * mu if k > 0 else mu
            P_pred = a * a * P + q if k > 0 else P
            K = P_pred / (P_pred + r)
            if trigger == "observation":
                stat = abs(y)
            elif trigger == "innovation":
                stat = abs(y - mu_pred)
            else:
                stat = abs(K * (y - mu_pred))
            gamma = float(stat > delta)
            trig[m, k] = gamma
            if gamma > 0.5:
                mu = mu_pred + K * (y - mu_pred)
                P = (1.0 - K) * P_pred
            else:
                mu, P = _update_no_trigger(mu_pred, P_pred, r, delta, trigger, estimator, K)

            err[m, k] = (x - mu) ** 2
            full_err[m, k] = (x - mu_full) ** 2

    burn = int(n_steps * burn_frac)
    return ScalarRunResult(
        mse=float(err[:, burn:].mean()),
        full_mse=float(full_err[:, burn:].mean()),
        rho_emp=float(trig[:, burn:].mean()),
        mse_path_mean=err.mean(axis=0),
        full_mse_path_mean=full_err.mean(axis=0),
        trigger_path_mean=trig.mean(axis=0),
    )



def calibrate_threshold_bisection(
    a: float,
    q: float,
    r: float,
    rho_target: float,
    trigger: TriggerType,
    estimator: EstimatorType = "truncated_moment",
    n_steps: int = 800,
    n_mc: int = 20,
    seed: int = 0,
    burn_frac: float = 0.25,
    tol: float = 5e-3,
    max_iter: int = 18,
    jobs: int | None = 1,
) -> tuple[float, float, int]:
    """用二分法把触发阈值经验校准到目标通信率。

    observation 触发通常可直接使用解析高斯分位数。innovation/state 触发的统计量依赖
    事件滤波器自身轨迹，名义阈值可能偏离目标通信率，因此这里把仿真器视为
    delta -> rho_emp 的映射来做经验校准。
    """
    if not (0.0 < rho_target < 1.0):
        raise ValueError("rho_target must be in (0, 1)")

    nominal = threshold_for_target(a, q, r, rho_target, trigger)
    lo = 0.0
    hi = max(nominal, 1e-6)

    def eval_rho(delta_value: float, offset: int) -> float:
        res = run_scalar_filter(
            a=a, q=q, r=r, rho=rho_target, n_steps=n_steps, n_mc=n_mc,
            seed=seed + offset, trigger=trigger, estimator=estimator,
            burn_frac=burn_frac, delta=delta_value, jobs=jobs,
        )
        return res.rho_emp

    # 先扩张右端点，直到通信率低于目标值，保证二分区间有效。
    rho_hi = eval_rho(hi, 11)
    expand = 0
    while rho_hi > rho_target and expand < 20:
        hi *= 2.0
        rho_hi = eval_rho(hi, 23 + expand)
        expand += 1

    best_delta = hi
    best_rho = rho_hi
    for it in range(max_iter):
        mid = 0.5 * (lo + hi)
        rho_mid = eval_rho(mid, 101 + it)
        if abs(rho_mid - rho_target) < abs(best_rho - rho_target):
            best_delta, best_rho = mid, rho_mid
        if abs(rho_mid - rho_target) <= tol:
            return float(mid), float(rho_mid), it + 1
        # 除 Monte Carlo 噪声外，rho_emp 会随阈值增大而单调不增。
        if rho_mid > rho_target:
            lo = mid
        else:
            hi = mid
    return float(best_delta), float(best_rho), max_iter


def collect_trigger_stat_samples(
    a: float,
    q: float,
    r: float,
    rho: float,
    trigger: TriggerType,
    estimator: EstimatorType = "truncated_moment",
    n_steps: int = 600,
    n_mc: int = 20,
    seed: int = 0,
    burn_frac: float = 0.25,
    delta: float | None = None,
) -> tuple[np.ndarray, float]:
    """在事件滤波动力学下收集实际触发统计量样本。

    这是较快的 pilot 校准例程：递推逻辑与 ``run_scalar_filter`` 一致，但只保存
    burn-in 之后的触发统计量。返回的 rho 是给定阈值下的 pilot 通信率。
    """
    rng = np.random.default_rng(seed)
    if delta is None:
        delta = threshold_for_target(a, q, r, rho, trigger)
    P_inf, Pm_inf, K_inf, Abar, Kbar = scalar_steady_cov(a, q, 1.0, r)
    state_var = stationary_state_var_scalar(a, q)
    burn = int(n_steps * burn_frac)
    stats: list[float] = []
    n_trig = 0
    n_eval = 0
    for m in range(n_mc):
        x = rng.normal(0.0, np.sqrt(state_var)) if abs(a) < 1 else 0.0
        mu = 0.0
        P = state_var if abs(a) < 1 else q
        for k in range(n_steps):
            if k > 0:
                x = a * x + rng.normal(0.0, np.sqrt(q))
            y = x + rng.normal(0.0, np.sqrt(r))
            mu_pred = a * mu if k > 0 else mu
            P_pred = a * a * P + q if k > 0 else P
            K = P_pred / (P_pred + r)
            if trigger == "observation":
                stat = abs(y)
            elif trigger == "innovation":
                stat = abs(y - mu_pred)
            else:
                stat = abs(K * (y - mu_pred))
            gamma = float(stat > delta)
            if k >= burn:
                stats.append(float(stat))
                n_trig += int(gamma > 0.5)
                n_eval += 1
            if gamma > 0.5:
                mu = mu_pred + K * (y - mu_pred)
                P = (1.0 - K) * P_pred
            else:
                mu, P = _update_no_trigger(mu_pred, P_pred, r, delta, trigger, estimator, K)
    return np.asarray(stats, dtype=float), float(n_trig / max(n_eval, 1))


def calibrate_threshold_quantile_iter(
    a: float,
    q: float,
    r: float,
    rho_target: float,
    trigger: TriggerType,
    estimator: EstimatorType = "truncated_moment",
    n_steps: int = 600,
    n_mc: int = 20,
    seed: int = 0,
    burn_frac: float = 0.25,
    n_iter: int = 3,
) -> tuple[float, float, int]:
    """通过迭代 pilot 分位数经验校准触发阈值。

    相比二分法，该方法更快，足以生成诊断图。每轮在当前事件滤波动力学下仿真触发
    统计量，并把阈值设为经验 ``1-rho_target`` 分位数。
    """
    if not (0.0 < rho_target < 1.0):
        raise ValueError("rho_target must be in (0, 1)")
    delta = threshold_for_target(a, q, r, rho_target, trigger)
    rho_pilot = float("nan")
    for it in range(max(1, int(n_iter))):
        stats, rho_pilot = collect_trigger_stat_samples(
            a=a, q=q, r=r, rho=rho_target, trigger=trigger, estimator=estimator,
            n_steps=n_steps, n_mc=n_mc, seed=seed + 7919 * it,
            burn_frac=burn_frac, delta=delta,
        )
        if stats.size == 0:
            break
        delta = float(np.quantile(stats, 1.0 - rho_target, method="linear"))
    return float(delta), float(rho_pilot), int(max(1, n_iter))
