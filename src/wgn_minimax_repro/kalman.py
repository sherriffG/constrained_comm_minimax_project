"""Kalman 滤波相关的稳态协方差和 T1 上界辅助计算。"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are


def scalar_steady_cov(a: float, q: float, c: float = 1.0, r: float = 1.0, tol: float = 1e-12, max_iter: int = 100000) -> tuple[float, float, float, float]:
    """迭代求标量 Kalman 滤波的稳态后验方差、预测方差、增益和闭环系数。"""
    P = float(q)
    for _ in range(max_iter):
        # 标准 Riccati 递推：先预测，再根据观测更新后验方差。
        Pm = a * a * P + q
        S = c * c * Pm + r
        K = Pm * c / S
        Pn = (1.0 - K * c) * Pm
        if abs(Pn - P) <= tol * max(1.0, abs(P)):
            P = Pn
            break
        P = Pn
    Pm = a * a * P + q
    K = Pm * c / (c * c * Pm + r)
    Abar = a * (1.0 - K * c)
    Kbar = a * K
    return float(P), float(Pm), float(K), float(Abar), float(Kbar)


def vector_steady_cov(A: np.ndarray, C: np.ndarray, Q: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """求向量系统 x_{k+1}=Ax+w, y=Cx+v 的稳态后验协方差和 Kalman 增益。"""
    A = np.asarray(A, dtype=float)
    C = np.asarray(C, dtype=float)
    Q = np.asarray(Q, dtype=float)
    R = np.asarray(R, dtype=float)
    # solve_discrete_are 返回估计 Riccati 方程的稳定解，这里对应预测协方差。
    Pm = solve_discrete_are(A.T, C.T, Q, R)
    S = C @ Pm @ C.T + R
    K = Pm @ C.T @ np.linalg.inv(S)
    P = (np.eye(A.shape[0]) - K @ C) @ Pm
    return P, K


def stationary_state_var_scalar(a: float, q: float) -> float:
    """标量 AR(1) 状态的平稳方差；不稳定时返回有限代理值用于阈值缩放。"""
    if abs(a) >= 1.0:
        # 不稳定系统没有真实平稳方差，但阈值公式仍需要一个有限尺度。
        return q / max(1e-6, 1.0 - min(abs(a), 0.999) ** 2)
    return q / (1.0 - a * a)


def t1_upper_constant_scalar(a: float, q: float, r: float, c_phi: float) -> tuple[float, dict]:
    """计算标量 T1 上界常数，并返回便于写 CSV 的中间 Kalman 量。"""
    P, Pm, K, Abar, Kbar = scalar_steady_cov(a, q, 1.0, r)
    sigma_y2 = stationary_state_var_scalar(a, q) + r
    denom = max((1.0 - abs(Abar)) ** 2, 1e-12)
    c_upper = (Kbar * Kbar / denom) * c_phi * sigma_y2
    info = dict(P_inf=P, P_pred=Pm, K=K, Abar=Abar, Kbar=Kbar, sigma_y2=sigma_y2)
    return float(c_upper), info
