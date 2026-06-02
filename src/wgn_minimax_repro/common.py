"""通用数学工具、绘图保存工具和通信收缩因子公式。

这些函数被多个实验复用，主要负责正态分布尾部量、修正后的 eta
收缩因子以及 matplotlib 中文字体配置。
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
from scipy.stats import norm

warnings.filterwarnings("ignore", message="Glyph .* missing from font.*")


def ensure_dir(path: str | Path) -> Path:
    """确保输出目录存在，并返回标准化后的 Path 对象。"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def phi(x: float | np.ndarray) -> float | np.ndarray:
    """标准正态密度函数 φ(x)。"""
    return norm.pdf(x)


def Phi_c(x: float | np.ndarray) -> float | np.ndarray:
    """标准正态右尾概率 1-Φ(x)。"""
    return norm.sf(x)


def normal_two_sided_threshold(rho: float) -> float:
    """给定双侧触发概率 rho，返回标准正态的对称阈值。"""
    rho = float(rho)
    if not (0.0 < rho < 1.0):
        raise ValueError("rho must be in (0, 1)")
    return float(norm.isf(rho / 2.0))


def c_loc(x: float | np.ndarray) -> float | np.ndarray:
    """局部 tail-control 常数 C_loc(x)，用于 a 接近 0 的极限。"""
    x = np.asarray(x)
    sf = norm.sf(x)
    return 1.0 + x * norm.pdf(x) / sf


def eta_new_from_rho(rho: float | np.ndarray) -> float | np.ndarray:
    """按修订报告公式由通信率 rho 计算新的 eta 收缩因子。"""
    rho_arr = np.asarray(rho, dtype=float)
    x = norm.isf(rho_arr / 2.0)
    val = c_loc(x) * rho_arr / np.maximum(1.0 - rho_arr, 1e-15)
    return np.minimum(1.0, val)


def eta_old_from_rho(rho: float | np.ndarray, C_old: float = 7.0) -> float | np.ndarray:
    """旧版本下界中使用的 eta 近似，默认常数为 7。"""
    rho_arr = np.asarray(rho, dtype=float)
    return np.minimum(1.0, C_old * rho_arr / np.maximum(1.0 - rho_arr, 1e-15))


def T_tail(b: float | np.ndarray, x: float | np.ndarray) -> float | np.ndarray:
    """计算带偏移 b 的双侧尾概率 P(|N(b,1)| > x)。"""
    return norm.sf(np.asarray(x) - np.asarray(b)) + norm.sf(np.asarray(x) + np.asarray(b))


def c_tc(a: float | np.ndarray, x: float | np.ndarray) -> float | np.ndarray:
    """计算 Q=N(0,1), P=N(a,1), S={|u|>x} 下的 tail-control 常数。"""
    a_arr = np.asarray(a, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    chi = np.expm1(a_arr * a_arr)
    rho = 2.0 * norm.sf(x_arr)
    N = np.exp(a_arr * a_arr) * T_tail(2.0 * a_arr, x_arr) - 2.0 * T_tail(a_arr, x_arr) + T_tail(0.0, x_arr)
    out = N / np.maximum(rho * chi, 1e-300)
    # Use the local limit when a is numerically zero.
    return np.where(np.abs(a_arr) < 1e-8, c_loc(x_arr), out)


def eta_exact(a: float | np.ndarray, x: float | np.ndarray) -> float | np.ndarray:
    """精确计算通信后卡方散度收缩比 chi^2(P_Z||Q_Z)/chi^2(P||Q)。"""
    a_arr = np.asarray(a, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    chi = np.expm1(a_arr * a_arr)
    rho = 2.0 * norm.sf(x_arr)
    N = np.exp(a_arr * a_arr) * T_tail(2.0 * a_arr, x_arr) - 2.0 * T_tail(a_arr, x_arr) + T_tail(0.0, x_arr)
    diff = T_tail(0.0, x_arr) - T_tail(a_arr, x_arr)  # P(S^c)-Q(S^c)
    chi_z = N + diff * diff / np.maximum(1.0 - rho, 1e-300)
    out = chi_z / np.maximum(chi, 1e-300)
    return np.where(np.abs(a_arr) < 1e-8, np.minimum(1.0, c_loc(x_arr) * rho / np.maximum(1.0 - rho, 1e-15)), out)


def c_phi_constant() -> float:
    """返回 T1 上界中使用的 φ 常数，保留报告里的保守下限。"""
    q = norm.ppf(0.75)
    return max(2.0, 1.0 / (4.0 * norm.pdf(q) ** 2))


def savefig(fig, path: str | Path) -> None:
    """统一保存图片：自动建目录、收紧布局并使用固定 dpi。"""
    path = Path(path)
    ensure_dir(path.parent)
    fig.tight_layout()
    fig.savefig(path, dpi=180)


def setup_matplotlib_fonts() -> str | None:
    """为 matplotlib 选择已安装的中文字体，避免图中中文乱码。"""
    from matplotlib import font_manager, rcParams

    preferred_fonts = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "Source Han Sans CN",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "Microsoft YaHei",
        "PingFang SC",
        "SimHei",
        "Arial Unicode MS",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((name for name in preferred_fonts if name in installed), None)

    # Always keep DejaVu as final fallback for math/latin glyphs.
    if chosen is not None:
        rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
        rcParams["font.family"] = "sans-serif"
    rcParams["axes.unicode_minus"] = False
    return chosen
