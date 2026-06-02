# WGN-minimax 通信受限状态估计实验复现工程

本工程与 `docs/report_source.md` 对齐，用于复现实验图、输出 CSV，并重点检查四类问题：Exp1 图像尺度、Exp2 理论/经验临界通信率标注、Exp4/Exp7 的 kappa 鲁棒性设置、Exp5 的经验通信率校准。

依赖环境：

```text
numpy>=1.21
scipy>=1.7
matplotlib>=3.5
pandas>=1.3
```

## 1. 安装与运行

```bash
cd wgn_minimax_repro_project
python -m pip install -r requirements.txt
python run_all.py --quick --out results
```

如需更稳定曲线，可运行：

```bash
python run_all.py --full --out results_full --jobs 8
```

单独运行关键实验：

```bash
python scripts/run_exp1.py --out results/exp1
python scripts/run_exp2.py --out results/exp2 --jobs 8
python scripts/run_exp4.py --out results/exp4
python scripts/run_exp5.py --out results/exp5 --jobs 8
python scripts/run_exp7.py --out results/exp7
```

> 注：Exp5 的校准阶段默认使用快速 pilot quantile calibration；`--full` 会增加 pilot 长度和 Monte Carlo 数。比较不同触发机制时应优先看 `exp5_trigger_mse_vs_empirical_rho.png`。

## 2. 本版关键修改

1. **参数对齐原报告，但不照抄曲线**：Exp1、Toy1、Exp3/Toy3、Exp5 统一使用 `a=0.90, q=1.00, r=1.00`。Exp1 保留真实 Monte Carlo 仿真结果，并额外给出从仿真数据拟合出的 scaling 参照线；不会手工画一条与原报告截图相似的 T1 曲线。
2. **标量 censoring 默认使用 truncated moment**：未触发时利用 `|Y_k| <= delta` 的 no-send 信息，这是实际估计中合理的信息利用方式。
3. **Exp2 对齐二模 MJLS 参数**：iid headline 设置为 `A_modes=[1.2,0.8]`, `pi=[0.5,0.5]`, `q=0.10`, `r=1.00`, `T=3000`, `ntrials=60`，理论临界率约 `0.0385`。工程仍额外输出 markov / persistent 模式，但分别使用自己的谱半径公式。
4. **Exp3/Toy3 对齐预算阈值**：使用 `rho_budget=0.30`，因此 `delta_star≈2.60`。
5. **Exp4 按原报告做 kappa 鲁棒性实验**：Part A 扫描 `a ∈ {0.50,0.60,0.70,0.80,0.90,0.95}`，固定 `q=r=1, rho=0.3`；Part B 在 full 模式生成 10 个随机 `(a,q,r)` 实例。
6. **Exp7 按原报告三维网格**：`rho=0.3`，`a ∈ {0.5,0.7,0.8,0.9}`，`q,r ∈ {0.5,1.0,2.0}`。输出仍称为 `kappa_proxy`，因为修正后的 T2 下界绝对常数尚未闭合。
7. **Exp5 使用 pilot 分位数校准**：每个 trigger 和每个目标通信率先校准阈值，再独立评估 MSE；比较时优先查看 `exp5_trigger_mse_vs_empirical_rho.png`。
8. **Exp6 使用原报告参数网格**：`(mu/sigma)^2 ∈ {0.04,0.10,0.25}`，`delta/sigma ∈ {0.5,1.0,1.5,2.0}`，但计算解析精确值而非 Monte Carlo 估计。

## 3. 实验对应关系

| 报告位置 | 脚本/输出目录 | 内容 |
|---|---|---|
| Toy1 | `scripts/run_toy1.py`, `results/toy1/` | intermittent、set_valued_center、truncated_moment 三种未触发处理方式 |
| Exp1 | `scripts/run_exp1.py`, `results/exp1/` | T1 上界、下界代理线、放大视图和额外误差尺度 |
| Exp2 | `scripts/run_exp2.py`, `results/exp2/` | MJLS 相变；理论临界率与经验临界率分开输出并标图 |
| Exp3 / Toy3 | `scripts/run_exp3.py`, `results/toy3_exp3/` | 阈值 `delta_star`、经验通信率和 MSE |
| Exp4 | `scripts/run_exp4.py`, `results/exp4/` | 原报告式 kappa 鲁棒性：`kappa vs a` 和随机实例 |
| Exp5 | `scripts/run_exp5.py`, `results/exp5/` | 阈值校准后比较 observation、innovation、state trigger |
| Exp6 / 12.1 | `scripts/run_exp6.py`, `results/exp6_12_1/` | `C_tc(a,x)`、`C_loc(x)`、`eta_exact(a,x)` 解析验证 |
| Exp7 | `scripts/run_exp7.py`, `results/exp7/` | `(a,q,r)` 网格上的 `kappa_proxy` 三维映射 |
| Theory 12.2 | `scripts/run_theory_compare.py`, `results/theory_12_2/` | 新旧 `eta` 与 `1/eta` 下界形状对比 |

## 4. 输出文件重点

```text
results/exp1/exp1_matched_bounds.png               # 左全尺度，右放大区
results/exp2/exp2_mjls_critical_rates.csv          # 理论临界通信率，由模型参数计算
results/exp2/exp2_mjls_empirical_critical.csv      # 经验临界通信率，由有限 horizon 诊断估计
results/exp4/exp4_kappa_robustness.csv             # Exp4 kappa proxy 鲁棒性
results/exp5/exp5_trigger_comparison.csv           # 校准阈值、经验通信率、MSE
results/exp5/exp5_trigger_mse_vs_empirical_rho.png # 按经验通信率比较 MSE
results/exp7/exp7_kappa_mapping.csv                # 三维 kappa proxy mapping
```

## 5. 注意事项

1. 本工程不是原作者未公开代码的逐行复刻，而是与修订报告一致的复现实验与诊断框架。
2. T2 下界绝对常数尚未完全闭合，因此 `new_lower_proxy` 和 `kappa_proxy` 仍是代理量。
3. `Exp2` 的经验临界点依赖扫描网格、horizon、Monte Carlo 次数、slope 阈值和 terminal MSE 阈值；它不能替代理论临界率。
4. 当前 `state` trigger 在代码中本质上是 `|K_k innovation|` 触发，并且触发后仍发送观测值。因此它不等同于原报告中可能使用的“本地状态估计触发且只发送状态估计”的实现；若要复现原文 Exp5 中 observation/innovation 明显优于 state-triggered 的结论，需要进一步按原文消息模型重写 state-triggered 通信内容。
