"""
DMDc 降阶模型 — 热力耦合 (Python 实现)
算法与 C++ 版本完全一致，直接读取 data.csv 运行

Reference: Proctor, Brunton & Kutz (2014)
"""
import numpy as np
from scipy import linalg
import time
import csv
from collections import OrderedDict

# ============================================================
#  1. 读取数据
# ============================================================
def read_data(filepath):
    """读取 data.csv，返回 T/Ux/Uy 快照矩阵"""
    print(f"读取 {filepath} ...")

    data = OrderedDict()  # time -> {node_id: (x, y, t_fom, ux, uy)}

    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)  # 跳过表头
        for row in reader:
            if len(row) < 7:
                continue
            t_val = float(row[0])
            nid   = int(row[1])
            x, y  = float(row[2]), float(row[3])
            t_fom = float(row[4])
            ux    = float(row[5])
            uy    = float(row[6])

            if t_val not in data:
                data[t_val] = OrderedDict()
            data[t_val][nid] = (x, y, t_fom, ux, uy)

    times = list(data.keys())
    n_times = len(times)
    n_nodes = len(data[times[0]])

    T  = np.zeros((n_nodes, n_times))
    Ux = np.zeros((n_nodes, n_times))
    Uy = np.zeros((n_nodes, n_times))
    node_x = np.zeros(n_nodes)
    node_y = np.zeros(n_nodes)

    for ti, t_val in enumerate(times):
        for ni, (nid, vals) in enumerate(data[t_val].items()):
            x, y, t_fom, ux, uy = vals
            T[ni, ti]  = t_fom
            Ux[ni, ti] = ux
            Uy[ni, ti] = uy
            if ti == 0:
                node_x[ni] = x
                node_y[ni] = y

    print(f"  节点数: {n_nodes}")
    print(f"  时间步: {n_times}")
    print(f"  时间范围: {times[0]} ~ {times[-1]}")

    return T, Ux, Uy, times, node_x, node_y

# ============================================================
#  2. DMDc 算法
# ============================================================
def dmdc_compute(X, Xp, Upsilon, rank_r, rank_p=-1):
    """
    DMDc 分解

    X      : 状态快照 (n x m)
    Xp     : 移位快照 (n x m)
    Upsilon: 控制输入 (l x m)
    rank_r : 输出空间截断阶数
    rank_p : 输入空间截断阶数 (-1=自动)
    """
    n, m = X.shape
    l = Upsilon.shape[0]

    # Step 1: 增广矩阵 Omega = [X; Upsilon]
    Omega = np.vstack([X, Upsilon])  # (n+l) x m

    # Step 2: SVD of Omega (输入空间)
    U_tilde_full, S_tilde_full, Vt_tilde_full = linalg.svd(Omega, full_matrices=False)

    if rank_p <= 0:
        # 自动选择：保留 99.99% 能量
        energy = np.cumsum(S_tilde_full**2) / np.sum(S_tilde_full**2)
        rank_p = np.searchsorted(energy, 0.9999) + 1
        rank_p = min(rank_p, len(S_tilde_full))

    p = min(rank_p, len(S_tilde_full))
    U_tilde = U_tilde_full[:, :p]
    S_tilde = S_tilde_full[:p]
    V_tilde = Vt_tilde_full[:p, :].T  # m x p

    # Step 3: SVD of X' (输出空间)
    U_hat_full, S_hat_full, Vt_hat_full = linalg.svd(Xp, full_matrices=False)
    r = min(rank_r, len(S_hat_full))
    U_hat = U_hat_full[:, :r]
    S_hat = S_hat_full[:r]
    V_hat = Vt_hat_full[:r, :].T  # m x r

    # Step 4: 降阶算子
    U1 = U_tilde[:n, :]     # n x p (状态部分)
    U2 = U_tilde[n:, :]     # l x p (控制部分)

    # M = X' V_tilde Sigma_tilde^{-1}
    S_tilde_inv = np.diag(1.0 / S_tilde)
    M = Xp @ V_tilde @ S_tilde_inv  # n x p

    # A_tilde = U_hat^T M U1^T U_hat
    A_tilde = U_hat.T @ M @ U1.T @ U_hat  # r x r

    # B_tilde = U_hat^T M U2^T
    B_tilde = U_hat.T @ M @ U2.T  # r x l

    # Step 5: 特征分解
    eigenvalues, W = linalg.eig(A_tilde)

    # Step 6: 动态模态
    Phi = (M @ U1.T @ U_hat).astype(complex) @ W  # n x r

    return {
        'A_tilde': A_tilde,
        'B_tilde': B_tilde,
        'U_hat': U_hat,
        'Phi': Phi,
        'eigenvalues': eigenvalues,
        'W': W,
        'rank_r': r,
        'rank_p': p,
    }

def dmdc_predict(result, x0, U_future):
    """用降阶模型预测"""
    U_hat = result['U_hat']
    A_tilde = result['A_tilde']
    B_tilde = result['B_tilde']

    steps = U_future.shape[1]
    n = x0.shape[0]

    # 投影到降阶空间
    x_r = U_hat.T @ x0

    X_pred = np.zeros((n, steps))
    for k in range(steps):
        x_r = A_tilde @ x_r + B_tilde @ U_future[:, k]
        X_pred[:, k] = U_hat @ x_r

    return X_pred

# ============================================================
#  3. 奇异值分析 — 自动推荐截断阶数
# ============================================================
def analyze_svd(Xp):
    """分析 X' 的奇异值谱，推荐最优 r"""
    _, S, _ = linalg.svd(Xp, full_matrices=False)

    total_energy = np.sum(S**2)
    energy_per_mode = S**2 / total_energy
    cumulative_energy = np.cumsum(S**2) / total_energy

    # 能量阈值法
    r_99   = np.searchsorted(cumulative_energy, 0.99) + 1
    r_999  = np.searchsorted(cumulative_energy, 0.999) + 1
    r_9999 = np.searchsorted(cumulative_energy, 0.9999) + 1

    # 拐点法：log(sigma) 的二阶差分曲率
    recommended_r = 1
    if len(S) > 2:
        log_s = np.log(np.maximum(S, 1e-300))
        max_curv = -1
        for i in range(1, len(S) - 1):
            d1 = log_s[i] - log_s[i-1]
            d2 = log_s[i+1] - 2*log_s[i] + log_s[i-1]
            curv = abs(d2) / (1 + d1**2)**1.5
            if curv > max_curv:
                max_curv = curv
                recommended_r = i + 1

    return {
        'singular_values': S,
        'energy_per_mode': energy_per_mode,
        'cumulative_energy': cumulative_energy,
        'recommended_r': recommended_r,
        'r_99': r_99,
        'r_999': r_999,
        'r_9999': r_9999,
    }

# ============================================================
#  4. 主程序
# ============================================================
def main():
    print("=" * 50)
    print("  DMDc 降阶模型 — 热力耦合")
    print("=" * 50)
    print()

    # 读取数据
    t0 = time.time()
    T, Ux, Uy, times, node_x, node_y = read_data("data/data.csv")
    t_io = time.time()
    print(f"  读取耗时: {(t_io - t0)*1000:.1f} ms\n")

    n_nodes = T.shape[0]
    n_times = T.shape[1]
    m = n_times - 1

    # 构造 DMDc 矩阵
    # 状态 = [Ux; Uy], 控制 = T
    state = np.vstack([Ux, Uy])          # (2*n_nodes) x n_times
    X  = state[:, :-1]                    # 状态 x_k
    Xp = state[:, 1:]                     # 状态 x_{k+1}
    U  = T[:, :-1]                        # 控制 u_k (温度场)

    n = X.shape[0]
    l = U.shape[0]

    print(f"  状态维度  n = {n}  (Ux: {n_nodes} + Uy: {n_nodes})")
    print(f"  控制维度  l = {l}  (温度场)")
    print(f"  快照对数  m = {m}")
    print()

    # ---- 奇异值分析 ----
    sva = analyze_svd(Xp)

    print("=" * 56)
    print("  奇异值分析 (X' 输出空间)")
    print("=" * 56)
    print(f"{'模态':>6} {'奇异值':>18} {'能量占比(%)':>14} {'累积能量(%)':>14}")
    print("-" * 56)
    for i in range(len(sva['singular_values'])):
        print(f"{i+1:>6} {sva['singular_values'][i]:>18.6e} "
              f"{sva['energy_per_mode'][i]*100:>14.4f} "
              f"{sva['cumulative_energy'][i]*100:>14.4f}")

    print(f"\n  推荐截断阶数:")
    print(f"    拐点法 (elbow)   : r = {sva['recommended_r']}")
    print(f"    99%   能量保留   : r = {sva['r_99']}")
    print(f"    99.9% 能量保留   : r = {sva['r_999']}")
    print(f"    99.99% 能量保留  : r = {sva['r_9999']}")

    best_r = sva['recommended_r']
    print(f"\n  >> 自动选择 rank_r = {best_r} (拐点法)\n")

    # ---- 阶数遍历 ----
    print("=" * 92)
    print("  阶数遍历")
    print("=" * 92)
    print(f"{'rank_r':>8} {'能量(%)':>12} {'平均L2误差':>18} {'最大L2误差':>18} {'分解(ms)':>12} {'预测(ms)':>12}  备注")
    print("-" * 92)

    rmax = min(48, m)
    sweep_results = []

    for r in range(1, rmax + 1):
        t1 = time.time()
        res = dmdc_compute(X, Xp, U, rank_r=r)
        t2 = time.time()

        x0 = X[:, 0]
        t3 = time.time()
        Xpred = dmdc_predict(res, x0, U)
        t4 = time.time()

        # 相对 L2 误差
        errors = np.zeros(m)
        for k in range(m):
            denom = np.linalg.norm(Xp[:, k])
            if denom > 0:
                errors[k] = np.linalg.norm(Xpred[:, k] - Xp[:, k]) / denom
            else:
                errors[k] = np.linalg.norm(Xpred[:, k] - Xp[:, k])

        mean_err = np.mean(errors)
        max_err = np.max(errors)
        t_decomp = (t2 - t1) * 1000
        t_pred = (t4 - t3) * 1000
        energy_pct = sva['cumulative_energy'][r-1] * 100

        note = ""
        if r == sva['recommended_r']:
            note += "  <-- 拐点"
        if r == sva['r_99']:
            note += "  [99%]"
        if r == sva['r_999']:
            note += "  [99.9%]"

        print(f"{r:>8} {energy_pct:>12.4f} {mean_err:>18.6e} {max_err:>18.6e} "
              f"{t_decomp:>12.2f} {t_pred:>12.2f}{note}")

        sweep_results.append((r, energy_pct, mean_err, max_err, t_decomp, t_pred))

    # ---- 用最优 r 运行并输出详细结果 ----
    print(f"\n{'='*50}")
    print(f"  详细结果 (rank_r = {best_r})")
    print(f"{'='*50}")

    t1 = time.time()
    res = dmdc_compute(X, Xp, U, rank_r=best_r)
    t2 = time.time()

    x0 = X[:, 0]
    t3 = time.time()
    Xpred = dmdc_predict(res, x0, U)
    t4 = time.time()

    t_decomp = (t2 - t1) * 1000
    t_pred = (t4 - t3) * 1000

    errors = np.zeros(m)
    for k in range(m):
        denom = np.linalg.norm(Xp[:, k])
        errors[k] = np.linalg.norm(Xpred[:, k] - Xp[:, k]) / max(denom, 1e-30)

    print(f"  平均相对 L2 误差 : {np.mean(errors):.6e}")
    print(f"  最大相对 L2 误差 : {np.max(errors):.6e}")
    print(f"  分解耗时         : {t_decomp:.2f} ms")
    print(f"  预测耗时         : {t_pred:.2f} ms")
    print(f"  ROM 总耗时       : {t_decomp + t_pred:.2f} ms")

    # 逐时间步误差
    print(f"\n---- 逐时间步误差 ----")
    for k in range(m):
        print(f"  t = {times[k+1]:>8.1f}  相对L2误差 = {errors[k]:.6e}")

    # 特征值
    print(f"\n---- 特征值 (离散时间) ----")
    for i, ev in enumerate(res['eigenvalues']):
        print(f"  lambda_{i} = {ev.real:.6f} + {ev.imag:.6f}i   |lambda| = {abs(ev):.6f}")

    # ---- 写入结果 ----
    Ux_pred = Xpred[:n_nodes, :]
    Uy_pred = Xpred[n_nodes:, :]

    out_path = "data/dmdc_result.csv"
    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Time','NodeID','X','Y','T_FOM','Ux_FOM','Uy_FOM',
                         'Ux_DMDc','Uy_DMDc','Err_Ux','Err_Uy'])
        for k in range(m):
            t_val = times[k + 1]
            for ni in range(n_nodes):
                ux_fom = Ux[ni, k+1] if k+1 < n_times else 0
                uy_fom = Uy[ni, k+1] if k+1 < n_times else 0
                ux_dmd = Ux_pred[ni, k]
                uy_dmd = Uy_pred[ni, k]
                err_ux = abs(ux_dmd - ux_fom)
                err_uy = abs(uy_dmd - uy_fom)
                writer.writerow([f"{t_val:.6f}", ni, f"{node_x[ni]:.6f}", f"{node_y[ni]:.6f}",
                                 f"{T[ni, k+1]:.6e}", f"{ux_fom:.6e}", f"{uy_fom:.6e}",
                                 f"{ux_dmd:.6e}", f"{uy_dmd:.6e}", f"{err_ux:.6e}", f"{err_uy:.6e}"])

    print(f"\n  结果已写入: {out_path}")
    print("完成。")

if __name__ == "__main__":
    main()
