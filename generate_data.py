"""
生成热力耦合合成数据 —— 受热膨胀的二维薄板
温度场（控制）驱动位移场（状态）

物理场景：
- 30mm x 14mm 薄板，左边固定，右边自由
- 初始温度 20°C，左边施加随时间升高的热源（20→600°C）
- 温度通过热传导扩散，热膨胀驱动位移

网格：49 x 22 = 1078 节点（接近用户说的1082）
时间：49 步（从 t=20s 到 t=1000s）
"""
import numpy as np

# ---- 网格参数 ----
nx, ny = 49, 22          # 网格节点数
Lx, Ly = 0.030, 0.014    # 板尺寸 (m)
n_nodes = nx * ny         # 1078 节点
n_times = 49              # 49 个时间步

x = np.linspace(0, Lx, nx)
y = np.linspace(0, Ly, ny)
XX, YY = np.meshgrid(x, y)  # ny x nx
node_x = XX.flatten()  # 1078
node_y = YY.flatten()

# ---- 时间 ----
times = np.linspace(20, 1000, n_times)  # 20s ~ 1000s

# ---- 材料参数 ----
alpha_thermal = 12e-6     # 热膨胀系数 (1/K), 钢
kappa = 50.0              # 热导率 W/(m·K)
rho_cp = 3.5e6            # 密度×比热 J/(m³·K)
diffusivity = kappa / rho_cp  # 热扩散率

T0 = 20.0                 # 初始温度
T_left_max = 600.0        # 左边界最高温度

# ---- 生成温度场（解析近似：1D 热传导 + 2D 扰动）----
T_snapshots = np.zeros((n_nodes, n_times))

for ti, t in enumerate(times):
    # 左边界温度随时间升高
    T_left = T0 + (T_left_max - T0) * (1 - np.exp(-t / 300.0))

    # 1D 热传导解析解（误差函数近似）
    # T(x,t) = T0 + (T_left - T0) * erfc(x / (2*sqrt(diffusivity*t)))
    from scipy.special import erfc

    for ni in range(n_nodes):
        xi = node_x[ni]
        yi = node_y[ni]

        # 主要沿 x 方向传导
        T_1d = T0 + (T_left - T0) * erfc(xi / (2 * np.sqrt(diffusivity * max(t, 1.0))))

        # 加一点 y 方向的扰动（边界散热效应）
        y_factor = 1.0 - 0.05 * np.sin(np.pi * yi / Ly)

        T_snapshots[ni, ti] = T_1d * y_factor

# ---- 生成位移场（热膨胀近似）----
# 简化：位移 ≈ alpha * integral(T(x)-T0, 0, x)
# 加上泊松效应的 y 方向位移
Ux_snapshots = np.zeros((n_nodes, n_times))
Uy_snapshots = np.zeros((n_nodes, n_times))
nu = 0.3  # 泊松比

for ti in range(n_times):
    T_field = T_snapshots[:, ti].reshape(ny, nx)

    for j in range(ny):
        # x 方向位移：沿 x 积分温度增量
        dT = T_field[j, :] - T0
        ux_cumulative = np.cumsum(dT) * (Lx / (nx - 1)) * alpha_thermal
        Ux_snapshots[j * nx:(j + 1) * nx, ti] = ux_cumulative

        # y 方向位移：泊松效应 + 弯曲
        y_pos = y[j]
        # 温度梯度产生的弯曲
        avg_dT = np.mean(dT)
        Uy_snapshots[j * nx:(j + 1) * nx, ti] = (
            -nu * alpha_thermal * avg_dT * y_pos +
            0.3 * alpha_thermal * dT * y_pos  # 局部热变形
        )

    # 左端固定边界条件
    for j in range(ny):
        Ux_snapshots[j * nx, ti] = 0.0

# 添加微小噪声模拟数值误差
np.random.seed(42)
T_snapshots  += np.random.randn(*T_snapshots.shape) * 1e-6
Ux_snapshots += np.random.randn(*Ux_snapshots.shape) * 1e-14
Uy_snapshots += np.random.randn(*Uy_snapshots.shape) * 1e-14

# ---- 保存为 data.csv（和队友格式一致）----
print(f"节点数: {n_nodes}")
print(f"时间步: {n_times}")
print(f"温度范围: {T_snapshots.min():.1f} ~ {T_snapshots.max():.1f} °C")
print(f"Ux 范围: {Ux_snapshots.min():.6e} ~ {Ux_snapshots.max():.6e} m")
print(f"Uy 范围: {Uy_snapshots.min():.6e} ~ {Uy_snapshots.max():.6e} m")

with open("data/data.csv", "w") as f:
    f.write("Time,NodeID,X,Y,T_FOM,Ux_FOM,Uy_FOM\n")
    row_id = 0
    for ti, t in enumerate(times):
        for ni in range(n_nodes):
            f.write(f"{t:.6f},{ni},{node_x[ni]:.6f},{node_y[ni]:.6f},"
                    f"{T_snapshots[ni,ti]:.6e},{Ux_snapshots[ni,ti]:.6e},"
                    f"{Uy_snapshots[ni,ti]:.6e}\n")
            row_id += 1

print(f"写入 data/data.csv: {row_id} 行")
print(f"矩阵维度: 状态 n={2*n_nodes} (Ux+Uy), 控制 l={n_nodes} (T), 快照对 m={n_times-1}")
