"""AIMD 输运量的物理换算（纯函数，无 Qt 依赖，可独立单元测试）。

主要提供 Nernst–Einstein 离子电导率：由均方位移拟合得到的扩散系数换算成
宏观可比较的电导率，从而把「扩散 → 电导率 → 迁移机制」串成闭环。

单位约定与各工具报告保持一致：

* 扩散系数 ``D`` —— cm²/s
* 温度 ``T`` —— K
* 电导率 ``σ`` —— S/cm（固态电解质文献的常用单位）
"""
import numpy as np

ELEMENTARY_CHARGE = 1.602176634e-19   # C
BOLTZMANN = 1.380649e-23              # J/K

A3_TO_M3 = 1e-30                      # Å³ -> m³
CM2_S_TO_M2_S = 1e-4                  # cm²/s -> m²/s
S_M_TO_S_CM = 1e-2                    # S/m -> S/cm


def number_density(n_ions, volume_A3):
    """载流子数密度 n = N / V，返回 m⁻³。"""
    volume_A3 = float(volume_A3)
    if volume_A3 <= 0:
        raise ValueError("volume_A3 必须为正")
    return float(n_ions) / (volume_A3 * A3_TO_M3)


def nernst_einstein_sigma(D_cm2_s, n_m3, z=1, T=300.0):
    """Nernst–Einstein 离子电导率。

    ``σ = n (z·e)² D / (k_B T)``

    Parameters
    ----------
    D_cm2_s : float or ndarray
        扩散系数，cm²/s（标量或张量分量均可）。
    n_m3 : float
        可动载流子数密度，m⁻³（用 :func:`number_density` 换算）。
    z : int
        载流子电荷数：Li⁺ / Na⁺ 取 1，Mg²⁺ 取 2，Al³⁺ 取 3。
    T : float
        温度，K。

    Returns
    -------
    float or ndarray
        电导率，S/cm。
    """
    if T <= 0:
        raise ValueError("T 必须为正")
    D_si = np.asarray(D_cm2_s, dtype=float) * CM2_S_TO_M2_S
    sigma_si = n_m3 * (z * ELEMENTARY_CHARGE) ** 2 * D_si / (BOLTZMANN * T)  # S/m
    sigma_cm = sigma_si * S_M_TO_S_CM
    return float(sigma_cm) if np.ndim(sigma_cm) == 0 else sigma_cm


def sigma_tensor(D_tensor_cm2_s, n_m3, z=1, T=300.0):
    """把 3×3 扩散张量逐分量换算成电导率张量（S/cm）。"""
    return nernst_einstein_sigma(np.asarray(D_tensor_cm2_s, dtype=float), n_m3, z=z, T=T)


def sigma_isotropic(D_tensor_cm2_s, n_m3, z=1, T=300.0):
    """各向异性情况的标量电导率：取张量迹的平均 σ = (σxx+σyy+σzz)/3。"""
    tensor = sigma_tensor(D_tensor_cm2_s, n_m3, z=z, T=T)
    return float(np.trace(tensor) / 3.0)


def migration_barrier_1d(free_energy):
    """从一维自由能曲线提取迁移能垒。

    ``ΔG‡ = max(F) - min(F)``，同时返回鞍点位置（最大值下标）。

    Parameters
    ----------
    free_energy : array_like
        沿反应坐标的自由能，单位任意（eV 通常）。

    Returns
    -------
    (dG, saddle_index) : (float, int)
    """
    F = np.asarray(free_energy, dtype=float).ravel()
    if F.size == 0:
        return 0.0, -1
    saddle = int(np.argmax(F))
    return float(F[saddle] - np.min(F)), saddle
