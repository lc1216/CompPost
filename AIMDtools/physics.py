"""AIMD 输运量的物理换算（纯函数，无 Qt 依赖，可独立单元测试）。

主要提供 Nernst–Einstein 离子电导率：由均方位移拟合得到的扩散系数换算成
宏观可比较的电导率，从而把「扩散 → 电导率 → 迁移机制」串成闭环。

单位约定与各工具报告保持一致：

* 扩散系数 ``D`` —— cm²/s
* 温度 ``T`` —— K
* 电导率 ``σ`` —— S/cm（固态电解质文献的常用单位）
"""
import numpy as np

from comppost_core.cancellation import check_cancel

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


#: 与时间轴逐帧对齐的 "全量" 序列键名。
#: 裁剪时必须整体处理，否则会与 ``time_ps_full`` 错位。
PER_FRAME_FULL_KEYS = (
    "time_ps_full",
    "msd_full", "msd_a_full", "msd_b_full", "msd_c_full", "msd_col_full",
    "rmsd_full", "rmsd_a_full", "rmsd_b_full", "rmsd_c_full",
    "rg_full", "rgx_full", "rgy_full", "rgz_full",
    "pc1_full", "pc2_full",
    "energies_full",
)


def trim_full_series(payload, origin_index):
    """把逐帧的 ``*_full`` 序列裁到 ``origin_index`` 之后（原地修改并返回）。

    用于「以 Start Frame 为起点」选项：勾选后起点之前的区间不再绘制。
    每原子的量（``rmsf_*``，形状为 ``(n_atoms,)``）不在 :data:`PER_FRAME_FULL_KEYS`
    中，因此保持原样。

    ``origin_index <= 0`` 时不做任何改动（保持历史行为）。
    """
    idx = int(origin_index)
    if idx <= 0:
        return payload
    cut = slice(idx, None)
    for key in PER_FRAME_FULL_KEYS:
        if key in payload:
            payload[key] = payload[key][cut]
    return payload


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


def resolve_origin_index(start_frame, n_frames, origin_at_start):
    """解析位移参考帧的下标。

    ``start_frame`` 是界面上 1-based 的 "Start Frame"。当 ``origin_at_start``
    为真时，以该帧为位移原点（于是 MSD / RMSD 在该帧恒为 0）；否则沿用历史
    行为，始终以第 0 帧为原点。

    下标会被夹到 ``0 .. n_frames-1``，避免越界。
    """
    n = int(n_frames)
    if n <= 0:
        raise ValueError("n_frames 必须为正")
    if not origin_at_start:
        return 0
    idx = int(start_frame) - 1
    return min(max(idx, 0), n - 1)


def relative_displacement(coords, origin_index=0):
    """逐原子相对位移 ``r(t) - r(origin)``，形状 ``(n_frames, n_atoms, 3)``。

    取 ``origin_index`` 为参考帧时，该帧的整条位移恒为 0，因此由它导出的
    MSD 与 RMSD 在参考帧处也必然为 0。
    """
    arr = np.asarray(coords, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("coords 需为 (n_frames, n_atoms, 3)")
    idx = int(origin_index)
    if not 0 <= idx < arr.shape[0]:
        raise ValueError(f"origin_index={idx} 超出帧范围 0..{arr.shape[0] - 1}")
    return arr - arr[idx:idx + 1]


def tamsd_tensor(coords, cancel_check=None):
    """时间平均（多时间原点）位移相关张量，亦称 TAMSD 张量。

    与单原点 MSD 不同，这里对**所有可能的时间起点**求平均：

    .. math::

        T_{ab}(\\tau) = \\frac{1}{(N-\\tau)M}\\sum_{i=1}^{M}\\sum_{t=0}^{N-1-\\tau}
        \\Delta r_{i,a}(t,\\tau)\\,\\Delta r_{i,b}(t,\\tau)

    其中 ``Δr_i(t, τ) = r_i(t+τ) - r_i(t)``。总 MSD(τ) = T_xx + T_yy + T_zz。

    Parameters
    ----------
    coords : (N, M, 3) ndarray
        已做周期展开的笛卡尔坐标（N 帧，M 个原子）。

    Returns
    -------
    (N, 3, 3) ndarray
        第 τ 个元素为滞后 τ 帧的相关张量；T(0) = 0。

    Notes
    -----
    用 FFT 计算互相关，复杂度 O(M·N log N)，避免 O(M·N²) 的逐滞后循环。
    """
    arr = np.asarray(coords, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("coords 需为 (n_frames, n_atoms, 3)")
    n_frames, n_atoms = arr.shape[0], arr.shape[1]
    if n_frames <= 1 or n_atoms == 0:
        return np.zeros((n_frames, 3, 3))

    # S_ab(t) = Σ_i r_i,a(t) r_i,b(t)
    S = np.einsum('tma,tmb->tab', arr, arr)                     # (N, 3, 3)
    csum = np.concatenate([np.zeros((1, 3, 3)), np.cumsum(S, axis=0)], axis=0)

    tau = np.arange(n_frames)
    A = csum[n_frames] - csum[tau]                              # Σ_{t=τ}^{N-1} S(t)
    B = csum[n_frames - tau]                                    # Σ_{t=0}^{N-1-τ} S(t)

    # 互相关 C_ab(τ) = Σ_i Σ_t r_i,a(t+τ) r_i,b(t)
    nfft = 1 << int(np.ceil(np.log2(max(2, 2 * n_frames - 1))))
    P = np.zeros((3, 3, nfft), dtype=complex)
    for i in range(n_atoms):
        check_cancel(cancel_check)
        F = np.fft.fft(arr[:, i, :], n=nfft, axis=0)            # (nfft, 3)
        for a in range(3):
            for b in range(a, 3):
                P[a, b] += F[:, a] * np.conj(F[:, b])
    for a in range(3):
        for b in range(a):
            P[a, b] = np.conj(P[b, a])

    C = np.zeros((n_frames, 3, 3))
    C_rev = np.zeros((n_frames, 3, 3))
    for a in range(3):
        for b in range(3):
            corr = np.fft.ifft(P[a, b]).real
            C[:, a, b] = corr[:n_frames]
            C_rev[0, a, b] = corr[0]
            if n_frames > 1:
                C_rev[1:, a, b] = corr[nfft - 1: nfft - n_frames: -1]

    denom = (n_frames - tau).astype(float) * n_atoms
    T = (A + B - C - C_rev) / denom[:, None, None]
    T[0] = 0.0
    return T


def tamsd_total(coords, cancel_check=None):
    """总的时间平均 MSD(τ) = tr[TAMSD 张量]，形状 ``(N,)``。"""
    T = tamsd_tensor(coords, cancel_check=cancel_check)
    return T[:, 0, 0] + T[:, 1, 1] + T[:, 2, 2]


# ---------------------------------------------------------------------------
# 扩散拟合诊断（拟合窗口、R²、分块误差）
# ---------------------------------------------------------------------------
#: 可选的扩散空间：标签 -> (笛卡尔维数 d, 纳入求和的笛卡尔分量下标)。
#: 依据 D = slope / (2d)：3D 的 xyz 总 MSD 除以 6，面内 xy 总 MSD 除以 4，
#: 单方向 MSD 除以 2。
DIFFUSION_SPACES = {
    "3D (xyz)": (3, (0, 1, 2)),
    "2D (xy)": (2, (0, 1)),
    "2D (xz)": (2, (0, 2)),
    "2D (yz)": (2, (1, 2)),
    "1D (x)": (1, (0,)),
    "1D (y)": (1, (1,)),
    "1D (z)": (1, (2,)),
}


def fit_window_indices(n_points, lo_pct, hi_pct):
    """把百分比拟合窗口换算为闭区间下标 ``(lo, hi)``。

    ``lo_pct`` / ``hi_pct`` 相对整条时间轴的长度（0–100）。越界值会被夹到
    [0, 100]；若顺序填反则互换；若窗口退化到不足两个点，则向两侧扩展一个点，
    尽量保证线性拟合有意义。返回的下标保证 ``0 <= lo < hi <= n_points-1``
    （当 ``n_points >= 2``）。
    """
    n = int(n_points)
    if n <= 0:
        return 0, -1
    if n == 1:
        return 0, 0
    lo_pct = float(np.clip(lo_pct, 0.0, 100.0))
    hi_pct = float(np.clip(hi_pct, 0.0, 100.0))
    if hi_pct < lo_pct:
        lo_pct, hi_pct = hi_pct, lo_pct
    lo = int(round(lo_pct / 100.0 * (n - 1)))
    hi = int(round(hi_pct / 100.0 * (n - 1)))
    if hi <= lo:
        if lo < n - 1:
            hi = lo + 1
        else:
            lo = hi - 1
    # 线性拟合至少需要 3 个点；窗口太窄时向两侧补足
    if n >= 3 and hi - lo < 2:
        if lo + 2 <= n - 1:
            hi = lo + 2
        else:
            lo = max(0, hi - 2)
    return lo, hi


def linear_fit_with_r2(x, y):
    """最小二乘直线拟合 ``y = slope*x + intercept``，返回 ``(slope, intercept, r2)``。

    ``R²`` 只描述所选窗口内的线性形状；它**不是**扩散系数的独立统计误差。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or x.size != y.size:
        return 0.0, 0.0, 0.0
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return float(slope), float(intercept), float(r2)


def linear_fit_r2_scan(x, y, lo_index=0, upper_pcts=None):
    """扫描拟合上限，返回每个上限对应的线性拟合 ``R²``。

    固定下界 ``lo_index``，把上界从时间轴的较小比例逐步放大到 100%，用于
    检查扩散系数对拟合窗口的敏感性（R² 高不代表采样误差小）。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = min(x.size, y.size)
    if upper_pcts is None:
        upper_pcts = np.arange(10.0, 101.0, 5.0)
    pcts = np.asarray(upper_pcts, dtype=float)
    r2_values = np.full(pcts.shape, np.nan, dtype=float)
    if n < 3:
        return pcts, r2_values
    lo = int(np.clip(lo_index, 0, n - 1))
    for i, pct in enumerate(pcts):
        hi = int(round(float(pct) / 100.0 * (n - 1)))
        hi = int(np.clip(hi, 0, n - 1))
        if hi - lo < 2:
            continue
        _slope, _intercept, r2 = linear_fit_with_r2(x[lo:hi + 1], y[lo:hi + 1])
        r2_values[i] = r2
    return pcts, r2_values


def split_blocks(n_frames, n_blocks):
    """把 ``n_frames`` 帧等分为 ``n_blocks`` 个不重叠区块。

    返回 ``[(start, stop), ...]``（``stop`` 开区间）。不足整数倍的尾部帧
    被丢弃，保证每个区块等长；当无法形成至少两个点的区块时返回空列表。
    """
    n_frames = int(n_frames)
    n_blocks = int(n_blocks)
    if n_frames < 2 or n_blocks < 1:
        return []
    block_len = n_frames // n_blocks
    if block_len < 2:
        return []
    return [(i * block_len, (i + 1) * block_len) for i in range(n_blocks)]
