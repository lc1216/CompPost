"""周期性边界（PBC）工具：最近像归约与轨迹展开。

时间序列分析（MSD/TAMSD、应变、叠加导出等）必须对**相邻帧**的位移取最近像
并累加，而不能对任意两帧的总位移重新套最小镜像——否则粒子每跨过一次周期
边界，展开历史就会丢掉一整格位移。

本模块实现：

* :func:`minimum_image_fractional` —— 对分数位移归约到笛卡尔距离最短的
  周期像。对**倾斜晶胞**做有界整数搜索，而不是逐分量取整；逐分量取整
  仅在晶格矢量两两正交时才是最短像（六方晶胞就可能给出更长的像）。
* :func:`unwrap_trajectory` —— 逐帧展开并返回诊断信息，提示“接近半盒”的
  相邻帧步长。

.. note::
   最近像法无法检测**真实位移超过半个晶胞**的情形：这种跳跃会被混叠成
   短步长（如 0.7a 被当成 -0.3a），丢失的跨胞次数不能事后恢复。诊断信息
   只能提示接近半盒的步长，不能证明采样足够密集——轨迹输出必须足够密，
   或改用更小的保存间隔。
"""
from __future__ import annotations

import numpy as np

from comppost_core.cancellation import check_cancel

__all__ = [
    "minimum_image_fractional",
    "unwrap_trajectory",
    "format_ambiguity_warning",
    "COM_DRIFT_MODES",
    "remove_com_drift",
]

#: 有界搜索允许的最大候选整数平移数（防止病态晶胞把内存/时间撑爆）
_MAX_CANDIDATES = 5000

#: 与 AIMD 界面一致的质心漂移校正模式
COM_DRIFT_MODES = ("None", "Fix Framework Drift", "Fix All Atoms Drift")


def _reciprocal_column_norms(cell: np.ndarray) -> np.ndarray:
    """返回倒易基（A⁻¹ 的列）的模长；用于分数分量上界与晶面间距。"""
    return np.linalg.norm(np.linalg.inv(cell), axis=0)


def minimum_image_fractional(diff_frac, cell):
    """把分数坐标位移归约到笛卡尔距离最短的周期像。

    对分数位移 ``d`` 与整数向量 ``n``，候选位移为 ``(d - n) @ cell``；
    本函数返回使该笛卡尔长度最小的 ``d - n``。

    Parameters
    ----------
    diff_frac : array_like, shape (..., 3)
        分数坐标位移（可为任意实数值，已回卷或未回卷均可）。
    cell : array_like, shape (3, 3)
        晶格矩阵，**行向量**为晶格矢量（与程序其余部分一致）。

    Returns
    -------
    ndarray, shape (..., 3)
        归约后的分数位移。乘以 ``cell`` 即得最短的笛卡尔位移。

    Notes
    -----
    晶格矢量两两正交时，逐分量取整即为最短像（快速路径）。倾斜晶胞下
    则根据倒易基模长给出有界的整数搜索范围；候选平移的界推导如下：

    设初值 ``u = d - round(d) ∈ [-0.5, 0.5]³``，``L0 = max |u @ cell|``。
    最优像的笛卡尔长度不超过 ``L0``，故其第 i 个分数分量的改变量满足
    ``|Δs_i| ≤ ||b_i|| · L0``（``b_i`` 为倒易基）。因此整数平移的每个分量
    只需在 ``floor(0.5 + ||b_i|| L0)`` 范围内枚举。
    """
    d = np.asarray(diff_frac, dtype=float)
    cell = np.asarray(cell, dtype=float)
    if cell.shape != (3, 3):
        raise ValueError("cell 需为 (3, 3)")
    if d.ndim == 0 or d.shape[-1] != 3:
        raise ValueError("diff_frac 最后一维需为 3")
    if d.size == 0:
        return d.copy()

    # 快速路径：晶格矢量两两正交（晶格可以是整体旋转过的）
    gram = cell @ cell.T
    off_diag = gram - np.diag(np.diag(gram))
    scale = max(1.0, float(np.max(np.abs(gram))))
    if np.allclose(off_diag, 0.0, atol=1e-9 * scale):
        return d - np.round(d)

    n0 = np.round(d)
    u = d - n0                                   # 分量 ∈ [-0.5, 0.5]
    shape = u.shape
    flat = u.reshape(-1, 3)
    cart0 = flat @ cell
    l0 = np.linalg.norm(cart0, axis=1)
    l_max = float(np.max(l0)) if l0.size else 0.0

    b_norms = _reciprocal_column_norms(cell)
    limits = np.floor(0.5 + b_norms * l_max).astype(int)
    candidate_count = int(np.prod(2 * limits + 1))
    if candidate_count > _MAX_CANDIDATES:
        raise ValueError(
            "晶胞过于倾斜，最近像搜索的候选数超过上限 "
            f"({candidate_count} > {_MAX_CANDIDATES})；请检查晶格或使用约化晶格。"
        )

    ranges = [range(-int(k), int(k) + 1) for k in limits]
    shifts = np.array(
        [(i, j, k) for i in ranges[0] for j in ranges[1] for k in ranges[2]],
        dtype=float,
    )
    cand = flat[:, None, :] - shifts[None, :, :]        # (B, M, 3)
    cart = cand @ cell                                  # (B, M, 3)
    d2 = np.einsum("bmi,bmi->bm", cart, cart)
    best = np.argmin(d2, axis=1)
    result = cand[np.arange(flat.shape[0]), best]
    return result.reshape(shape)


def unwrap_trajectory(raw_cart_all, cell_data, idx_cell, *, warn_fraction=0.45,
                      cancel_check=None):
    """把周期性轨迹展开为连续的笛卡尔坐标（相邻帧最近像 + 累积）。

    Parameters
    ----------
    raw_cart_all : (n_frames, n_atoms, 3) array
        逐帧原始（已回卷）笛卡尔坐标。
    cell_data : sequence of (3, 3) arrays
        出现过的晶格矩阵（行向量为晶格矢量）。
    idx_cell : sequence of int
        每帧对应 ``cell_data`` 的下标。
    warn_fraction : float or None
        相邻帧最近像位移长度超过 ``warn_fraction × d_min``（``d_min`` 为最短
        晶面间距）时计入诊断。``None`` 关闭该统计。

    Returns
    -------
    unwrapped_cart : (n_frames, n_atoms, 3) ndarray
    diagnostics : dict
        * ``n_ambiguous``：超过阈值的 (frame, atom) 计数；
        * ``max_step_fraction``：所有相邻步中最长的 ``|Δr| / d_min``；
        * ``ambiguous_frames``：去重后最多 10 个帧号；
        * ``warn_fraction``：使用的阈值。

    Notes
    -----
    * 每帧使用**自己的**晶格矩阵，因此不会套用“固定 A 累积式”；变胞（NPT）
      轨迹的坐标连续性可以保持。但 MSD/TAMSD 会混入盒长涨落的仿射形变贡献，
      若只关心定体积自扩散，请在目标密度平衡后使用固定晶胞生产采样，或自行
      做仿射校正。
    * 该方法能正确还原跨胞次数的前提是相邻保存帧间的真实位移小于半个晶胞。
      超过半盒的真实跳跃会被混叠为短步长，无法从轨迹中检测或恢复；诊断信息
      仅提示接近半盒的帧，不能替代足够密集的输出。
    """
    raw = np.asarray(raw_cart_all, dtype=float)
    if raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError("raw_cart_all 需为 (n_frames, n_atoms, 3)")
    n_frames, n_atoms = raw.shape[0], raw.shape[1]
    unwrapped = np.zeros_like(raw)
    diagnostics = {
        "n_ambiguous": 0,
        "max_step_fraction": 0.0,
        "ambiguous_frames": [],
        "warn_fraction": warn_fraction,
    }
    if n_frames == 0 or n_atoms == 0:
        return unwrapped, diagnostics

    inv_cells = {}
    prev_raw_frac = None
    unwrapped_frac = None
    for f in range(n_frames):
        check_cancel(cancel_check)
        cell_key = int(idx_cell[f])
        cell = np.asarray(cell_data[cell_key], dtype=float)
        if cell_key not in inv_cells:
            inv_cells[cell_key] = np.linalg.inv(cell)
        inv_cell = inv_cells[cell_key]
        curr_frac = raw[f] @ inv_cell

        if f == 0:
            unwrapped_frac = curr_frac.copy()
            unwrapped[0] = raw[0].copy()
        else:
            delta_frac = minimum_image_fractional(curr_frac - prev_raw_frac, cell)
            unwrapped_frac = unwrapped_frac + delta_frac
            unwrapped[f] = unwrapped_frac @ cell

            if warn_fraction is not None:
                step_len = np.linalg.norm(delta_frac @ cell, axis=1)
                d_min = 1.0 / float(np.max(_reciprocal_column_norms(cell)))
                if d_min > 0:
                    fraction = float(np.max(step_len) / d_min) if step_len.size else 0.0
                    if fraction > diagnostics["max_step_fraction"]:
                        diagnostics["max_step_fraction"] = fraction
                    bad = np.where(step_len > warn_fraction * d_min)[0]
                    if bad.size:
                        diagnostics["n_ambiguous"] += int(bad.size)
                        if (f not in diagnostics["ambiguous_frames"]
                                and len(diagnostics["ambiguous_frames"]) < 10):
                            diagnostics["ambiguous_frames"].append(int(f))

        prev_raw_frac = curr_frac

    return unwrapped, diagnostics


def format_ambiguity_warning(diagnostics):
    """把 :func:`unwrap_trajectory` 的诊断转成提示文本；无异常时返回 ``None``。"""
    if not diagnostics or diagnostics.get("n_ambiguous", 0) <= 0:
        return None
    frames = diagnostics.get("ambiguous_frames") or []
    frame_text = ", ".join(str(f) for f in frames[:5])
    return (
        f"检测到 {diagnostics['n_ambiguous']} 个相邻帧位移接近半盒"
        f"（最大 {diagnostics['max_step_fraction']:.2f} × 最短晶面间距；"
        f"首见帧 {frame_text}）。请确认轨迹输出足够密集，否则跨胞次数无法可靠还原。"
    )


def remove_com_drift(coords, mode="None", *, framework_indices=None,
                     reference_frame=0):
    """Remove center-of-mass (COM) drift from an unwrapped trajectory.

    Parameters
    ----------
    coords : array_like, shape (n_frames, n_atoms, 3)
        Unwrapped Cartesian coordinates.
    mode : {"None", "Fix Framework Drift", "Fix All Atoms Drift"}
        ``"Fix Framework Drift"`` subtracts the COM motion of the atoms in
        ``framework_indices``; ``"Fix All Atoms Drift"`` subtracts the COM of
        all atoms.  The shift is referenced to ``reference_frame`` so that
        the COM position at that frame is kept fixed.
    framework_indices : sequence of int, optional
        Atom indices treated as the framework (required for Framework mode).
    reference_frame : int, default 0
        Frame whose COM is used as the zero reference.

    Returns
    -------
    ndarray, shape (n_frames, n_atoms, 3)
        A corrected copy; the input array is not modified.
    """
    arr = np.asarray(coords, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("coords must have shape (n_frames, n_atoms, 3)")
    mode = "None" if mode is None else str(mode)
    if mode not in COM_DRIFT_MODES:
        raise ValueError(
            f"Unknown COM drift mode {mode!r}; expected one of {COM_DRIFT_MODES}.")
    if mode == "None" or arr.size == 0:
        return arr.copy()
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return arr.copy()
    reference_frame = int(reference_frame)
    if not 0 <= reference_frame < arr.shape[0]:
        raise ValueError(
            f"reference_frame must be in [0, {arr.shape[0] - 1}], got {reference_frame}.")

    if mode == "Fix Framework Drift":
        if framework_indices is None:
            raise ValueError(
                "Fix Framework Drift requires framework_indices.")
        indices = np.asarray(list(framework_indices), dtype=int)
        if indices.size == 0:
            raise ValueError(
                "Fix Framework Drift requires at least one framework atom.")
        if np.any(indices < 0) or np.any(indices >= arr.shape[1]):
            raise ValueError("framework_indices contains out-of-range atom indices.")
        com = arr[:, indices, :].mean(axis=1, keepdims=True)
    else:
        com = arr.mean(axis=1, keepdims=True)

    shift = com - com[reference_frame:reference_frame + 1, :, :]
    return arr - shift
