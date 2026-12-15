"""AIMD fit diagnostics: fit window, derivative, R² scan, dimension choice, block errors."""
import numpy as np
import pytest

from AIMDtools.physics import (
    DIFFUSION_SPACES,
    fit_window_indices,
    linear_fit_r2_scan,
    linear_fit_with_r2,
    split_blocks,
)
from comppost_core.io import parse_xyz_steps


# ---------------------------------------------------------------------------
# 纯函数
# ---------------------------------------------------------------------------
def test_diffusion_space_table():
    assert DIFFUSION_SPACES["3D (xyz)"] == (3, (0, 1, 2))
    assert DIFFUSION_SPACES["2D (xy)"] == (2, (0, 1))
    assert DIFFUSION_SPACES["2D (xz)"] == (2, (0, 2))
    assert DIFFUSION_SPACES["2D (yz)"] == (2, (1, 2))
    assert DIFFUSION_SPACES["1D (x)"] == (1, (0,))
    assert DIFFUSION_SPACES["1D (y)"] == (1, (1,))
    assert DIFFUSION_SPACES["1D (z)"] == (1, (2,))
    # 定义：D = slope / (2d)
    assert 2 * DIFFUSION_SPACES["3D (xyz)"][0] == 6
    assert 2 * DIFFUSION_SPACES["2D (xy)"][0] == 4
    assert 2 * DIFFUSION_SPACES["1D (x)"][0] == 2


def test_fit_window_indices():
    assert fit_window_indices(101, 0, 100) == (0, 100)
    assert fit_window_indices(101, 20, 60) == (20, 60)
    # 顺序填反 / 越界会被规范化
    assert fit_window_indices(101, 100, 0) == (0, 100)
    assert fit_window_indices(101, -10, 150) == (0, 100)
    # 退化窗口至少保留 3 个点以支持线性拟合
    lo, hi = fit_window_indices(10, 50, 50)
    assert hi - lo >= 2
    # 点数不足
    assert fit_window_indices(1, 0, 100) == (0, 0)


def test_linear_fit_with_r2():
    x = np.arange(10, dtype=float)
    slope, intercept, r2 = linear_fit_with_r2(x, 2 * x + 3)
    assert slope == pytest.approx(2.0)
    assert intercept == pytest.approx(3.0)
    assert r2 == pytest.approx(1.0)
    # 常数序列：R² 退化为 0，不应崩溃
    _, _, r2_const = linear_fit_with_r2(x, np.ones_like(x))
    assert r2_const == 0.0


def test_linear_fit_r2_scan():
    x = np.linspace(0, 1, 50)
    pcts, r2 = linear_fit_r2_scan(x, 2 * x + 1, upper_pcts=[20, 60, 100])
    assert np.allclose(pcts, [20, 60, 100])
    assert np.allclose(r2, 1.0)

    # 先线性后平台：上限越大，线性 R² 越低
    y_plateau = np.minimum(x, 0.3)
    _, r2_curved = linear_fit_r2_scan(x, y_plateau, upper_pcts=[20, 60, 100])
    assert r2_curved[0] > r2_curved[-1]

    # 上界过小无法形成 >=3 点窗口时返回 NaN
    _, r2_short = linear_fit_r2_scan(
        np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 4.0]),
        lo_index=0, upper_pcts=[20])
    assert np.isnan(r2_short[0])


def test_split_blocks():
    assert split_blocks(10, 3) == [(0, 3), (3, 6), (6, 9)]  # 尾部丢弃
    assert split_blocks(2, 4) == []
    assert split_blocks(10, 0) == []


# ---------------------------------------------------------------------------
# worker 集成
# ---------------------------------------------------------------------------
def _params(n_frames=80, seed=1, **kw):
    rng = np.random.default_rng(seed)
    lines = []
    for f in range(n_frames):
        lines.append("2")
        lines.append(f"i = {f}")
        x, y, z = rng.normal(scale=0.25, size=3)
        lines.append(f"Ti {x:.6f} {y:.6f} {z:.6f}")
        lines.append("O 0.0 5.0 5.0")
    headers, _ = parse_xyz_steps(lines)
    params = dict(
        raw_xyz=lines, xyz_headers=headers, idxXYZ=np.arange(n_frames),
        cell_data=[np.eye(3) * 10.0 for _ in range(n_frames)],
        idxCELL=np.arange(n_frames), hasOut=False, alignedEnergies=[],
        targetElem="Ti", anionChoice="O", r_cut=3.0, dt_fs=10.0, Temp_K=600.0,
        startFrame=1, endFrame=n_frames, comMode="None", originAtStart=False,
        msdMode="single",
    )
    params.update(kw)
    return params


def _run(params):
    from AIMDtools.worker import AIMDCalcWorker

    w = AIMDCalcWorker(params)
    out, errors = {}, []
    w.result.connect(lambda payload: out.update(payload))
    w.error.connect(errors.append)
    w.run()
    assert not errors, errors
    return out


def test_fit_diagnostics_present(qapp):
    out = _run(_params(fitLoPct=10, fitHiPct=50))
    d = out["fit_diagnostics"]

    n = len(out["time_ps_trunc"])
    lo, hi = fit_window_indices(n, 10, 50)
    assert d["fit_lo_index"] == lo
    assert d["fit_hi_index"] == hi
    assert np.allclose(d["analysis_time_ps"], out["time_ps_trunc"])
    assert len(d["analysis_msd"]) == n
    assert len(d["derivative"]) == n
    assert d["fit_upper_pct"][0] == 10.0
    assert d["fit_upper_pct"][-1] == 100.0
    assert d["fit_upper_r2"].shape == d["fit_upper_pct"].shape

    slope = np.polyfit(d["analysis_time_ps"][lo:hi + 1],
                       d["analysis_msd"][lo:hi + 1], 1)[0]
    assert np.isclose(out["D_tot"], max(0.0, slope / 6.0) * 1e-4)


def test_diffusion_space_selects_cartesian_components(qapp):
    out3 = _run(_params(fitLoPct=0, fitHiPct=100))
    out2 = _run(_params(fitLoPct=0, fitHiPct=100, diffusionSpace="2D (xy)"))
    out1 = _run(_params(fitLoPct=0, fitHiPct=100, diffusionSpace="1D (x)"))

    # 立方晶胞中 a/b/c 轴即 x/y/z；2D (xy) 应等于 x+y 分量之和
    assert np.allclose(
        out2["fit_diagnostics"]["analysis_msd"],
        out3["msd_a_trunc"] + out3["msd_b_trunc"])
    assert np.allclose(
        out1["fit_diagnostics"]["analysis_msd"], out3["msd_a_trunc"])
    assert out2["fit_diagnostics"]["diffusion_dims"] == 2
    assert out1["fit_diagnostics"]["diffusion_dims"] == 1

    t = out2["time_ps_trunc"]
    slope = np.polyfit(t, out2["fit_diagnostics"]["analysis_msd"], 1)[0]
    assert np.isclose(out2["D_tot"], max(0.0, slope / 4.0) * 1e-4)

    t1 = out1["time_ps_trunc"]
    slope1 = np.polyfit(t1, out1["fit_diagnostics"]["analysis_msd"], 1)[0]
    assert np.isclose(out1["D_tot"], max(0.0, slope1 / 2.0) * 1e-4)


def test_block_analysis_fits_same_window_in_each_block(qapp):
    out = _run(_params(fitLoPct=5, fitHiPct=20, blockCount=4))
    d = out["fit_diagnostics"]

    assert d["block_count_requested"] == 4
    assert d["block_count_used"] == 4
    assert d["block_length_frames"] == 20
    assert d["block_msd_curves"].shape == (4, 20)
    assert d["block_D_cm2_s"].shape == (4,)
    assert d["block_D_rsd"] is not None

    t = d["block_time_ps"]
    lo, hi = d["fit_lo_index"], d["fit_hi_index"]
    for curve, value in zip(d["block_msd_curves"], d["block_D_cm2_s"]):
        slope = np.polyfit(t[lo:hi + 1], curve[lo:hi + 1], 1)[0]
        assert np.isclose(value, max(0.0, slope / 6.0) * 1e-4)


def test_block_count_auto_reduces_or_is_unavailable(qapp):
    # 拟合上限 100%：整个窗口只能容纳 1 个区块 -> 不估计分块误差
    out = _run(_params(fitLoPct=0, fitHiPct=100, blockCount=4))
    d = out["fit_diagnostics"]
    assert d["block_count_used"] == 0
    assert d["block_msd_curves"] is None
    assert d["block_note"]

    # 拟合上限 30%：每块至少 25 帧 -> 最多 3 块，自动由 4 减为 3
    out2 = _run(_params(fitLoPct=0, fitHiPct=30, blockCount=4))
    d2 = out2["fit_diagnostics"]
    assert d2["block_count_requested"] == 4
    assert d2["block_count_used"] == 3
    assert d2["block_note"]


def test_block_note_is_ascii_for_matplotlib(qapp):
    """block_note 会画在 Matplotlib 图上，必须是 ASCII，避免字体缺字形显示方框。"""
    out = _run(_params(fitLoPct=0, fitHiPct=100, blockCount=4))
    note = out["fit_diagnostics"]["block_note"]
    assert note and note.isascii()


def test_tamsd_block_analysis(qapp):
    out = _run(_params(msdMode="tamsd", fitLoPct=5, fitHiPct=20, blockCount=4))
    d = out["fit_diagnostics"]
    assert d["msd_mode"] == "tamsd"
    assert np.allclose(d["analysis_msd"], out["tamsd_total"])
    assert d["block_count_used"] == 4
    assert d["block_msd_curves"].shape == (4, 20)
    assert d["block_D_cm2_s"].shape == (4,)
