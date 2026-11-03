"""Phase 3：Trajtools 轨迹数据通道 + 逐帧 q4/q6 演化。"""
import numpy as np
import pytest

from Trajtools.tab_order_evolution import Tab_OrderEvolution
from Trajtools.trajectory import build_trajectory
from Trajtools.utils import TrajParser

OCTAHEDRON = np.array([
    [0.0, 0.0, 0.0],
    [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0],
    [0.0, 2.0, 0.0], [0.0, -2.0, 0.0],
    [0.0, 0.0, 2.0], [0.0, 0.0, -2.0],
])
SYMBOLS = ["Ti"] + ["O"] * 6


def _rot_z(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t), 0.0],
                     [np.sin(t), np.cos(t), 0.0],
                     [0.0, 0.0, 1.0]])


def _make_trajectory(angles):
    """构造一个刚性旋转的八面体轨迹（物理上 q4/q6 必须不变）。"""
    lines, steps = [], []
    for i, ang in enumerate(angles):
        coords = OCTAHEDRON @ _rot_z(ang).T
        lines.append(str(len(coords)))
        lines.append(f"i = {i}")
        for sym, c in zip(SYMBOLS, coords):
            lines.append(f"{sym} {c[0]:.10f} {c[1]:.10f} {c[2]:.10f}")
        steps.append(i)

    headers, parsed_steps = TrajParser.parseXYZSteps(lines)
    cell = np.eye(3) * 20.0
    cell_steps = list(range(len(angles)))
    cell_data = [cell for _ in angles]
    return build_trajectory(lines, headers, parsed_steps, cell_steps, cell_data)


# ---------------------------------------------------------------------------
# 通道本身
# ---------------------------------------------------------------------------
def test_trajectory_frames_access():
    traj = _make_trajectory([0.0, 30.0, 60.0])

    assert traj is not None
    assert traj.n_frames == 3
    assert len(traj) == 3
    assert traj.steps == [0, 1, 2]

    elements, labels = traj.symbols_and_labels()
    assert list(elements) == SYMBOLS
    assert labels[0] == "Ti1" and labels[1] == "O1"

    cell, els, coords = traj.frame(0)
    assert np.allclose(cell, np.eye(3) * 20.0)
    assert coords.shape == (7, 3)
    assert np.allclose(coords[1], [2.0, 0.0, 0.0])


def test_trajectory_frame_reflects_rotation():
    traj = _make_trajectory([0.0, 90.0])
    _c, _e, coords0 = traj.frame(0)
    _c, _e, coords90 = traj.frame(1)
    # 绕 z 轴转 90°：(2,0,0) -> (0,2,0)
    assert np.allclose(coords90[1], [0.0, 2.0, 0.0], atol=1e-6)
    assert not np.allclose(coords0[1], coords90[1])


def test_build_trajectory_returns_none_without_inputs():
    assert build_trajectory([], [], [], [], []) is None


def test_build_trajectory_returns_none_without_common_steps():
    lines = ["7", "i = 0"] + [f"{s} 0 0 0" for s in SYMBOLS]
    headers, steps = TrajParser.parseXYZSteps(lines)
    cell = np.eye(3) * 20.0
    # XYZ 步数为 [0]，晶格步数为 [99] -> 无交集
    assert build_trajectory(lines, headers, steps, [99], [cell]) is None


# ---------------------------------------------------------------------------
# 逐帧演化：刚性旋转下单帧 q4/q6 必须完全一致
# ---------------------------------------------------------------------------
def test_evolution_q4_q6_invariant_across_frames():
    traj = _make_trajectory([0.0, 25.0, 55.0, 80.0])

    payload = Tab_OrderEvolution._compute_evolution(traj, "Ti", "O", 2.5)

    assert len(payload["q4_mean"]) == 4
    assert payload["n_sites"] == 1
    assert np.allclose(payload["q4_mean"], np.sqrt(7.0 / 12.0), atol=1e-6), payload["q4_mean"]
    assert np.allclose(payload["q6_mean"], np.sqrt(1.0 / 8.0), atol=1e-6), payload["q6_mean"]
    # 单中心原子 -> 帧内标准差为 0，帧间也应几乎恒定
    assert np.allclose(payload["q4_std"], 0.0, atol=1e-12)
    assert np.allclose(payload["cn_mean"], 6.0)


def test_evolution_rejects_unknown_species():
    traj = _make_trajectory([0.0])
    with pytest.raises(ValueError):
        Tab_OrderEvolution._compute_evolution(traj, "Na", "O", 2.5)


# ---------------------------------------------------------------------------
# 逐帧 RDF / Voronoi 演化
# ---------------------------------------------------------------------------
def test_frame_evolution_rdf_coordination_is_constant():
    """刚性旋转不改变配位数：每帧都应为 6（八面体 6 个 O 在 2.0 Å）。"""
    from Trajtools.tab_frame_evolution import RDF_METRIC, Tab_FrameEvolution

    traj = _make_trajectory([0.0, 30.0, 75.0])
    payload = Tab_FrameEvolution._compute_series(traj, RDF_METRIC, "Ti", "O", 2.5)

    y = payload["y"]
    assert len(y) == 3
    assert np.allclose(y, 6.0, atol=1e-6), y


def test_frame_evolution_voronoi_fraction_and_volume():
    from Trajtools.tab_frame_evolution import (
        VOR_FRAC_METRIC,
        VOR_VOL_METRIC,
        Tab_FrameEvolution,
    )

    traj = _make_trajectory([0.0, 40.0])

    frac = Tab_FrameEvolution._compute_series(traj, VOR_FRAC_METRIC, "Ti", "O", 3.0)["y"]
    # 只有一个中心胞 -> 该帧内所有胞共用一个拓扑指数 -> 占比恒为 1
    assert np.allclose(frac, 1.0), frac

    vol = Tab_FrameEvolution._compute_series(traj, VOR_VOL_METRIC, "Ti", "O", 3.0)["y"]
    assert np.all(vol > 0)
    # 刚性旋转不改变 Voronoi 胞体积
    assert np.allclose(vol, vol[0], rtol=1e-6), vol


def test_frame_evolution_rejects_unknown_metric():
    from Trajtools.tab_frame_evolution import Tab_FrameEvolution

    traj = _make_trajectory([0.0])
    with pytest.raises(ValueError):
        Tab_FrameEvolution._compute_series(traj, "nonsense", "Ti", "O", 3.0)
