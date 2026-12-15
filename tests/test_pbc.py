"""PBC helpers: triclinic-safe nearest image, trajectory unwrap, ambiguity diagnostics."""
import numpy as np

from comppost_core.pbc import (
    format_ambiguity_warning,
    minimum_image_fractional,
    unwrap_trajectory,
)

HEX_CELL = np.array([
    [4.0, 0.0, 0.0],
    [2.0, 2.0 * np.sqrt(3.0), 0.0],
    [0.0, 0.0, 6.0],
])


def test_orthogonal_lattice_uses_componentwise_rounding():
    cell = np.eye(3) * 10.0
    got = minimum_image_fractional([0.45, -0.49, 0.51], cell)
    assert np.allclose(got, [0.45, -0.49, -0.49])


def test_hexagonal_lattice_picks_shortest_cartesian_image():
    # a1 与 a2 夹角 60°：逐分量取整给出的 (0.4, 0.4) 不是最短像，
    # 更短的像是 (0.4, -0.6)。
    d = np.array([0.4, 0.4, 0.0])
    got = minimum_image_fractional(d, HEX_CELL)

    componentwise_len = np.linalg.norm((d - np.round(d)) @ HEX_CELL)
    shortest = np.array([0.4, -0.6, 0.0])
    assert np.linalg.norm(shortest @ HEX_CELL) < componentwise_len
    assert np.allclose(got, shortest)


def test_unwrap_triclinic_trajectory_accumulates_across_boundaries():
    ds = np.array([0.15, 0.15, 0.0])
    frac = np.array([0.9, 0.9, 0.1]) + np.outer(np.arange(5), ds)
    raw = ((frac % 1.0) @ HEX_CELL)[:, None, :]

    unwrapped, diag = unwrap_trajectory(raw, [HEX_CELL], [0] * 5)

    step_cart = ds @ HEX_CELL
    assert np.allclose(np.diff(unwrapped[:, 0, :], axis=0), step_cart, atol=1e-9)
    assert np.allclose(unwrapped[-1, 0] - unwrapped[0, 0], 4 * step_cart, atol=1e-9)
    assert diag["n_ambiguous"] == 0


def test_unwrap_flags_steps_near_half_box():
    cell = np.eye(3) * 10.0
    raw = np.array([[[0.0, 0.0, 0.0]], [[4.8, 0.0, 0.0]]])

    unwrapped, diag = unwrap_trajectory(raw, [cell], [0, 0])

    assert np.allclose(unwrapped[:, 0, 0], [0.0, 4.8])
    assert diag["n_ambiguous"] == 1
    assert np.isclose(diag["max_step_fraction"], 0.48)
    assert diag["ambiguous_frames"] == [1]
    assert "半盒" in format_ambiguity_warning(diag)


def test_unwrap_small_steps_do_not_warn():
    cell = np.eye(3) * 10.0
    raw = np.array([[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]])

    _, diag = unwrap_trajectory(raw, [cell], [0, 0, 0])

    assert diag["n_ambiguous"] == 0
    assert format_ambiguity_warning(diag) is None


def test_unwrap_empty_input():
    unwrapped, diag = unwrap_trajectory(np.zeros((0, 2, 3)), [np.eye(3)], [])
    assert unwrapped.shape == (0, 2, 3)
    assert diag["n_ambiguous"] == 0


def test_trajtools_coordination_uses_triclinic_shortest_image():
    """Trajtools 的近邻搜索也应使用三斜晶胞最短像，而不是逐分量取整。"""
    from Trajtools.analysis import compute_coordination

    frac = np.array([0.4, 0.4, 0.0])
    coords = np.array([[0.0, 0.0, 0.0], frac @ HEX_CELL])
    payload = compute_coordination(
        coords, np.array(["Ti", "O"]), HEX_CELL, ["Ti1", "O1"],
        [0], "O", 0.1, 2.5, 90.0)
    bonds = payload["bond_lengths_data"]
    assert len(bonds) == 1
    expected = np.linalg.norm(np.array([0.4, -0.6, 0.0]) @ HEX_CELL)
    assert np.isclose(bonds[0][2], expected, atol=1e-9)
