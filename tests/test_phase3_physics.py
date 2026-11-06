"""Phase 3：AIMD 输运物理换算（Nernst–Einstein 电导率、迁移能垒）。"""
import numpy as np
import pytest

from AIMDtools.physics import (
    BOLTZMANN,
    ELEMENTARY_CHARGE,
    migration_barrier_1d,
    nernst_einstein_sigma,
    number_density,
    PER_FRAME_FULL_KEYS,
    relative_displacement,
    resolve_origin_index,
    sigma_isotropic,
    sigma_tensor,
    trim_full_series,
)


def test_number_density_unit_conversion():
    # 1 个离子占据 100 Å³ -> 1 / (100e-30) = 1e28 m^-3
    assert np.isclose(number_density(1, 100.0), 1e28)
    # 4 个离子占据 200 Å³ -> 2e28 m^-3
    assert np.isclose(number_density(4, 200.0), 2e28)


def test_number_density_rejects_zero_volume():
    with pytest.raises(ValueError):
        number_density(1, 0.0)


def test_nernst_einstein_reference_value():
    """独立手算参考值：n=1e27 m^-3, D=1e-6 cm²/s, z=1, T=300 K。"""
    # σ_SI = n e² D_SI / (k_B T) = 1e27 * (1.602176634e-19)² * 1e-10 / (1.380649e-23*300)
    expected_s_per_m = 1e27 * ELEMENTARY_CHARGE ** 2 * 1e-10 / (BOLTZMANN * 300.0)
    expected = expected_s_per_m * 1e-2          # S/m -> S/cm
    # 常量锁定：若把 e 写成 1.6e-19 会偏移约 0.27%，超出这里的容差
    assert np.isclose(expected, 6.197496e-3, rtol=1e-5)

    sigma = nernst_einstein_sigma(1e-6, 1e27, z=1, T=300.0)
    assert np.isclose(sigma, expected, rtol=1e-9)


def test_sigma_scaling_laws():
    """σ ∝ D、σ ∝ n、σ ∝ 1/T、σ ∝ z²。"""
    base = nernst_einstein_sigma(1e-6, 1e27, z=1, T=300.0)

    assert np.isclose(nernst_einstein_sigma(2e-6, 1e27, z=1, T=300.0), 2 * base)
    assert np.isclose(nernst_einstein_sigma(1e-6, 2e27, z=1, T=300.0), 2 * base)
    assert np.isclose(nernst_einstein_sigma(1e-6, 1e27, z=1, T=150.0), 2 * base)
    assert np.isclose(nernst_einstein_sigma(1e-6, 1e27, z=2, T=300.0), 4 * base)


def test_sigma_rejects_nonpositive_temperature():
    with pytest.raises(ValueError):
        nernst_einstein_sigma(1e-6, 1e27, z=1, T=0.0)


def test_sigma_tensor_is_componentwise():
    D = np.diag([1e-7, 2e-7, 3e-7])
    tensor = sigma_tensor(D, 1e27, z=1, T=300.0)
    assert tensor.shape == (3, 3)
    assert np.isclose(tensor[0, 0], nernst_einstein_sigma(1e-7, 1e27, 1, 300.0))
    assert np.isclose(tensor[2, 2], nernst_einstein_sigma(3e-7, 1e27, 1, 300.0))
    assert np.isclose(tensor[1, 0], 0.0)


def test_sigma_isotropic_matches_scalar_for_isotropic_tensor():
    D = np.eye(3) * 1e-6
    iso = sigma_isotropic(D, 1e27, z=1, T=300.0)
    scalar = nernst_einstein_sigma(1e-6, 1e27, z=1, T=300.0)
    assert np.isclose(iso, scalar)


def test_migration_barrier_from_profile():
    F = np.array([0.0, 0.1, 0.4, 0.2, -0.1])
    dG, saddle = migration_barrier_1d(F)
    assert np.isclose(dG, 0.5)      # max 0.4 - min (-0.1)
    assert saddle == 2


def test_migration_barrier_empty_profile():
    dG, saddle = migration_barrier_1d([])
    assert dG == 0.0 and saddle == -1


# ---------------------------------------------------------------------------
# 位移参考原点："以 Start Frame 为起点" 选项
# ---------------------------------------------------------------------------
def test_resolve_origin_index_disabled_keeps_frame_zero():
    assert resolve_origin_index(400, 1000, False) == 0


def test_resolve_origin_index_uses_start_frame():
    # 界面上 Start Frame 是 1-based -> 内部下标 400-1
    assert resolve_origin_index(400, 1000, True) == 399
    assert resolve_origin_index(1, 1000, True) == 0


def test_resolve_origin_index_is_clamped():
    assert resolve_origin_index(0, 1000, True) == 0
    assert resolve_origin_index(99999, 1000, True) == 999


def test_resolve_origin_index_rejects_empty_trajectory():
    with pytest.raises(ValueError):
        resolve_origin_index(10, 0, True)


def test_relative_displacement_is_zero_at_origin():
    rng = np.random.default_rng(0)
    coords = np.cumsum(rng.normal(0, 0.1, size=(50, 3, 3)), axis=0)

    disp = relative_displacement(coords, 7)
    assert np.allclose(disp[7], 0.0)
    assert np.allclose(disp[20], coords[20] - coords[7])


def test_relative_displacement_default_origin_is_first_frame():
    rng = np.random.default_rng(1)
    coords = np.cumsum(rng.normal(0, 0.1, size=(20, 2, 3)), axis=0)
    assert np.allclose(relative_displacement(coords), coords - coords[0:1])


def test_relative_displacement_validates_input():
    with pytest.raises(ValueError):
        relative_displacement(np.zeros((5, 3)), 0)          # 维度不对
    with pytest.raises(ValueError):
        relative_displacement(np.zeros((5, 2, 3)), 5)       # 越界


def test_msd_and_rmsd_vanish_at_selected_start_frame():
    """勾选起点后，截取窗口的第一个点必须是 MSD=0 / RMSD=0。"""
    rng = np.random.default_rng(2)
    coords = np.cumsum(rng.normal(0, 0.05, size=(600, 4, 3)), axis=0)
    start_frame = 400

    origin = resolve_origin_index(start_frame, len(coords), True)
    disp = relative_displacement(coords, origin)
    msd = np.mean(np.sum(disp ** 2, axis=2), axis=1)
    rmsd = np.sqrt(np.maximum(0.0, msd))

    assert origin == 399
    assert msd[origin] == 0.0
    assert rmsd[origin] == 0.0

    # 与 worker 的 idx_range 一致：截取窗口首点同样为 0
    idx_range = slice(max(0, start_frame - 1), len(coords))
    assert msd[idx_range][0] == 0.0
    assert rmsd[idx_range][0] == 0.0

    # 窗口内确有增长（不是整条为 0）
    assert msd[idx_range][-1] > 0.0


def test_msd_origin_zero_preserves_legacy_behaviour():
    rng = np.random.default_rng(3)
    coords = np.cumsum(rng.normal(0, 0.05, size=(100, 3, 3)), axis=0)

    origin = resolve_origin_index(400, len(coords), False)
    disp = relative_displacement(coords, origin)
    msd = np.mean(np.sum(disp ** 2, axis=2), axis=1)

    assert origin == 0
    assert msd[0] == 0.0
    legacy = np.mean(np.sum((coords - coords[0:1]) ** 2, axis=2), axis=1)
    assert np.allclose(msd, legacy)


# ---------------------------------------------------------------------------
# 勾选起点后，起点之前的区间不再绘制
# ---------------------------------------------------------------------------
def test_trim_full_series_cuts_every_per_frame_array():
    n = 10
    payload = {key: np.arange(n, dtype=float) for key in PER_FRAME_FULL_KEYS}
    payload["rmsf_full"] = np.arange(3, dtype=float)   # 每原子量，不应被裁

    out = trim_full_series(payload, 4)

    for key in PER_FRAME_FULL_KEYS:
        assert len(out[key]) == n - 4, key
        assert out[key][0] == 4, key
    assert len(out["rmsf_full"]) == 3


def test_trim_full_series_is_noop_at_origin_zero():
    payload = {key: np.arange(5, dtype=float) for key in PER_FRAME_FULL_KEYS}
    out = trim_full_series(payload, 0)
    for key in PER_FRAME_FULL_KEYS:
        assert len(out[key]) == 5, key


def test_trim_full_series_keeps_time_axis_aligned():
    n = 8
    payload = {
        "time_ps_full": np.arange(n, dtype=float),
        "msd_full": np.arange(n, dtype=float) ** 2,
        "rmsd_full": np.sqrt(np.arange(n, dtype=float)),
    }
    out = trim_full_series(payload, 3)

    assert out["time_ps_full"][0] == 3.0
    assert out["msd_full"][0] == 9.0
    assert len(out["time_ps_full"]) == len(out["msd_full"]) == len(out["rmsd_full"]) == n - 3


def test_trim_full_series_ignores_missing_keys():
    payload = {"time_ps_full": np.arange(6, dtype=float)}
    out = trim_full_series(payload, 2)
    assert len(out["time_ps_full"]) == 4
