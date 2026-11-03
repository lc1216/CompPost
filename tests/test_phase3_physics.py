"""Phase 3：AIMD 输运物理换算（Nernst–Einstein 电导率、迁移能垒）。"""
import numpy as np
import pytest

from AIMDtools.physics import (
    BOLTZMANN,
    ELEMENTARY_CHARGE,
    migration_barrier_1d,
    nernst_einstein_sigma,
    number_density,
    sigma_isotropic,
    sigma_tensor,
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
