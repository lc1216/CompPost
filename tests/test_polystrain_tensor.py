"""PolyStrain true deformation-gradient strain tensor and rotation tests."""
import numpy as np

from comppost_core.io import parse_xyz_steps


def _make_octahedron_params(scale=1.0, angle_deg=0.0, n_frames=6):
    angles = np.radians(angle_deg * np.arange(n_frames)) if angle_deg else None
    lines = []
    offsets = np.array([
        [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0], [0.0, -2.0, 0.0],
        [0.0, 0.0, 2.0], [0.0, 0.0, -2.0],
    ])
    for f in range(n_frames):
        lines.append("7")
        lines.append(f"i = {f}")
        lines.append("Ti 10.0 10.0 10.0")
        if angles is None:
            vecs = offsets * (1.0 + (scale - 1.0) * f)
        else:
            th = angles[f]
            rz = np.array([[np.cos(th), -np.sin(th), 0.0],
                           [np.sin(th), np.cos(th), 0.0],
                           [0.0, 0.0, 1.0]])
            vecs = (offsets @ rz.T) * scale
        for vec in vecs:
            lines.append("O {:.6f} {:.6f} {:.6f}".format(
                10.0 + vec[0], 10.0 + vec[1], 10.0 + vec[2]))
    headers, _ = parse_xyz_steps(lines)
    return dict(
        raw_xyz=lines, xyz_headers=headers, idxXYZ=np.arange(n_frames),
        cell_data=[np.eye(3) * 20.0 for _ in range(n_frames)],
        idxCELL=np.arange(n_frames), targetElem="Ti", ligandElem="O",
        polyCutoff=3.0, dt_fs=10.0, startFrame=1, endFrame=n_frames,
        comMode="None",
    )


def _run(params):
    from PolyStraintools.worker import HAS_HULL, PolyStrainWorker
    if not HAS_HULL:
        raise RuntimeError("SciPy ConvexHull is required")
    w = PolyStrainWorker(params)
    result, errors = {}, []
    w.result.connect(lambda payload: result.update(payload))
    w.error.connect(errors.append)
    w.run()
    return result, errors


def test_deformation_gradient_detects_isotropic_expansion(qapp):
    # Each frame stretches every ligand vector by 2%: frame 5 is 1.10 * I.
    result, errors = _run(_make_octahedron_params(scale=1.02))
    assert not errors, errors
    assert np.isclose(result["tensor_J_all"][-1, 0], 1.10 ** 3, atol=1e-6)
    assert np.isclose(result["mean_tensor_vol_strain_t"][-1], 1.10 ** 3 - 1.0, atol=1e-6)
    assert np.allclose(result["tensor_principal_strain_all"][-1, 0], 0.10, atol=1e-6)
    assert np.isclose(result["mean_tensor_shear_t"][-1], 0.0, atol=1e-6)
    assert np.isclose(result["mean_rotation_angle_t"][-1], 0.0, atol=1e-6)
    assert np.isclose(result["mean_non_affine_t"][-1], 0.0, atol=1e-6)
    assert np.isfinite(result["mean_bond_angle_std_t"][-1])
    assert np.isclose(result["mean_bond_length_t"][-1], 2.2, atol=1e-6)


def test_deformation_gradient_removes_rigid_rotation(qapp):
    # Rotate the octahedron by 10 degrees per frame around z.
    result, errors = _run(_make_octahedron_params(scale=1.0, angle_deg=10.0))
    assert not errors, errors
    assert np.isclose(result["tensor_J_all"][-1, 0], 1.0, atol=1e-6)
    assert np.isclose(result["mean_tensor_vol_strain_t"][-1], 0.0, atol=1e-6)
    assert np.isclose(result["mean_tensor_shear_t"][-1], 0.0, atol=1e-6)
    assert np.isclose(result["mean_rotation_angle_t"][-1], 50.0, atol=1e-5)
    assert np.isclose(result["mean_non_affine_t"][-1], 0.0, atol=1e-6)
    assert result["site_volume_corr"].shape == (1, 1)
    assert result["metadata"]["strain_reference_frame"] == 0


def test_strain_tensor_plot_draws_strain_and_rotation():
    from matplotlib.figure import Figure
    from PolyStraintools.plots import PolyStrainPlotter

    res = {
        "time_ps": np.linspace(0.0, 1.0, 6),
        "mean_tensor_vol_strain_t": np.linspace(0.0, 0.1, 6),
        "mean_tensor_shear_t": np.linspace(0.0, 0.02, 6),
        "mean_rotation_angle_t": np.linspace(0.0, 5.0, 6),
    }
    fig = Figure()
    ax_top = fig.add_subplot(211)
    ax_bot = fig.add_subplot(212)
    PolyStrainPlotter.plot_strain_tensor_and_rotation(fig, ax_top, ax_bot, res)
    assert len(ax_top.lines) >= 2
    assert len(ax_bot.lines) >= 1


def test_site_correlation_heatmap_graceful_for_single_site():
    from matplotlib.figure import Figure
    from PolyStraintools.plots import PolyStrainPlotter

    fig = Figure()
    ax = fig.add_subplot(111)
    PolyStrainPlotter.plot_site_correlation_heatmap(fig, ax, {"site_volume_corr": np.eye(1)})
    assert ax.images, "expected one heatmap image"
