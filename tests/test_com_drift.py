"""COM drift removal helper and module integration tests."""
import numpy as np
import pytest

from comppost_core.io import parse_xyz_steps
from comppost_core.pbc import COM_DRIFT_MODES, remove_com_drift


def test_remove_com_drift_all_atoms():
    base = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]])
    drift = np.array([0.2, -0.1, 0.3])
    coords = np.array([base + drift * f for f in range(6)])
    original = coords.copy()

    out = remove_com_drift(coords, "Fix All Atoms Drift")

    assert np.allclose(out, base)
    assert np.allclose(coords, original)  # 输入数组不被修改


def test_remove_com_drift_framework_and_reference_frame():
    n_frames = 5
    drift = np.array([0.1, -0.2, 0.0])
    extra = np.array([0.05, 0.0, 0.02])
    coords = np.zeros((n_frames, 3, 3))
    for f in range(n_frames):
        coords[f, 1] = drift * f
        coords[f, 2] = drift * f
        coords[f, 0] = drift * f + extra * f

    out = remove_com_drift(coords, "Fix Framework Drift", framework_indices=[1, 2])

    assert np.allclose(out[:, 1], 0.0)
    assert np.allclose(out[:, 2], 0.0)
    assert np.allclose(out[:, 0], np.outer(np.arange(n_frames), extra))

    out2 = remove_com_drift(coords, "Fix All Atoms Drift", reference_frame=2)
    assert np.allclose(out2[2], coords[2])

    out_none = remove_com_drift(coords, "None")
    assert np.allclose(out_none, coords)
    assert out_none is not coords


def test_remove_com_drift_validation():
    coords = np.zeros((3, 2, 3))
    with pytest.raises(ValueError, match="Unknown COM drift mode"):
        remove_com_drift(coords, "Bad Mode")
    with pytest.raises(ValueError, match="framework_indices"):
        remove_com_drift(coords, "Fix Framework Drift")
    with pytest.raises(ValueError, match="at least one framework"):
        remove_com_drift(coords, "Fix Framework Drift", framework_indices=[])
    with pytest.raises(ValueError, match="out-of-range"):
        remove_com_drift(coords, "Fix Framework Drift", framework_indices=[5])
    with pytest.raises(ValueError, match="reference_frame"):
        remove_com_drift(coords, "Fix All Atoms Drift", reference_frame=9)
    with pytest.raises(ValueError, match="shape"):
        remove_com_drift(np.zeros((2, 3)), "None")


def test_views_expose_com_drift_controls(qapp):
    from HopTracktools.view import HopTrackMainWidget
    from PolyStraintools.view import PolyStrainMainWidget

    for cls in (HopTrackMainWidget, PolyStrainMainWidget):
        w = cls()
        try:
            assert w.cb_com.count() == len(COM_DRIFT_MODES)
            assert w.cb_com.currentText() == "None"
            assert [w.cb_com.itemText(i) for i in range(w.cb_com.count())] == list(COM_DRIFT_MODES)
        finally:
            w.deleteLater()


def _make_polystrain_params(com_mode="None", n_frames=6, drift=0.4):
    cell = np.eye(3) * 20.0
    base = [
        ("Ti", (10.0, 10.0, 10.0)),
        ("O", (12.0, 10.0, 10.0)),
        ("O", (8.0, 10.0, 10.0)),
        ("O", (10.0, 12.0, 10.0)),
        ("O", (10.0, 8.0, 10.0)),
        ("O", (10.0, 10.0, 12.0)),
        ("O", (10.0, 10.0, 8.0)),
    ]
    lines = []
    for f in range(n_frames):
        lines.append(str(len(base)))
        lines.append(f"i = {f}")
        shift = drift * f
        for elem, (x, y, z) in base:
            lines.append(f"{elem} {(x + shift) % 20.0:.6f} {y:.6f} {z:.6f}")
    headers, _ = parse_xyz_steps(lines)
    return dict(
        raw_xyz=lines, xyz_headers=headers, idxXYZ=np.arange(n_frames),
        cell_data=[cell.copy() for _ in range(n_frames)], idxCELL=np.arange(n_frames),
        targetElem="Ti", ligandElem="O", polyCutoff=2.5, dt_fs=10.0,
        startFrame=1, endFrame=n_frames, comMode=com_mode,
    )


def _run_polystrain(params):
    from PolyStraintools.worker import HAS_HULL, PolyStrainWorker

    if not HAS_HULL:
        pytest.skip("SciPy ConvexHull is required")
    w = PolyStrainWorker(params)
    result, errors = {}, []
    w.result.connect(lambda payload: result.update(payload))
    w.error.connect(errors.append)
    w.run()
    return result, errors


def test_polystrain_worker_com_drift_only_changes_displacement(qapp):
    fixed, errors = _run_polystrain(_make_polystrain_params("Fix Framework Drift"))
    assert not errors, errors
    by_all, errors_all = _run_polystrain(_make_polystrain_params("Fix All Atoms Drift"))
    assert not errors_all, errors_all
    uncorrected, errors_none = _run_polystrain(_make_polystrain_params("None"))
    assert not errors_none, errors_none

    assert fixed["metadata"]["com_mode"] == "Fix Framework Drift"
    assert fixed["metadata"]["com_framework_atom_count"] == 6
    assert fixed["metadata"]["com_reference_frame"] == 0
    assert by_all["metadata"]["com_all_atom_count"] == 7

    assert np.isclose(fixed["dist_time_all"][-1, 0], 0.0, atol=1e-9)
    assert np.isclose(by_all["dist_time_all"][-1, 0], 0.0, atol=1e-9)
    assert np.isclose(uncorrected["dist_time_all"][-1, 0], 2.0, atol=1e-9)

    # 凸包指标基于中心-配体相对坐标，整体平移不影响体积
    assert np.allclose(fixed["mean_vol_t"], uncorrected["mean_vol_t"])
    assert np.allclose(by_all["mean_vol_t"], uncorrected["mean_vol_t"])
