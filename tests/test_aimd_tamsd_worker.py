"""AIMD worker: TAMSD mode returns time-averaged arrays (window + full trajectory)."""
import numpy as np


def _synthetic_params(n_frames=40, n_atoms=3):
    from comppost_core.io import parse_xyz_steps

    rng = np.random.default_rng(0)
    lines = []
    for f in range(n_frames):
        lines.append(str(n_atoms))
        lines.append(f"i = {f}")
        for i in range(n_atoms):
            x, y, z = rng.normal(scale=0.2, size=3)
            lines.append(f"{'Ti' if i == 0 else 'O'} {x:.6f} {y:.6f} {z:.6f}")

    headers, _ = parse_xyz_steps(lines)
    cell = [np.eye(3) * 10.0 for _ in range(n_frames)]
    return dict(
        raw_xyz=lines, xyz_headers=headers, idxXYZ=np.arange(n_frames),
        cell_data=cell, idxCELL=np.arange(n_frames), hasOut=False, alignedEnergies=[],
        targetElem="Ti", anionChoice="O", r_cut=3.0, dt_fs=10.0, Temp_K=600.0,
        startFrame=1, endFrame=n_frames, comMode="None", originAtStart=False,
    )


def _run_worker(params):
    from AIMDtools.worker import AIMDCalcWorker

    w = AIMDCalcWorker(params)
    out, errors = {}, []
    w.result.connect(lambda payload: out.update(payload))
    w.error.connect(lambda msg: errors.append(msg))
    w.run()
    assert not errors, errors
    return out


def test_worker_tamsd_returns_window_and_full_arrays(qapp):
    n_frames = 40
    out = _run_worker(dict(_synthetic_params(n_frames), msdMode="tamsd"))

    assert out["msd_mode"] == "tamsd"
    for key in ("tamsd_time", "tamsd_total", "tamsd_a", "tamsd_b", "tamsd_c",
                "tamsd_fit_tot", "tamsd_full_time", "tamsd_full_total",
                "tamsd_full_a", "tamsd_full_b", "tamsd_full_c"):
        assert out[key] is not None, key

    # 窗口 = 全轨迹（start=0, end=n_frames）时，两组 TAMSD 应一致
    assert len(out["tamsd_time"]) == n_frames
    assert len(out["tamsd_full_time"]) == n_frames
    assert np.allclose(out["tamsd_time"], out["tamsd_full_time"])
    assert np.allclose(out["tamsd_total"], out["tamsd_full_total"])


def test_worker_single_mode_has_no_tamsd(qapp):
    out = _run_worker(dict(_synthetic_params(), msdMode="single"))

    assert out["msd_mode"] == "single"
    assert out["tamsd_time"] is None
    assert out["tamsd_full_time"] is None


def test_worker_warns_when_step_near_half_box(qapp):
    """相邻帧位移接近半盒时，worker 应在进度信号里给出 PBC 警告。"""
    from comppost_core.io import parse_xyz_steps

    n_frames = 4
    lines = []
    for f in range(n_frames):
        lines.append("2")
        lines.append(f"i = {f}")
        lines.append(f"Ti {4.8 * f:.4f} 0.0 0.0")
        lines.append("O 0.0 5.0 5.0")
    headers, _ = parse_xyz_steps(lines)
    params = dict(
        raw_xyz=lines, xyz_headers=headers, idxXYZ=np.arange(n_frames),
        cell_data=[np.eye(3) * 10.0 for _ in range(n_frames)], idxCELL=np.arange(n_frames),
        hasOut=False, alignedEnergies=[], targetElem="Ti", anionChoice="O",
        r_cut=3.0, dt_fs=10.0, Temp_K=600.0, startFrame=1, endFrame=n_frames,
        comMode="None", originAtStart=False, msdMode="single",
    )

    from AIMDtools.worker import AIMDCalcWorker

    w = AIMDCalcWorker(params)
    msgs, errors, result = [], [], {}
    w.progress.connect(msgs.append)
    w.error.connect(errors.append)
    w.result.connect(lambda payload: result.update(payload))
    w.run()

    assert not errors, errors
    assert result["msd_mode"] == "single"
    assert any("半盒" in msg for msg in msgs), msgs
    assert result["unwrap_diagnostics"]["n_ambiguous"] >= 1
