"""HopTrack worker: PBC-safe reference sites and hop analysis."""
import numpy as np

from comppost_core.io import parse_xyz_steps


def _make_params(n_frames=10, eq_frac=0.2, **overrides):
    lines = []
    for f in range(n_frames):
        lines.append("2")
        lines.append(f"i = {f}")
        # Two Ti ions crossing the x boundary during the reference window
        x0 = (9.5 + 1.0 * f) % 10.0
        x1 = (2.5 + 1.0 * f) % 10.0
        lines.append(f"Ti {x0:.6f} 5.0 5.0")
        lines.append(f"Ti {x1:.6f} 5.0 5.0")
    headers, _ = parse_xyz_steps(lines)
    params = dict(
        raw_xyz=lines, xyz_headers=headers, idxXYZ=np.arange(n_frames),
        cell_data=[np.eye(3) * 10.0 for _ in range(n_frames)],
        idxCELL=np.arange(n_frames), targetElem="Ti",
        r_site=3.0, persist_window=2, dt_fs=10.0, eqWindowFrac=eq_frac,
    )
    params.update(overrides)
    return params


def _run_worker(params):
    from HopTracktools.worker import DynamicHopVoronoiWorker

    w = DynamicHopVoronoiWorker(params)
    result, errors = {}, []
    w.result.connect(lambda payload: result.update(payload))
    w.error.connect(errors.append)
    w.run()
    return result, errors


def _make_framework_drift_params(com_mode="Fix Framework Drift", n_frames=10,
                                 eq_frac=0.2, drift=0.5):
    lines = []
    for f in range(n_frames):
        lines.append("3")
        lines.append(f"i = {f}")
        shift = drift * f
        lines.append(f"Ti {(1.0 + shift) % 10.0:.6f} 5.0 5.0")
        lines.append(f"Ti {(6.0 + shift) % 10.0:.6f} 5.0 5.0")
        lines.append(f"O {(4.0 + shift) % 10.0:.6f} 5.0 5.0")
    headers, _ = parse_xyz_steps(lines)
    return dict(
        raw_xyz=lines, xyz_headers=headers, idxXYZ=np.arange(n_frames),
        cell_data=[np.eye(3) * 10.0 for _ in range(n_frames)],
        idxCELL=np.arange(n_frames), targetElem="Ti",
        r_site=0.8, persist_window=2, dt_fs=10.0, eqWindowFrac=eq_frac,
        comMode=com_mode,
    )


def test_reference_sites_use_unwrapped_fractional_mean(qapp):
    from HopTracktools.worker import DynamicHopVoronoiWorker

    w = DynamicHopVoronoiWorker(_make_params())
    result, errors = {}, []
    w.result.connect(lambda payload: result.update(payload))
    w.error.connect(errors.append)
    w.run()

    assert not errors, errors
    meta = result["metadata"]
    sites = meta["reference_sites_frac"]
    # first 20% = frames 0 and 1: ion0 unwrapped frac x 0.95 -> 1.05 (mean 1.0);
    # ion1 0.25 -> 0.35 (mean 0.30). Averaging raw wrapped coords would give 0.5.
    assert np.allclose(sites[0], [1.0, 0.5, 0.5], atol=1e-6)
    assert np.allclose(sites[1], [0.30, 0.5, 0.5], atol=1e-6)
    assert result["unwrap_diagnostics"]["n_ambiguous"] == 0
    assert meta["eq_window_frames"] == 2
    assert meta["com_mode"] == "None"


def test_com_drift_removal_restores_reference_sites(qapp):
    # 全原子每帧沿 x 漂移 0.5 Å；未扣除时前两帧参考位点偏 0.25 Å
    for mode in ("Fix Framework Drift", "Fix All Atoms Drift"):
        result, errors = _run_worker(_make_framework_drift_params(com_mode=mode))
        assert not errors, errors
        meta = result["metadata"]
        assert meta["com_mode"] == mode
        assert np.allclose(meta["reference_sites_frac"],
                           [[0.1, 0.5, 0.5], [0.6, 0.5, 0.5]], atol=1e-6)

    result_none, errors_none = _run_worker(_make_framework_drift_params(com_mode="None"))
    assert not errors_none, errors_none
    assert np.allclose(result_none["metadata"]["reference_sites_frac"],
                       [[0.125, 0.5, 0.5], [0.625, 0.5, 0.5]], atol=1e-6)


def test_com_drift_framework_mode_requires_framework_atoms(qapp):
    # _make_params 只有 Ti 目标离子，没有非目标框架原子
    result, errors = _run_worker(_make_params(comMode="Fix Framework Drift"))
    assert not result
    assert errors and "framework" in errors[0].lower()


def test_com_drift_rejects_unknown_mode(qapp):
    result, errors = _run_worker(_make_params(comMode="Bad Mode"))
    assert not result
    assert errors and "Unknown COM drift mode" in errors[0]


def test_site_kinetics_waiting_times_and_hop_vectors(qapp):
    n_frames = 10
    lines = []
    for f in range(n_frames):
        lines.append("2")
        lines.append(f"i = {f}")
        x0 = 1.0 if f < 5 else 4.0
        lines.append(f"Ti {x0:.6f} 5.0 5.0")
        lines.append("Ti 4.0 5.0 5.0")
    headers, _ = parse_xyz_steps(lines)
    params = dict(
        raw_xyz=lines, xyz_headers=headers, idxXYZ=np.arange(n_frames),
        cell_data=[np.eye(3) * 10.0 for _ in range(n_frames)],
        idxCELL=np.arange(n_frames), targetElem="Ti",
        r_site=1.0, persist_window=2, dt_fs=10.0, eqWindowFrac=0.2,
    )

    result, errors = _run_worker(params)
    assert not errors, errors
    assert len(result["hop_events"]) == 1
    assert result["hop_events"][0][2] == "Site #1"
    assert result["hop_events"][0][3] == "Site #2"
    assert np.allclose(result["hop_vectors"], [[3.0, 0.0, 0.0]])
    assert np.allclose(result["site_occupancy"], [0.25, 0.75])
    matrix = result["site_transition_matrix"]
    assert matrix.shape == (2, 2)
    assert int(matrix[0, 1]) == 1 and int(matrix.sum()) == 1
    assert np.allclose(result["site_mean_residence"], [0.04, 0.0])
    assert list(result["site_arrivals"]) == [0, 1]
    assert list(result["site_departures"]) == [1, 0]
    assert np.allclose(result["residence_survival_t"], [0.04])
    assert np.allclose(result["residence_survival"], [1.0])
    assert np.isclose(result["residence_median"], 0.04)
    assert result["residence_weibull_beta"] == 1.0
    assert result["hop_reversals"] == 0
    assert result["coincident_hop_pairs"] == 0
    assert result["site_assignment_fraction"] == 1.0
    assert result["mean_site_confidence"] == 1.0
    assert np.allclose(result["site_transition_prob"], [[0.0, 1.0], [0.0, 1.0]])
    assert np.isclose(result["site_mfpt_hops"][0, 1], 1.0)
    assert np.isnan(result["site_mfpt_hops"][1, 0])
    assert list(result["hop_cluster_sizes"]) == [1]
    assert result["multi_hop_cluster_count"] == 0
    assert result["bottleneck_site_t"].shape == (2, n_frames)
    assert result["hop_bottleneck_radii"] == [0.0]
    assert result["mean_bottleneck_at_hops"] == 0.0
