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
