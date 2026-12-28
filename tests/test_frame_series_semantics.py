"""Correctness and sampling semantics of frame-wise analysis."""
import numpy as np
import pytest

import Trajtools.analysis as analysis
from Trajtools.analysis import (
    EXCHANGE_METRIC,
    NETWORK_CLUSTER_METRIC,
    RDF_METRIC,
    VOR_FRAC_METRIC,
    compute_frame_series,
    compute_rdf,
    compute_voronoi,
    mean_coordination_number,
)


class _CoordinationTrajectory:
    """Minimal trajectory adapter used to test group and shell semantics."""

    def __init__(self, frames, symbols=("Ti", "O")):
        self._frames = [np.asarray(frame, dtype=float) for frame in frames]
        self._symbols = np.asarray(symbols)
        self.steps = list(range(len(self._frames)))

    def symbols_and_labels(self):
        return self._symbols, [f"{s}{i + 1}" for i, s in enumerate(self._symbols)]

    def iter_frames(self):
        for i, coords in enumerate(self._frames):
            yield i, np.eye(3) * 10.0, self._symbols, coords


def test_optimized_voronoi_modes_match_full_output():
    rng = np.random.default_rng(3)
    coords = rng.random((32, 3)) * 10.0
    elements = np.array(["Ti"] * 4 + ["O"] * 28)
    labels = [f"{e}{i + 1}" for i, e in enumerate(elements)]
    centers = [0, 1, 2, 3]
    args = (coords, elements, np.eye(3) * 10.0, labels, centers,
            "All Elements", 0.01)

    full = compute_voronoi(*args)
    volume_only = compute_voronoi(
        *args, compute_topology=False, collect_connectivity=False)
    topology_only = compute_voronoi(
        *args, compute_volume=False, collect_connectivity=False)

    assert full["voronoi_results"]
    assert np.allclose(
        [r[2] for r in full["voronoi_results"]],
        [r[2] for r in volume_only["voronoi_results"]],
    )
    assert [r[1] for r in full["voronoi_results"]] == [
        r[1] for r in topology_only["voronoi_results"]]
    assert full["index_histogram"] == topology_only["index_histogram"]
    assert volume_only["connectivity_pairs"] == []
    assert volume_only["index_histogram"] == {}
    assert topology_only["vols_list"] == []


def test_direct_coordination_number_matches_rdf_integral():
    coords = np.array([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0], [0.0, -2.0, 0.0],
        [0.0, 0.0, 2.0], [0.0, 0.0, -2.0],
    ])
    elements = np.array(["Ti"] + ["O"] * 6)
    cell = np.eye(3) * 20.0
    mask = elements == "O"
    payload = compute_rdf(coords, elements, cell, [0], mask,
                          r_min=0.1, r_max=2.5, dr=0.05, sigma=0.0)
    direct = mean_coordination_number(
        coords, cell, [0], np.where(mask)[0], r_min=0.1, r_max=2.5)
    assert np.isclose(direct, payload["nr"][-1], atol=1e-12)
    assert np.isclose(direct, 6.0)


def test_shared_ligand_network_is_center_only_cluster():
    # Frame 0: one O bridges both Ti centers -> one connected cluster (1.0).
    # Frame 1: O belongs only to Ti1; Ti2 is an isolated node -> 1 of 2 (0.5).
    frames = [
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    ]
    traj = _CoordinationTrajectory(frames, symbols=("Ti", "Ti", "O"))
    payload = compute_frame_series(
        traj, NETWORK_CLUSTER_METRIC, "Ti", "O", r_cut=2.2)
    assert np.allclose(payload["y"], [1.0, 0.5])
    assert payload["n_sites"] == 2


def test_frame_stride_limits_parsing_and_scales_exchange_interval():
    frames = [
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
    ]
    traj = _CoordinationTrajectory(frames)
    full = compute_frame_series(traj, EXCHANGE_METRIC, "Ti", "O", r_cut=3.0)
    sampled = compute_frame_series(
        traj, EXCHANGE_METRIC, "Ti", "O", r_cut=3.0, frame_stride=2)

    assert np.allclose(full["y"], [0.0, 0.0, 1.0, 0.0])
    assert np.allclose(sampled["y"], [0.0, 0.5])
    assert sampled["frame_indices"].tolist() == [0, 2]
    assert sampled["steps"] == [0, 2]
    assert sampled["frame_stride"] == 2
    assert sampled["n_frames_total"] == 4
    with pytest.raises(ValueError):
        compute_frame_series(traj, EXCHANGE_METRIC, "Ti", "O", 3.0, frame_stride=0)


def test_voronoi_frame_metrics_use_all_neighbors(qapp, monkeypatch):
    frames = [
        [[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]],
        [[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]],
    ]
    traj = _CoordinationTrajectory(frames)
    captured = {}
    real = analysis.compute_voronoi

    def spy(*args, **kwargs):
        captured["l_filter"] = args[5]
        return real(*args, **kwargs)

    monkeypatch.setattr(analysis, "compute_voronoi", spy)
    payload = compute_frame_series(traj, VOR_FRAC_METRIC, "Ti", "O", 3.0)
    assert captured["l_filter"] == "All Elements"
    assert np.allclose(payload["y"], [1.0, 1.0])
    assert payload["ligand"] == "All"


def test_long_trajectory_defaults_to_bounded_sampling(qapp):
    from PyQt6.QtWidgets import QApplication
    from Trajtools.tab_frame_evolution import Tab_FrameEvolution

    class _LongTrajectory:
        n_frames = 1501

        def symbols_and_labels(self):
            return np.array(["Ti", "O"]), ["Ti1", "O1"]

    tab = Tab_FrameEvolution()
    try:
        tab.set_trajectory(_LongTrajectory())
        assert tab.spin_stride.value() == 8
        assert tab.spin_stride.maximum() == 1501
        assert "Sampling: 188 / 1501 frames (every 8)" == tab.lbl_sampling.text()
        assert tab.btn_calc.isEnabled()
        tab.spin_stride.setValue(1)
        assert "Sampling: 1501 / 1501 frames (every 1)" == tab.lbl_sampling.text()
        assert "set Frame Stride = 1" in tab.lbl_metrics.text()
        tab.cb_metric.setCurrentText(VOR_FRAC_METRIC)
        assert not tab.cb_ligand.isEnabled()
        assert not tab.spin_rcut.isEnabled()
        tab.cb_metric.setCurrentText(NETWORK_CLUSTER_METRIC)
        assert tab.cb_ligand.isEnabled()
        assert tab.spin_rcut.isEnabled()
        tab._on_series_done({
            "y": np.array([1.0, 2.0, 3.0]),
            "metric": RDF_METRIC,
            "center": "Ti",
            "ligand": "O",
            "n_sites": 1,
            "frame_indices": np.array([0, 8, 16]),
            "steps": [0, 8, 16],
            "frame_stride": 8,
            "n_frames_total": 1501,
        })
        assert tab.series is not None
        assert "Sampled  : 3 / 1501 frames" in tab.lbl_metrics.text()
        assert "Stride   : 8" in tab.lbl_metrics.text()
        assert np.allclose(tab.fig.axes[0].lines[0].get_xdata(), [0, 8, 16])
        QApplication.processEvents()
    finally:
        tab.close()
        tab.deleteLater()
