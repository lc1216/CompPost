"""Frame-wise mean bond length and ligand-exchange metrics."""
import numpy as np
import pytest

from Trajtools.analysis import (
    BOND_LENGTH_METRIC,
    EXCHANGE_METRIC,
    compute_frame_series,
)


class _TwoAtomTrajectory:
    """Ti at (1,1,1); O moves out of and back into a 2.5 A cutoff."""

    def __init__(self):
        self.steps = [0, 1, 2]
        self._coords = [
            np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]]),
            np.array([[1.0, 1.0, 1.0], [6.0, 1.0, 1.0]]),
            np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]]),
        ]

    def symbols_and_labels(self):
        return np.array(["Ti", "O"]), ["Ti1", "O1"]

    def iter_frames(self):
        for i, coords in enumerate(self._coords):
            yield i, np.eye(3) * 10.0, np.array(["Ti", "O"]), coords


def test_mean_bond_length_and_empty_shell_is_nan():
    traj = _TwoAtomTrajectory()
    payload = compute_frame_series(traj, BOND_LENGTH_METRIC, "Ti", "O", 2.5)
    y = payload["y"]
    assert y.shape == (3,)
    assert y[0] == pytest.approx(2.0)
    assert np.isnan(y[1])
    assert y[2] == pytest.approx(2.0)


def test_ligand_exchange_per_site_counts_entry_and_exit_events():
    traj = _TwoAtomTrajectory()
    payload = compute_frame_series(traj, EXCHANGE_METRIC, "Ti", "O", 2.5)
    assert np.allclose(payload["y"], [0.0, 1.0, 1.0])
    assert payload["n_sites"] == 1
