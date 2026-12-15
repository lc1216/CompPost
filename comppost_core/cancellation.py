"""Cooperative-cancellation primitives shared by workers and pure kernels.

Kept free of Qt so pure computation modules (e.g. ``Trajtools.analysis``) can
import it without loading PyQt6.
"""


class ComputeCancelled(Exception):
    """Raised when a worker's cooperative cancellation token is set."""


def check_cancel(cancel_check):
    """Raise :class:`ComputeCancelled` if ``cancel_check()`` returns True."""
    if cancel_check is not None and cancel_check():
        raise ComputeCancelled()
