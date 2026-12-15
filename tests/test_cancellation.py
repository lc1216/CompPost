"""Cooperative cancellation of FunctionWorker and pure Trajtools kernels."""
import numpy as np
import pytest

from comppost_core.cancellation import ComputeCancelled, check_cancel


def test_function_worker_cancellation_is_silent(qapp):
    from comppost_core.worker import FunctionWorker

    def task():
        check_cancel(lambda: True)
        return {"value": 1}

    w = FunctionWorker(task)
    results, errors = [], []
    w.result.connect(results.append)
    w.error.connect(errors.append)
    w.run()

    assert results == []
    assert errors == []


def test_compute_rdf_honours_cancel_check():
    from Trajtools.analysis import compute_rdf

    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    elements = np.array(["Ti", "O"])
    cell = np.eye(3) * 10.0
    with pytest.raises(ComputeCancelled):
        compute_rdf(coords, elements, cell, [0], np.array([False, True]),
                    0.1, 2.0, 0.1, 0.0, cancel_check=lambda: True)


def test_function_worker_can_still_deliver_results(qapp):
    from comppost_core.worker import FunctionWorker

    w = FunctionWorker(lambda: {"value": 42})
    results, errors = [], []
    w.result.connect(results.append)
    w.error.connect(errors.append)
    w.run()
    assert results == [{"value": 42}]
    assert errors == []


def test_function_worker_validates_required_fields(qapp):
    from comppost_core.worker import FunctionWorker

    w = FunctionWorker(lambda: {"a": 1}, required_fields=("a", "b"), label="Demo")
    results, errors = [], []
    w.result.connect(results.append)
    w.error.connect(errors.append)
    w.run()
    assert results == []
    assert errors and "b" in errors[0] and "Demo" in errors[0]

    w2 = FunctionWorker(lambda: {"a": 1, "b": 2}, required_fields=("a", "b"))
    results2, errors2 = [], []
    w2.result.connect(results2.append)
    w2.error.connect(errors2.append)
    w2.run()
    assert results2 == [{"a": 1, "b": 2}]
    assert errors2 == []
