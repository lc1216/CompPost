"""Phase 2：Trajtools 通用后台计算 worker（FunctionWorker）的契约测试。"""
from comppost_core.worker import ComputeWorker
from Trajtools.compute_worker import FunctionWorker


def _run_and_drain(app, worker, timeout=5000):
    """启动 worker、等待结束，并排空事件队列以送达排队信号。"""
    worker.start()
    assert worker.wait(timeout), "worker did not finish in time"
    app.processEvents()


def test_function_worker_is_a_compute_worker():
    assert issubclass(FunctionWorker, ComputeWorker)


def test_function_worker_delivers_dict_payload(qapp):
    got = []
    worker = FunctionWorker(lambda: {"value": 42})
    worker.result.connect(lambda p: got.append(p))
    _run_and_drain(qapp, worker)
    assert got == [{"value": 42}]


def test_function_worker_converts_exception_to_error_signal(qapp):
    errs = []

    def boom():
        raise ValueError("boom")

    worker = FunctionWorker(boom)
    worker.error.connect(lambda m: errs.append(m))
    _run_and_drain(qapp, worker)

    assert len(errs) == 1, errs
    # 异常不能跨越线程边界，必须转成携带类型名的错误消息
    assert "ValueError" in errs[0] and "boom" in errs[0]
