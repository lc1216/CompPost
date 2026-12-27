"""统一的后台计算线程基类。"""
from PyQt6.QtCore import QThread, pyqtSignal

from comppost_core.cancellation import ComputeCancelled
from comppost_core.results import validate_payload, validate_result


class ComputeWorker(QThread):
    """所有后台计算线程的基类。

    统一信号约定：

    * ``result(dict)``   —— 计算成功，携带结果负载
    * ``error(str)``     —— 计算失败，携带错误信息
    * ``progress(str)``  —— 进度提示

    .. warning::
       **不要**把完成信号命名为 ``finished``。``finished`` 是 ``QThread`` 的
       内置信号，子类重新声明会将其遮蔽：线程真正结束时 Qt 内部依赖的
       ``finished`` 语义被替换成自定义负载信号，视图侧与线程清理逻辑随之失配
       （历史上 ``AIMDtools``、``PolyStraintools``、``Chgcartools`` 都踩过）。

    子类的 ``run()`` 应在结尾通过 :meth:`publish_result` 发布结果（这样
    :attr:`result_contract` 声明的字段契约会被真正校验），异常时
    ``self.error.emit(str(exc))``；长循环中可检查
    ``self.isInterruptionRequested()`` 以响应 :meth:`stop`。
    """

    result = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    #: 结果契约的工具标识（见 ``comppost_core.results.RESULT_TYPES``）。
    #: 设置后，:meth:`publish_result` 会在发射前校验必需字段。
    result_contract = None

    def __init__(self, parent=None):
        super().__init__(parent)
        # 线程结束后释放 C++ 对象，避免重复计算积累 QThread 子对象。
        self.finished.connect(self.deleteLater)

    def publish_result(self, payload: dict):
        """校验并发布结果负载。

        ``result_contract`` 被设置时，先按 :func:`validate_result` 校验必需
        字段；缺字段会抛出 ``ResultContractError``，由 ``run()`` 的异常处理
        转为 ``error`` 信号 —— 而不是让视图在取值时收到一个残缺的 dict。
        """
        if self.result_contract:
            validate_result(self.result_contract, payload)
        self.result.emit(payload)

    def stop(self):
        """请求终止线程（协作式）。

        子类需在耗时的循环里主动检查 ``self.isInterruptionRequested()``
        并提前 return，否则本调用只设置标志位。
        """
        self.requestInterruption()

    # -- 便捷方法 ---------------------------------------------------------
    def emit_progress(self, message: str):
        """转发一条进度消息。"""
        self.progress.emit(message)

    def emit_error(self, exc, prefix: str = ""):
        """把异常格式化为错误信号。"""
        self.error.emit(f"{prefix}{exc}")

    def raise_if_cancelled(self):
        """Raise :class:`ComputeCancelled` if interruption was requested."""
        if self.isInterruptionRequested():
            raise ComputeCancelled()


class FunctionWorker(ComputeWorker):
    """Run ``fn()`` in a worker thread and deliver its return value via ``result``.

    ``fn`` may raise :class:`comppost_core.cancellation.ComputeCancelled`
    (directly or through :func:`comppost_core.cancellation.check_cancel`) when
    it observes a cancellation token; that stops the worker silently instead
    of emitting an error.
    """

    def __init__(self, fn, parent=None, required_fields=None, label="result"):
        super().__init__(parent)
        self._fn = fn
        self._required_fields = tuple(required_fields) if required_fields else None
        self._label = label

    def run(self):
        try:
            payload = self._fn()
            if self._required_fields:
                payload = validate_payload(payload, self._required_fields, self._label)
        except ComputeCancelled:
            return
        except Exception as exc:          # 线程内异常必须转为信号，不能抛出线程边界
            self.error.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.result.emit(payload)


def shutdown_worker(worker):
    """Request interruption and wait for a running worker before Qt teardown.

    Never call ``deleteLater()`` on a still-running QThread.  Calling this
    helper requests cooperative cancellation and waits for the thread to
    finish before its parent widget is destroyed.
    """
    if worker is None:
        return
    try:
        running = worker.isRunning()
    except RuntimeError:
        return  # wrapper already deleted by finished -> deleteLater
    if running:
        worker.requestInterruption()
        try:
            worker.wait()
        except RuntimeError:
            pass


def shutdown_workers(root):
    """Stop all running QThread descendants of ``root`` before teardown.

    Child widgets do not receive ``QCloseEvent`` when their top-level window
    closes, so top-level windows (via ``comppost_launch.ToolWindow``) must call
    this helper explicitly.  All interruption requests are issued before
    waiting so independent workers can stop in parallel; workers without
    cooperative checks still delay shutdown until their current operation
    finishes.
    """
    if root is None:
        return
    running = []
    try:
        for worker in root.findChildren(QThread):
            try:
                if worker.isRunning():
                    running.append(worker)
            except RuntimeError:
                continue
    except RuntimeError:
        return
    for worker in running:
        try:
            worker.requestInterruption()
        except RuntimeError:
            pass
    for worker in running:
        try:
            worker.wait()
        except RuntimeError:
            pass
