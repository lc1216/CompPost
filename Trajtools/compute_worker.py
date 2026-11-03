"""Trajtools 内部通用后台计算 worker。

各 tab 的计算原本在主线程同步执行，大轨迹（上万原子 × 多帧）会让界面卡死。
这里提供一个通用的「执行一个纯计算函数并把结果回传」的 worker：计算函数必须
只接收快照参数、**不得**访问任何 Qt 控件（控件只能在 GUI 线程读写）。

用法::

    self._worker = FunctionWorker(lambda: compute_x(coords, elements, ...))
    self._worker.result.connect(self._on_x_computed)
    self._worker.error.connect(self._on_x_error)
    self._worker.start()
"""
from comppost_core.worker import ComputeWorker


class FunctionWorker(ComputeWorker):
    """在后台线程执行 ``fn()``，把返回值通过 ``result`` 送回 GUI 线程。"""

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self):
        try:
            self.result.emit(self._fn())
        except Exception as exc:  # 线程内异常必须转成 signal，不能抛出线程边界
            self.error.emit(f"{type(exc).__name__}: {exc}")
