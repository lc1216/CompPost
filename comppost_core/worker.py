"""统一的后台计算线程基类。"""
from PyQt6.QtCore import QThread, pyqtSignal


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

    子类的 ``run()`` 应在结尾 ``self.result.emit(payload)``，异常时
    ``self.error.emit(str(exc))``；长循环中可检查
    ``self.isInterruptionRequested()`` 以响应 :meth:`stop`。
    """

    result = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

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
