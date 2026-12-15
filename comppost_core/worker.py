"""统一的后台计算线程基类。"""
from PyQt6.QtCore import QThread, pyqtSignal

from comppost_core.results import validate_result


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
