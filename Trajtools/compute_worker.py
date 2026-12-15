"""Trajtools 内部通用后台计算 worker。

实现已统一到 :mod:`comppost_core.worker`（``FunctionWorker``）；这里保留原
导入路径以兼容各 tab。
"""
from comppost_core.worker import FunctionWorker

__all__ = ["FunctionWorker"]
