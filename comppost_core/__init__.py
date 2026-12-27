"""CompPost 共享基础设施（仅**非领域**逻辑）。

设计取舍见 ``micro-toolchain-desktop-architecture.md``「共享内核」一节：
这里只收纳与物理无关的样板——后台线程生命周期、结果负载的字段契约、
通用轨迹/晶格解析、PBC 展开工具、PDF 报告组装。
各子工具的**物理内核**与工具专属结构解析器仍归各自所有，不在此共享。

包初始化**不**导入 Qt：这样纯计算模块（例如 ``Trajtools.analysis``）可以在
无图形环境下导入 ``comppost_core.pbc`` / ``comppost_core.cancellation``。
``ComputeWorker`` / ``FunctionWorker`` 通过模块级 ``__getattr__`` 按需加载。

每个子工具的 ``main.py`` 都会把仓库根目录注入 ``sys.path``，因此
``from comppost_core.worker import ComputeWorker`` 在独立运行与聚合运行下
都可用。
"""
from comppost_core.io import parse_cell_steps, parse_out_steps, parse_xyz_steps
from comppost_core.pbc import (
    COM_DRIFT_MODES,
    minimum_image_fractional,
    remove_com_drift,
    unwrap_trajectory,
)
from comppost_core.results import (
    AIMD_RESULT_FIELDS,
    CHGCAR_RESULT_FIELDS,
    HOPTRACK_RESULT_FIELDS,
    POLYSTRAIN_RESULT_FIELDS,
    RESULT_FIELDS,
    ResultContractError,
    validate_result,
)

__all__ = [
    "ComputeWorker",
    "FunctionWorker",
    "RESULT_FIELDS",
    "AIMD_RESULT_FIELDS",
    "CHGCAR_RESULT_FIELDS",
    "HOPTRACK_RESULT_FIELDS",
    "POLYSTRAIN_RESULT_FIELDS",
    "ResultContractError",
    "validate_result",
    "parse_xyz_steps",
    "parse_cell_steps",
    "parse_out_steps",
    "minimum_image_fractional",
    "unwrap_trajectory",
    "COM_DRIFT_MODES",
    "remove_com_drift",
]


def __getattr__(name):
    if name in ("ComputeWorker", "FunctionWorker"):
        from comppost_core import worker as _worker
        return getattr(_worker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
