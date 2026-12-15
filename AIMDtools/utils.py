"""AIMD 轨迹与晶格解析入口（底层实现统一在 :mod:`comppost_core.io`）。

保留 ``AIMDParser`` 的类名与静态方法签名，供既有调用方继续使用；
解析逻辑只有一份，不再随各工具复制。
"""
from comppost_core.io import parse_cell_steps, parse_out_steps, parse_xyz_steps


class AIMDParser:
    """AIMD 轨迹与晶格结构解析引擎"""

    @staticmethod
    def parseXYZSteps(lines):
        return parse_xyz_steps(lines)

    @staticmethod
    def parseCELLSteps(lines):
        return parse_cell_steps(lines)

    @staticmethod
    def parseOUTSteps(lines):
        return parse_out_steps(lines)
