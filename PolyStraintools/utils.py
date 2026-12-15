"""动态多面体应变分析轨迹解析入口（底层实现统一在 :mod:`comppost_core.io`）。"""
from comppost_core.io import parse_cell_steps, parse_out_steps, parse_xyz_steps


class PolyStrainParser:
    """动态多面体应变分析专用轨迹解析工具"""

    @staticmethod
    def parseXYZSteps(lines):
        return parse_xyz_steps(lines)

    @staticmethod
    def parseCELLSteps(lines):
        return parse_cell_steps(lines)

    @staticmethod
    def parseOUTSteps(lines):
        return parse_out_steps(lines)
