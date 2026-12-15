"""共享解析器 (comppost_core.io) 与四个工具 ``*Parser`` 委托层的一致性测试。"""
import numpy as np

from comppost_core.io import parse_cell_steps, parse_out_steps, parse_xyz_steps

XYZ_LINES = [
    "2",                       # 帧 1
    "i = 0 comment",
    "Ti 0.0 0.0 0.0",
    "O 1.0 0.0 0.0",
    "",                        # 空行应被跳过
    "2",                       # 帧 2：注释行没有步数 -> 回退为帧序号
    "no step token here",
    "Ti 0.1 0.0 0.0",
    "O 1.1 0.0 0.0",
    "2",                       # 帧 3
    "Step: 42",
    "Ti 0.2 0.0 0.0",
    "O 1.2 0.0 0.0",
]

CELL_LINES = [
    "# comment",
    "0 1.0 10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0",
    "short line ignored",
    "1 2.0 10.5 0.0 0.0 0.0 10.5 0.0 0.0 0.0 10.5",
]

OUT_LINES = [
    " MD| Step number 0",
    " CELL| Vector a [Angstrom]: 10.0 0.0 0.0",
    " CELL| Vector b [Angstrom]: 0.0 10.0 0.0",
    " CELL| Vector c [Angstrom]: 0.0 0.0 10.0",
    " MD| Step number 1",
    " CELL| Vector a [Angstrom]: 11.0 0.0 0.0",
    " CELL| Vector b [Angstrom]: 0.0 11.0 0.0",
    " CELL| Vector c [Angstrom]: 0.0 0.0 11.0",
]


# ---------------------------------------------------------------------------
# 共享实现本身
# ---------------------------------------------------------------------------
def test_parse_xyz_steps_headers_and_steps():
    headers, steps = parse_xyz_steps(XYZ_LINES)
    assert headers == [2, 7, 11]         # 1-based 注释行号
    assert steps == [0, 1, 42]           # 第 2 帧无编号 -> 回退为帧序号 1


def test_parse_cell_steps_reads_lattice():
    steps, cell_data = parse_cell_steps(CELL_LINES)
    assert steps == [0, 1]
    assert len(cell_data) == 2
    assert np.allclose(cell_data[0], np.eye(3) * 10.0)
    assert np.allclose(cell_data[1], np.eye(3) * 10.5)


def test_parse_out_steps_reads_cell_vectors():
    steps, cell_data = parse_out_steps(OUT_LINES)
    assert steps == [0, 1]
    assert np.allclose(cell_data[0], np.eye(3) * 10.0)
    assert np.allclose(cell_data[1], np.eye(3) * 11.0)


def test_parsers_tolerate_empty_input():
    assert parse_xyz_steps([]) == ([], [])
    assert parse_cell_steps([]) == ([], [])
    assert parse_out_steps([]) == ([], [])


# ---------------------------------------------------------------------------
# 四个工具的 Parser 类必须委托到同一实现（防止再次分叉）
# ---------------------------------------------------------------------------
def test_all_tool_parsers_delegate_to_shared_io():
    from AIMDtools.utils import AIMDParser
    from HopTracktools.utils import HopTrackParser
    from PolyStraintools.utils import PolyStrainParser
    from Trajtools.utils import TrajParser

    expected_xyz = parse_xyz_steps(XYZ_LINES)
    expected_cell = parse_cell_steps(CELL_LINES)
    expected_out = parse_out_steps(OUT_LINES)

    for cls in (AIMDParser, HopTrackParser, PolyStrainParser, TrajParser):
        assert cls.parseXYZSteps(XYZ_LINES) == expected_xyz, cls.__name__

        steps, cells = cls.parseCELLSteps(CELL_LINES)
        assert steps == expected_cell[0], cls.__name__
        assert len(cells) == len(expected_cell[1])
        assert all(np.allclose(a, b) for a, b in zip(cells, expected_cell[1])), cls.__name__

        steps, cells = cls.parseOUTSteps(OUT_LINES)
        assert steps == expected_out[0], cls.__name__
        assert len(cells) == len(expected_out[1])
        assert all(np.allclose(a, b) for a, b in zip(cells, expected_out[1])), cls.__name__
