"""Trajtools 的轨迹数据通道。

各分析 tab 原本只接收**单帧**结构 ``(cell, elements, coords, labels)``，因此
Steinhardt / Voronoi / RDF 都只能做静态快照。本模块把「XYZ 帧 + 对应晶格」
封装成按需解析的帧访问器，让 tab 可以逐帧演化，同时避免一次性展开大轨迹。

帧的行号约定（与 ``TrajParser.parseXYZSteps`` 一致）：

* ``xyz_headers[i]`` 是第 i 帧**注释行**的 1-based 行号；
* 该注释行的上一行是原子数，下一行起是原子坐标。
"""
import numpy as np

from Trajtools.utils import TrajParser


class TrajectoryFrames:
    """XYZ 轨迹 + 晶格的逐帧访问器（惰性解析）。

    Parameters
    ----------
    raw_xyz : list[str]
        XYZ 文件全部行。
    xyz_headers, xyz_steps : list[int]
        ``TrajParser.parseXYZSteps`` 的返回值。
    cell_steps, cell_data : list
        ``TrajParser.parseCELLSteps`` / ``parseOUTSteps`` 的返回值。
    """

    def __init__(self, raw_xyz, xyz_headers, xyz_steps, cell_steps, cell_data):
        self.raw_xyz = raw_xyz
        self.xyz_headers = xyz_headers
        self.xyz_steps = xyz_steps
        self.cell_steps = cell_steps
        self.cell_data = cell_data

        self._aligned = None
        self._elements = None
        self._labels = None

    # -- 对齐 -------------------------------------------------------------
    def aligned(self):
        """返回按共同步数对齐后的 ``(steps, idx_xyz, idx_cell)``。"""
        if self._aligned is None:
            common, ix, ic = np.intersect1d(
                self.xyz_steps, self.cell_steps, return_indices=True
            )
            self._aligned = (common, ix, ic)
        return self._aligned

    @property
    def n_frames(self):
        return len(self.aligned()[0])

    def __len__(self):
        return self.n_frames

    @property
    def steps(self):
        return list(self.aligned()[0])

    # -- 帧访问 -----------------------------------------------------------
    def _atom_lines(self, i):
        _common, ix, _ic = self.aligned()
        h = self.xyz_headers[ix[i]] - 1        # 注释行的 0-based 下标
        n_atoms = int(self.raw_xyz[h - 1].strip())
        return self.raw_xyz[h + 1: h + 1 + n_atoms]

    def symbols_and_labels(self):
        """第 0 帧的原子符号与唯一标签（各帧原子序一致）。"""
        if self._elements is None:
            symbols = [line.split()[0] for line in self._atom_lines(0)]
            self._elements = np.array(symbols)
            counters = {}
            labels = []
            for el in symbols:
                counters[el] = counters.get(el, 0) + 1
                labels.append(f"{el}{counters[el]}")
            self._labels = labels
        return self._elements, list(self._labels)

    def cell_of(self, i):
        _common, _ix, ic = self.aligned()
        return np.asarray(self.cell_data[ic[i]], dtype=float)

    def coords_of(self, i):
        lines = self._atom_lines(i)
        return np.array([[float(p) for p in line.split()[1:4]] for line in lines], dtype=float)

    def frame(self, i):
        """返回第 i 帧的 ``(cell, elements, coords)``。"""
        elements, _labels = self.symbols_and_labels()
        return self.cell_of(i), elements, self.coords_of(i)

    def iter_frames(self):
        """逐帧产出 ``(i, cell, elements, coords)``。"""
        elements, _labels = self.symbols_and_labels()
        for i in range(self.n_frames):
            yield i, self.cell_of(i), elements, self.coords_of(i)


def build_trajectory(raw_xyz, xyz_headers, xyz_steps, cell_steps, cell_data):
    """构造 :class:`TrajectoryFrames`；任一输入为空时返回 ``None``。"""
    if not raw_xyz or not xyz_headers or not xyz_steps or not cell_steps or not cell_data:
        return None
    aligned, _ix, _ic = np.intersect1d(xyz_steps, cell_steps, return_indices=True)
    if len(aligned) == 0:
        return None
    return TrajectoryFrames(raw_xyz, xyz_headers, xyz_steps, cell_steps, cell_data)
