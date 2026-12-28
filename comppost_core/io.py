"""通用的轨迹 / 晶格文件解析器（非领域基础设施）。

``parseXYZSteps`` / ``parseCELLSteps`` / ``parseOUTSteps`` 原先在
``AIMDtools`` / ``HopTracktools`` / ``PolyStraintools`` / ``Trajtools`` 各有一份
（共 12 个函数定义）。它们只依赖正则与 numpy，属于与物理无关的基础设施，
因此收敛到本模块作为唯一来源。

各工具的 ``utils.py`` 仍保留原有的 ``XxxParser.parseXYZSteps`` 等类与静态方法
（委托到这里），所以所有既有调用方无需修改。
"""
import re

import numpy as np


def parse_xyz_steps(lines):
    """解析 XYZ 轨迹行，返回 ``(headers, steps)``。

    * ``headers``：每一帧**注释行**的 1-based 行号列表（与该帧的原子数行相邻）；
    * ``steps``：每一帧的步数。优先从注释行里匹配 ``i = 100`` / ``Step: 100``
      之类编号；匹配不到时回退为帧序号（从 0 递增）。
    """
    headers = []
    steps = []
    i = 0
    n_lines = len(lines)
    step_counter = 0

    while i < n_lines:
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.isdigit():
            num_atoms = int(line)
            comment_idx = i + 1
            if comment_idx < n_lines:
                comment_line = lines[comment_idx].strip()
                # 匹配常见的 Step/i 编号，如 "i = 100", "Step: 100", "STEP 100"
                match = re.search(r'(?:i|step|frame)\s*[:=]?\s*(\d+)', comment_line, re.IGNORECASE)
                if match:
                    step_val = int(match.group(1))
                else:
                    step_val = step_counter

                headers.append(comment_idx + 1)  # 1-based 注释行位置
                steps.append(step_val)
                step_counter += 1
                i = comment_idx + 1 + num_atoms
                continue
        i += 1
    return headers, steps


def parse_cell_steps(lines):
    """解析 CP2K 或通用 ``.cell`` 晶格文件。

    行格式通常为：``Step Time[fs] Ax Ay Az Bx By Bz Cx Cy Cz ...``
    （至少 11 列；第 0 列是步数，第 2..10 列是三个晶格矢量）。
    """
    steps = []
    cell_data = []
    for line in lines:
        line_str = line.strip()
        if not line_str or line_str.startswith('#'):
            continue
        parts = line_str.split()
        if len(parts) >= 11:
            try:
                step = int(float(parts[0]))
                ax, ay, az = float(parts[2]), float(parts[3]), float(parts[4])
                bx, by, bz = float(parts[5]), float(parts[6]), float(parts[7])
                cx, cy, cz = float(parts[8]), float(parts[9]), float(parts[10])
                steps.append(step)
                cell_data.append(
                    np.array([[ax, ay, az], [bx, by, bz], [cx, cy, cz]], dtype=np.float64))
            except ValueError:
                continue
    return steps, cell_data


def parse_out_steps(lines):
    """从 CP2K ``.out`` 计算输出中抓取周期性晶格参数。"""
    steps = []
    cell_data = []
    curr_step = None
    for i, line in enumerate(lines):
        line_str = line.strip()
        if 'Step number' in line_str and ('MD|' in line_str or 'OPT|' in line_str):
            try:
                curr_step = int(line_str.split()[-1])
            except ValueError:
                pass
        elif 'CELL| Vector a [Angstrom]:' in line_str and curr_step is not None:
            try:
                va = [float(x) for x in lines[i].split()[-3:]]
                vb = [float(x) for x in lines[i + 1].split()[-3:]]
                vc = [float(x) for x in lines[i + 2].split()[-3:]]
                steps.append(curr_step)
                cell_data.append(np.array([va, vb, vc], dtype=np.float64))
                curr_step = None
            except (ValueError, IndexError):
                pass
    return steps, cell_data
