import os
import re
import numpy as np

# 🌟 内置常见元素默认典型氧化态知识库
DEFAULT_VALENCES = {
    'Li': '+1', 'Na': '+1', 'K': '+1', 'Rb': '+1', 'Cs': '+1',
    'Be': '+2', 'Mg': '+2', 'Ca': '+2', 'Sr': '+2', 'Ba': '+2',
    'Sc': '+3', 'Y': '+3', 'La': '+3', 'Al': '+3', 'Ga': '+3', 'In': '+3',
    'Ti': '+4', 'Zr': '+4', 'Hf': '+4', 'V': '+5', 'Nb': '+5', 'Ta': '+5',
    'Cr': '+3', 'Mo': '+6', 'W': '+6', 'Mn': '+2', 'Fe': '+3', 'Co': '+2',
    'Ni': '+2', 'Cu': '+2', 'Ag': '+1', 'Zn': '+2', 'Cd': '+2',
    'B': '+3', 'Si': '+4', 'Ge': '+4', 'Sn': '+4', 'Pb': '+2',
    'P': '+5', 'As': '+5', 'Sb': '+5', 'Bi': '+3',
    'O': '-2', 'S': '-2', 'Se': '-2', 'Te': '-2',
    'F': '-1', 'Cl': '-1', 'Br': '-1', 'I': '-1', 'N': '-3'
}

class BVELParser:
    """晶格参数提取与 CFL/CIF 混合解析器"""

    @staticmethod
    def parse_structure(filepath):
        """解析结构文件，提取元素、晶格参数、原子坐标与初始价态"""
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            lines = [l.strip('\n') for l in f.readlines()]

        ext = os.path.splitext(filepath)[1].lower()
        valences = {}
        detected_atoms = []
        cell_lengths = [10.0, 10.0, 10.0]

        # 尝试通过 pymatgen 进行精确高阶晶体学提取
        try:
            from pymatgen.core import Structure
            struct = Structure.from_file(filepath)
            cell_lengths = [struct.lattice.a, struct.lattice.b, struct.lattice.c]
            unique_species = list(dict.fromkeys([site.specie.symbol for site in struct]))
            for sp in unique_species:
                valences[sp] = DEFAULT_VALENCES.get(sp, "+1")
            return lines, valences, cell_lengths, True
        except Exception:
            pass

        # 降级兼容：纯文本正则提取
        for line in lines:
            line_str = line.strip()
            # 匹配 CFL 中的 Cell 参数行
            if line_str.lower().startswith('cell ') or line_str.lower().startswith('cell_parameters'):
                parts = line_str.split()
                if len(parts) >= 4:
                    try:
                        cell_lengths = [float(parts[1]), float(parts[2]), float(parts[3])]
                    except ValueError:
                        pass

            # 匹配 Atom 行
            if line_str.lower().startswith('atom '):
                parts = line_str.split()
                if len(parts) >= 3:
                    m = re.match(r'^([A-Za-z]+)(.*)$', parts[2])
                    if m:
                        elem = m.group(1)
                        exist_v = m.group(2)
                        detected_atoms.append(elem)
                        if elem not in valences:
                            valences[elem] = exist_v if exist_v else DEFAULT_VALENCES.get(elem, "+1")

        if not valences:
            # 扫描通用化学符号
            for line in lines:
                tokens = re.findall(r'\b([A-Z][a-z]?)\b', line)
                for t in tokens:
                    if t in DEFAULT_VALENCES and t not in valences:
                        valences[t] = DEFAULT_VALENCES[t]

        return lines, valences, cell_lengths, False

    @staticmethod
    def calculate_adaptive_mesh(cell_lengths, resolution=0.1):
        """根据期望的分辨率（默认 0.1 Å）自适应计算三轴网格尺寸"""
        a, b, c = cell_lengths
        nx = max(20, int(np.round(a / resolution)))
        ny = max(20, int(np.round(b / resolution)))
        nz = max(20, int(np.round(c / resolution)))
        return nx, ny, nz