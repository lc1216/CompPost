import os
import re
import numpy as np

class TrajParser:
    """轨迹与结构底层数据解析工具"""

    @staticmethod
    def parseXYZSteps(lines):
        """解析 XYZ 轨迹帧注释与步数"""
        headers, steps = [], []
        i, n_lines, step_counter = 0, len(lines), 0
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
                    match = re.search(r'(?:i|step|frame)\s*[:=]?\s*(\d+)', comment_line, re.IGNORECASE)
                    step_val = int(match.group(1)) if match else step_counter
                    headers.append(comment_idx + 1)
                    steps.append(step_val)
                    step_counter += 1
                    i = comment_idx + 1 + num_atoms
                    continue
            i += 1
        return headers, steps

    @staticmethod
    def parseCELLSteps(lines):
        """解析 .cell 晶格文件"""
        steps, cell_data = [], []
        for line in lines:
            line_str = line.strip()
            if not line_str or line_str.startswith('#'): continue
            parts = line_str.split()
            if len(parts) >= 11:
                try:
                    step = int(float(parts[0]))
                    ax, ay, az = float(parts[2]), float(parts[3]), float(parts[4])
                    bx, by, bz = float(parts[5]), float(parts[6]), float(parts[7])
                    cx, cy, cz = float(parts[8]), float(parts[9]), float(parts[10])
                    steps.append(step)
                    cell_data.append(np.array([[ax, ay, az], [bx, by, bz], [cx, cy, cz]], dtype=np.float64))
                except ValueError:
                    continue
        return steps, cell_data

    @staticmethod
    def parseOUTSteps(lines):
        """从 CP2K .out 中抓取晶格向量"""
        steps, cell_data = [], []
        curr_step = None
        for i, line in enumerate(lines):
            line_str = line.strip()
            if 'Step number' in line_str and ('MD|' in line_str or 'OPT|' in line_str):
                try: curr_step = int(line_str.split()[-1])
                except ValueError: pass
            elif 'CELL| Vector a [Angstrom]:' in line_str and curr_step is not None:
                try:
                    va = [float(x) for x in lines[i].split()[-3:]]
                    vb = [float(x) for x in lines[i+1].split()[-3:]]
                    vc = [float(x) for x in lines[i+2].split()[-3:]]
                    steps.append(curr_step)
                    cell_data.append(np.array([va, vb, vc], dtype=np.float64))
                    curr_step = None
                except Exception: pass
        return steps, cell_data

    @staticmethod
    def buildPOSCARfromXYZandCELL(xyz_frame_lines, cell_matrix):
        """将某一帧 XYZ 坐标与该帧晶格矩阵组装为 VASP POSCAR 格式行列表"""
        num_atoms = int(xyz_frame_lines[0].strip())
        comment = xyz_frame_lines[1].strip()
        atom_lines = xyz_frame_lines[2 : 2 + num_atoms]
        
        symbols = [l.split()[0] for l in atom_lines]
        coords = np.array([[float(p) for p in l.split()[1:4]] for l in atom_lines])

        unique_syms, counts = [], []
        for s in symbols:
            if not unique_syms or s != unique_syms[-1]:
                unique_syms.append(s)
                counts.append(1)
            else:
                counts[-1] += 1

        inv_cell = np.linalg.inv(cell_matrix)
        frac = (coords @ inv_cell) % 1.0

        poscar_lines = [
            f"Generated from XYZ Frame | {comment}",
            "1.0"
        ]
        for vec in cell_matrix:
            poscar_lines.append(f"  {vec[0]:16.10f}  {vec[1]:16.10f}  {vec[2]:16.10f}")
        poscar_lines.append("  " + "  ".join(unique_syms))
        poscar_lines.append("  " + "  ".join(map(str, counts)))
        poscar_lines.append("Direct")
        for f in frac:
            poscar_lines.append(f"  {f[0]:16.10f}  {f[1]:16.10f}  {f[2]:16.10f}")
        return poscar_lines

    @staticmethod
    def parsePOSCARFull(lines):
        """解析 POSCAR 字符串列表"""
        lines = [l.strip() for l in lines if l.strip()]
        scale = float(lines[1])
        lattice = np.array([[float(x) for x in lines[i].split()] for i in range(2, 5)]) * scale
        
        parts_sym = lines[5].split()
        if parts_sym[0].isdigit():
            counts = [int(x) for x in parts_sym]
            symbols = [f"Elem{i+1}" for i in range(len(counts))]
            curr_idx = 6
        else:
            symbols = parts_sym
            counts = [int(x) for x in lines[6].split()]
            curr_idx = 7
            
        full_symbols = []
        for sym, cnt in zip(symbols, counts):
            full_symbols.extend([sym] * cnt)

        mode_line = lines[curr_idx].lower()
        if mode_line.startswith('s'):  # Selective dynamics
            curr_idx += 1
            mode_line = lines[curr_idx].lower()

        is_direct = mode_line.startswith('d')
        curr_idx += 1

        coords_raw = []
        for i in range(len(full_symbols)):
            coords_raw.append([float(x) for x in lines[curr_idx + i].split()[:3]])
        coords_raw = np.array(coords_raw)

        if is_direct:
            cart_coords = (coords_raw % 1.0) @ lattice
        else:
            cart_coords = coords_raw

        return {
            'lattice': lattice,
            'symbols': full_symbols,
            'coords': cart_coords
        }

    @staticmethod
    def universal_read_structure(filepath):
        """通用结构读取 (支持 VASP POSCAR/CONTCAR 及 CIF 等)"""
        try:
            from pymatgen.core import Structure
            struct = Structure.from_file(filepath)
            cell = struct.lattice.matrix
            elements = np.array([str(site.specie.symbol) for site in struct])
            coords = struct.cart_coords
            return cell, elements, coords
        except Exception:
            # 降级备选方式：原生解析 POSCAR
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = [l.strip('\n') for l in f.readlines()]
            pdata = TrajParser.parsePOSCARFull(lines)
            return pdata['lattice'], np.array(pdata['symbols']), pdata['coords']