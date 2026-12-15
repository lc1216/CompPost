import numpy as np

from comppost_core.io import parse_cell_steps, parse_out_steps, parse_xyz_steps


class TrajParser:
    """轨迹与结构底层数据解析工具。

    ``parseXYZSteps`` / ``parseCELLSteps`` / ``parseOUTSteps`` 委托给
    :mod:`comppost_core.io` 的共享实现（唯一来源），其余结构级解析保留在本工具。
    """

    @staticmethod
    def parseXYZSteps(lines):
        return parse_xyz_steps(lines)

    @staticmethod
    def parseCELLSteps(lines):
        return parse_cell_steps(lines)

    @staticmethod
    def parseOUTSteps(lines):
        return parse_out_steps(lines)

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