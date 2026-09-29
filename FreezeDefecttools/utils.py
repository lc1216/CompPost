import os
import re
import numpy as np

class FreezeDefectParser:
    """晶体结构读写、空间群识别与缺陷操作底层工具"""

    @staticmethod
    def parsePOSCARFull(lines):
        """标准 POSCAR 解析器"""
        lines = [l.strip() for l in lines if l.strip()]
        scale = float(lines[1])
        lattice = np.array([[float(x) for x in lines[i].split()[:3]] for i in range(2, 5)]) * scale
        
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
            'elements': symbols,
            'counts': counts,
            'coords': cart_coords
        }

    @staticmethod
    def universal_read_structure(filepath):
        """通用结构读取 (支持 CIF / POSCAR / CONTCAR)"""
        try:
            from pymatgen.core import Structure
            struct = Structure.from_file(filepath)
            cell = struct.lattice.matrix
            elements = np.array([str(site.specie.symbol) for site in struct])
            coords = struct.cart_coords
            return cell, elements, coords
        except Exception:
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = [l.strip('\n') for l in f.readlines()]
            pdata = FreezeDefectParser.parsePOSCARFull(lines)
            return pdata['lattice'], np.array(pdata['symbols']), pdata['coords']

    @staticmethod
    def get_spacegroup_info(lattice, symbols, coords):
        """基于 Spglib 或 Pymatgen 获取国际空间群编号与符号"""
        try:
            import spglib
            inv_cell = np.linalg.inv(lattice)
            frac_coords = (coords @ inv_cell) % 1.0
            unique_syms = list(dict.fromkeys(symbols))
            numbers = [unique_syms.index(s) + 1 for s in symbols]
            cell_tuple = (lattice, frac_coords, numbers)
            dataset = spglib.get_symmetry_dataset(cell_tuple, symprec=1e-3)
            if dataset:
                return f"{dataset['international']} (#{dataset['number']})"
        except Exception:
            pass
        return "P1 (#1) [Default/Custom]"

    @staticmethod
    def findCoordStart(lines):
        """寻找 POSCAR 坐标块起始行号"""
        for i, line in enumerate(lines):
            l = line.strip().lower()
            if l.startswith('direct') or l.startswith('cartesian'):
                return i + 2, l.startswith('direct')
        return 9, False