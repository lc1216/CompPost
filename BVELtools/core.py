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
    def normalize_valence(text):
        """Normalize an oxidation-state token to BVEL format (e.g. ``+2``)."""
        s = str(text).strip()
        if not re.fullmatch(r'[+-]?\d+', s):
            raise ValueError(f"Invalid oxidation state: {text!r} (expected e.g. '+1' or '-2').")
        if s[0] not in '+-':
            s = '+' + s
        return s

    @staticmethod
    def _parse_text_lines(lines):
        """Text fallback parser for CFL-like files.

        Returns ``(valences, cell_lengths, angles, cell_found)``.  Cell lengths
        are reported as *not found* instead of silently using 10 Å defaults.
        """
        valences = {}
        cell_lengths = [10.0, 10.0, 10.0]
        angles = [90.0, 90.0, 90.0]
        cell_found = False

        for line in lines:
            line_str = line.strip()
            low = line_str.lower()
            if low.startswith('cell ') or low.startswith('cell_parameters'):
                parts = line_str.split()
                if len(parts) >= 4:
                    try:
                        cell_lengths = [float(parts[1]), float(parts[2]), float(parts[3])]
                        cell_found = True
                    except ValueError:
                        pass
                if len(parts) >= 7:
                    try:
                        angles = [float(parts[4]), float(parts[5]), float(parts[6])]
                    except ValueError:
                        pass
            if low.startswith('atom '):
                parts = line_str.split()
                if len(parts) >= 3:
                    match = re.match(r'^([A-Za-z]+)(.*)$', parts[2])
                    if match:
                        elem = match.group(1)
                        exist_v = match.group(2).strip()
                        if elem and elem not in valences:
                            try:
                                valences[elem] = BVELParser.normalize_valence(exist_v)
                            except ValueError:
                                valences[elem] = DEFAULT_VALENCES.get(elem, '+1')

        if not valences:
            for line in lines:
                for token in re.findall(r'\b([A-Z][a-z]?)\b', line):
                    if token in DEFAULT_VALENCES and token not in valences:
                        valences[token] = DEFAULT_VALENCES[token]
        return valences, cell_lengths, angles, cell_found

    @staticmethod
    def parse_structure_details(filepath):
        """Parse structure file and report which parser and lattice info were used."""
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            lines = [l.strip('\n') for l in f.readlines()]

        try:
            from pymatgen.core import Structure
            struct = Structure.from_file(filepath)
            lat = struct.lattice
            cell_lengths = [float(lat.a), float(lat.b), float(lat.c)]
            angles = [float(lat.alpha), float(lat.beta), float(lat.gamma)]
            valences = {}
            unique_species = list(dict.fromkeys([site.specie.symbol for site in struct]))
            for sp in unique_species:
                valences[sp] = DEFAULT_VALENCES.get(sp, "+1")
            return {
                'lines': lines, 'valences': valences, 'cell_lengths': cell_lengths,
                'angles': angles, 'used_pymatgen': True, 'cell_found': True,
            }
        except Exception:
            pass

        valences, cell_lengths, angles, cell_found = BVELParser._parse_text_lines(lines)
        return {
            'lines': lines, 'valences': valences, 'cell_lengths': cell_lengths,
            'angles': angles, 'used_pymatgen': False, 'cell_found': cell_found,
        }

    @staticmethod
    def parse_structure(filepath):
        """Compatibility wrapper returning (lines, valences, cell_lengths, used_pymatgen)."""
        details = BVELParser.parse_structure_details(filepath)
        return (details['lines'], details['valences'], details['cell_lengths'],
                details['used_pymatgen'])

    @staticmethod
    def calculate_adaptive_mesh(cell_lengths, resolution=0.1):
        """Adaptive mesh from a/b/c lengths.  Assumes an (approximately) orthogonal cell."""
        a, b, c = cell_lengths
        nx = max(20, int(np.round(a / resolution)))
        ny = max(20, int(np.round(b / resolution)))
        nz = max(20, int(np.round(c / resolution)))
        return nx, ny, nz