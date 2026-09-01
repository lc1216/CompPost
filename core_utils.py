import numpy as np
import re
import os
from typing import List, Tuple, Dict, Any, Optional, Generator
from collections import defaultdict

class CV_Utils:
    """
    Core Utility Class with High-Performance Streaming I/O and ASE universal converters.
    """
    NUM_REGEX = r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?'

    @staticmethod
    def findCoordStart(lines: List[str]) -> Tuple[int, str]:
        if len(lines) < 8:
            return 0, 'Cartesian'
        for idx in range(6, min(11, len(lines))):
            line_clean = lines[idx].strip().lower()
            if not line_clean: continue
            if 'direct' in line_clean: return idx + 2, 'Direct'
            if 'cartesian' in line_clean: return idx + 2, 'Cartesian'
        
        line8 = lines[7].strip().lower() if len(lines) > 7 else ""
        if 'selective' in line8:
            line9 = lines[8].strip().lower() if len(lines) > 8 else ""
            if 'direct' in line9: return 10, 'Direct'
            return 10, 'Cartesian'
        elif 'direct' in line8: return 9, 'Direct'
        return 9, 'Cartesian'

    @staticmethod
    def parsePOSCARCoords(lines: List[str], coordStart: int) -> Tuple[List[str], np.ndarray, List[int], List[str]]:
        idx_start = coordStart - 1
        elements = [e for e in lines[5].strip().split() if e]
        counts = [int(c) for c in lines[6].strip().split() if c]
        totalAtoms = sum(counts)
        symbols = []
        for e, c in zip(elements, counts):
            symbols.extend([e] * c)
            
        coords = np.zeros((totalAtoms, 3))
        for i in range(totalAtoms):
            if idx_start + i >= len(lines): break
            line = lines[idx_start + i].strip()
            nums = re.findall(CV_Utils.NUM_REGEX, line)
            if len(nums) >= 3:
                coords[i, :] = [float(n) for n in nums[:3]]
        return symbols, coords, counts, elements

    @staticmethod
    def parsePOSCARFull(lines: List[str]) -> Dict[str, Any]:
        poscarData = {}
        poscarData['scale'] = float(lines[1].strip())
        A = [float(x) for x in lines[2].split() if x]
        B = [float(x) for x in lines[3].split() if x]
        C = [float(x) for x in lines[4].split() if x]
        lattice = np.array([A, B, C]) * poscarData['scale']
        poscarData['lattice'] = lattice
        
        elements = [e for e in lines[5].strip().split() if e]
        counts = [int(c) for c in lines[6].strip().split() if c]
        poscarData['elements'] = elements
        poscarData['counts'] = counts
        
        coordStart, coordType = CV_Utils.findCoordStart(lines)
        poscarData['coordType'] = coordType
        symbols, coords, _, _ = CV_Utils.parsePOSCARCoords(lines, coordStart)
        
        if coordType.lower() == 'direct':
            coords = np.dot(coords, lattice)
            poscarData['coordType'] = 'Cartesian'
            
        poscarData['symbols'] = symbols
        poscarData['coords'] = coords
        return poscarData

    @staticmethod
    def parseXYZSteps(lines: List[str]) -> Tuple[List[int], List[int]]:
        headers, steps = [], []
        nLines = len(lines)
        for i, line in enumerate(lines):
            line_str = line.strip()
            if 'E =' in line_str or 'i =' in line_str or 'STEP' in line_str.upper():
                if i == 0: continue
                n_atoms = None
                for back in range(1, 3):
                    if i - back >= 0 and lines[i - back].strip().isdigit():
                        n_atoms = int(lines[i - back].strip())
                        break
                if n_atoms is not None and n_atoms > 0:
                    headers.append(i + 1)
                    tok = re.search(r'(?:i\s*=\s*|step\s*[:=]?\s*)(\d+)', line_str, re.IGNORECASE)
                    steps.append(int(tok.group(1)) if tok else len(headers))
        return headers, steps

    # 🛠️ 关键修正：精确提取 CP2K .cell 文件中的 Ax..Cz 九个分量，严防 Volume 混入
    @staticmethod
    def parseCELLSteps(lines: List[str]) -> Tuple[List[int], List[np.ndarray]]:
        steps = []
        cellData = []
        for line in lines:
            line_str = line.strip()
            if not line_str or line_str.startswith('#'):
                continue
            parts = line_str.split()
            nums = []
            for p in parts:
                try:
                    nums.append(float(p))
                except ValueError:
                    pass
            
            # CP2K .cell 标准格式: [Step, Time(fs), Ax, Ay, Az, Bx, By, Bz, Cx, Cy, Cz, (Volume)]
            if len(nums) >= 11:
                step_val = int(nums[0])
                A = nums[2:5]
                B = nums[5:8]
                C = nums[8:11]
                steps.append(step_val)
                cellData.append(np.array([A, B, C], dtype=np.float64))
            elif len(nums) == 10:  # 无 Time 列: [Step, Ax, Ay, Az, Bx, By, Bz, Cx, Cy, Cz]
                step_val = int(nums[0])
                A = nums[1:4]
                B = nums[4:7]
                C = nums[7:10]
                steps.append(step_val)
                cellData.append(np.array([A, B, C], dtype=np.float64))
            elif len(nums) == 9:   # 纯 3x3 矩阵
                steps.append(len(steps) + 1)
                cellData.append(np.array(nums, dtype=np.float64).reshape((3, 3)))
        return steps, cellData

    @staticmethod
    def parseOUTSteps(lines: List[str]) -> Tuple[List[int], List[np.ndarray]]:
        steps = []
        cellData = []
        currentStep = 0
        i = 0
        nLines = len(lines)
        while i < nLines:
            line = lines[i].strip()
            if '| step number' in line.lower() or 'step number' in line.lower():
                toks = re.search(r'step number\s*[:=]?\s*(\d+)', line, re.IGNORECASE)
                if toks:
                    currentStep = int(toks.group(1))
            
            if 'cell| vector a' in line.lower() or 'vector a [angstrom]' in line.lower():
                numsA = [float(x) for x in re.findall(CV_Utils.NUM_REGEX, line)]
                numsB, numsC = [], []
                for j in range(1, 6):
                    if i + j >= nLines: break
                    lNext = lines[i+j].strip()
                    if 'cell| vector b' in lNext.lower() or 'vector b [angstrom]' in lNext.lower():
                        numsB = [float(x) for x in re.findall(CV_Utils.NUM_REGEX, lNext)]
                    elif 'cell| vector c' in lNext.lower() or 'vector c [angstrom]' in lNext.lower():
                        numsC = [float(x) for x in re.findall(CV_Utils.NUM_REGEX, lNext)]
                if len(numsA) >= 3 and len(numsB) >= 3 and len(numsC) >= 3:
                    steps.append(currentStep)
                    cellData.append(np.array([numsA[-3:], numsB[-3:], numsC[-3:]], dtype=np.float64))
                i += 2
            i += 1
        return steps, cellData

    @staticmethod
    def buildPOSCARfromXYZandCELL(xyzBlock: List[str], cellMat: np.ndarray) -> List[str]:
        try:
            N = int(xyzBlock[0].strip())
            grouped_data = defaultdict(list)
            for i in range(N):
                pts = xyzBlock[i+2].strip().split()
                sym = pts[0]
                coord = [float(pts[1]), float(pts[2]), float(pts[3])]
                grouped_data[sym].append(coord)
                    
            poscar = ['Generated from CP2K trajectory', '1.0000000000']
            for i in range(3):
                poscar.append(f"  {cellMat[i,0]:16.10f} {cellMat[i,1]:16.10f} {cellMat[i,2]:16.10f}")
                
            elements = list(grouped_data.keys())
            counts = [len(grouped_data[sym]) for sym in elements]
            poscar.append("  " + "  ".join(elements))
            poscar.append("  " + "  ".join([str(c) for c in counts]))
            poscar.append("Cartesian")
            for sym in elements:
                for coord in grouped_data[sym]:
                    poscar.append(f"  {coord[0]:16.8f}  {coord[1]:16.8f}  {coord[2]:16.8f}")
            return poscar
        except Exception:
            return []

    @staticmethod
    def universal_read_structure(filepath: str):
        try:
            import ase.io
            atoms = ase.io.read(filepath)
            cell = atoms.cell[:]
            symbols = np.array(atoms.get_chemical_symbols())
            positions = atoms.get_positions()
            return cell, symbols, positions
        except Exception as e:
            raise ValueError(f"Universal Reader failed to load {os.path.basename(filepath)}: {e}")

    @staticmethod
    def get_spacegroup_info(cell: np.ndarray, symbols: List[str], coords_cart: np.ndarray, symprec: float = 1e-3) -> str:
        try:
            import spglib
            inv_cell = np.linalg.inv(cell)
            scaled_positions = coords_cart @ inv_cell
            unique_syms = list(dict.fromkeys(symbols))
            numbers = [unique_syms.index(s) + 1 for s in symbols]
            
            lattice_tuple = (cell, scaled_positions, numbers)
            dataset = spglib.get_symmetry_dataset(lattice_tuple, symprec=symprec)
            if dataset:
                return f"{dataset['international']} (No. {dataset['number']}) | Hall: {dataset['hall_symbol']}"
            return "P1 (No. 1)"
        except ImportError:
            return "spglib not installed"
        except Exception as e:
            return f"Symmetry Parse Error: {e}"