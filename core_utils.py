import numpy as np
import re
from typing import List, Tuple, Dict, Any, Optional
from collections import defaultdict

class CV_Utils:
    """
    Core Utility Class for VASP and CP2K format conversion and parsing.
    Strictly decoupled from any GUI libraries.
    """
    # 统一定义健壮的科学计数法正则表达式，防止漏扫无小数点的数值
    NUM_REGEX = r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?'

    @staticmethod
    def findCoordStart(lines: List[str]) -> Tuple[int, str]:
        """定位 POSCAR 中坐标数据的起始行和坐标类型 (Direct/Cartesian)"""
        coordStart = 0
        coordType = 'Cartesian'
        if len(lines) < 8:
            return coordStart, coordType
        
        line8 = lines[7].strip().lower()
        if 'selective' in line8:
            if len(lines) >= 9:
                line9 = lines[8].strip().lower()
                if 'direct' in line9: coordType = 'Direct'
                elif 'cartesian' in line9: coordType = 'Cartesian'
                coordStart = 10
            else:
                coordStart = 9
        elif 'direct' in line8:
            coordType = 'Direct'
            coordStart = 9
        elif 'cartesian' in line8:
            coordType = 'Cartesian'
            coordStart = 9
        else:
            coordStart = 8
            
        return coordStart, coordType

    @staticmethod
    def parsePOSCARCoords(lines: List[str], coordStart: int) -> Tuple[List[str], np.ndarray, List[int], List[str]]:
        """解析 POSCAR 的原子坐标，返回符号列表、坐标矩阵、元素计数和元素种类"""
        idx_start = coordStart - 1
        elements = [e for e in lines[5].strip().split() if e]
        counts = [int(c) for c in lines[6].strip().split() if c]
        
        totalAtoms = sum(counts)
        symbols = []
        for e, c in zip(elements, counts):
            symbols.extend([e] * c)
            
        coords = np.zeros((totalAtoms, 3))
        for i in range(totalAtoms):
            line = lines[idx_start + i].strip()
            nums = re.findall(CV_Utils.NUM_REGEX, line)
            if len(nums) >= 3:
                coords[i, :] = [float(n) for n in nums[:3]]
                
        return symbols, coords, counts, elements

    @staticmethod
    def parsePOSCARFull(lines: List[str]) -> Dict[str, Any]:
        """完整解析 POSCAR，自动处理分数坐标向笛卡尔坐标的转化"""
        poscarData = {}
        poscarData['scale'] = float(lines[1].strip())
        
        A = [float(x) for x in lines[2].split() if x]
        B = [float(x) for x in lines[3].split() if x]
        C = [float(x) for x in lines[4].split() if x]
        lattice = np.array([A, B, C]) * poscarData['scale']
        poscarData['lattice'] = lattice
        
        elements = [e for e in lines[5].strip().split() if e]
        poscarData['elements'] = elements
        
        counts = [int(c) for c in lines[6].strip().split() if c]
        poscarData['counts'] = counts
        
        coordStart, coordType = CV_Utils.findCoordStart(lines)
        poscarData['coordType'] = coordType
        
        symbols, coords, _, _ = CV_Utils.parsePOSCARCoords(lines, coordStart)
        
        # [优化] 如果是分数坐标(Direct)，主动转换为笛卡尔坐标(Cartesian)
        if coordType.lower() == 'direct':
            coords = np.dot(coords, lattice)
            poscarData['coordType'] = 'Cartesian'
            
        poscarData['symbols'] = symbols
        poscarData['coords'] = coords
        
        return poscarData

    @staticmethod
    def parseXYZSteps(lines: List[str]) -> Tuple[List[int], List[int]]:
        """提取 CP2K XYZ 轨迹的头部索引和步数"""
        headers = []
        steps = []
        nLines = len(lines)
        
        for i, line in enumerate(lines):
            if 'E =' in line or 'i =' in line:
                if i == 0: continue
                try:
                    num = int(lines[i-1].strip())
                    if num <= 0 or i + num > nLines: continue
                    
                    headers.append(i + 1) 
                    tok = re.search(r'i\s*=\s*(\d+)', line)
                    if tok:
                        steps.append(int(tok.group(1)))
                    else:
                        steps.append(len(headers))
                except ValueError:
                    continue
        return headers, steps

    @staticmethod
    def parseCELLSteps(lines: List[str]) -> Tuple[List[int], List[np.ndarray]]:
        """提取 CP2K .cell 文件的晶胞信息"""
        steps = []
        cellData = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 11:
                steps.append(int(parts[0]))
                A = [float(parts[2]), float(parts[3]), float(parts[4])]
                B = [float(parts[5]), float(parts[6]), float(parts[7])]
                C = [float(parts[8]), float(parts[9]), float(parts[10])]
                cellData.append(np.array([A, B, C]))
        return steps, cellData

    @staticmethod
    def parseOUTSteps(lines: List[str]) -> Tuple[List[int], List[np.ndarray]]:
        """提取 CP2K .out 文件中的晶胞演化信息"""
        steps = []
        cellData = []
        currentStep = 0
        i = 0
        nLines = len(lines)
        
        while i < nLines:
            line = lines[i].strip()
            if '| step number' in line.lower():
                toks = re.search(r'\|\s*Step number\s*(\d+)', line, re.IGNORECASE)
                if toks: currentStep = int(toks.group(1))
            
            if line.lower().startswith('cell| vector a'):
                numsA = [float(x) for x in re.findall(CV_Utils.NUM_REGEX, line)]
                numsB, numsC = [], []
                for j in range(1, 6):
                    if i + j >= nLines: break
                    lineNext = lines[i+j].strip()
                    if lineNext.lower().startswith('cell| vector b'):
                        numsB = [float(x) for x in re.findall(CV_Utils.NUM_REGEX, lineNext)]
                    elif lineNext.lower().startswith('cell| vector c'):
                        numsC = [float(x) for x in re.findall(CV_Utils.NUM_REGEX, lineNext)]
                        
                if len(numsA) >= 3 and len(numsB) >= 3 and len(numsC) >= 3:
                    steps.append(currentStep)
                    cellData.append(np.array([numsA[:3], numsB[:3], numsC[:3]]))
                i += 2
            i += 1
        return steps, cellData

    @staticmethod
    def buildPOSCARfromXYZandCELL(xyzBlock: List[str], cellMat: np.ndarray) -> List[str]:
        """
        [PRO 修复]: 强制根据元素对坐标进行分组排序，确保符合 VASP POSCAR 的连续区块要求
        """
        try:
            N = int(xyzBlock[0].strip())
            
            # 使用字典对元素坐标进行聚合归类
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
            
            # 按元素的连续区块写入坐标
            for sym in elements:
                for coord in grouped_data[sym]:
                    poscar.append(f"  {coord[0]:16.8f}  {coord[1]:16.8f}  {coord[2]:16.8f}")
                
            return poscar
        except Exception as e:
            print("Build POSCAR Error:", e)
            return []

    @staticmethod
    def mergePOSCAR2CP2K(inpLines: List[str], poscarLines: List[str]) -> Tuple[bool, str, List[str]]:
        """将 POSCAR 结构强行注入并替换 CP2K 的 .inp 模板"""
        success = False
        warnMsg = ""
        merged = []
        try:
            coordStart, coordType = CV_Utils.findCoordStart(poscarLines)
            if coordStart == 0: raise Exception('Cannot locate the starting line of POSCAR coordinates.')
            
            symbols, coords, _, _ = CV_Utils.parsePOSCARCoords(poscarLines, coordStart)
            if not symbols: raise Exception('Failed to parse POSCAR coordinates.')
            
            scale = float(poscarLines[1].strip())
            A = np.array([float(x) for x in poscarLines[2].split() if x]) * scale
            B = np.array([float(x) for x in poscarLines[3].split() if x]) * scale
            C = np.array([float(x) for x in poscarLines[4].split() if x]) * scale
            lattice = np.array([A, B, C])

            if coordType.lower() == 'direct':
                coords = np.dot(coords, lattice)

            cellBlock = [
                '    &CELL',
                f'      A    {A[0]:15.8f} {A[1]:15.8f} {A[2]:15.8f}',
                f'      B    {B[0]:15.8f} {B[1]:15.8f} {B[2]:15.8f}',
                f'      C    {C[0]:15.8f} {C[1]:15.8f} {C[2]:15.8f}',
                '      PERIODIC XYZ',
                '    &END CELL'
            ]

            coordBlock = ['    &COORD']
            for i, sym in enumerate(symbols):
                coordBlock.append(f'      {sym:<4s} {coords[i,0]:15.8f} {coords[i,1]:15.8f} {coords[i,2]:15.8f}')
            coordBlock.append('    &END COORD')

            existingKinds = []
            for line in inpLines:
                line_u = line.strip().upper()
                if line_u.startswith('&KIND '):
                    parts = line_u.split()
                    if len(parts) >= 2: existingKinds.append(parts[1])
            
            missingElems = list(set([sym.upper() for sym in set(symbols)]) - set(existingKinds))
            kindBlocks = []
            if missingElems:
                warnMsg = 'Missing KIND blocks have been automatically generated. Please manually verify the basis sets and potentials!'
                kindBlocks.append('    # == Automatically Generated KIND Blocks ==')
                for elem in missingElems:
                    kindBlocks.extend([
                        f'    &KIND {elem.capitalize()}',
                        f'      ELEMENT {elem.capitalize()}',
                        '      BASIS_SET DZVP-MOLOPT-SR-GTH-qX',
                        '      POTENTIAL GTH-PBE',
                        '    &END KIND'
                    ])

            skip = False
            in_subsys = False

            for line in inpLines:
                line_u = line.strip().upper()
                
                if line_u.startswith('&SUBSYS'):
                    in_subsys = True
                    merged.append(line)
                    continue
                elif line_u.startswith('&END SUBSYS'):
                    in_subsys = False
                    if kindBlocks: merged.extend(kindBlocks)
                    merged.append(line)
                    continue

                if in_subsys:
                    if line_u.startswith('&CELL'):
                        merged.extend(cellBlock)
                        skip = True
                    elif line_u.startswith('&END CELL') and skip:
                        skip = False
                    elif line_u.startswith('&COORD'):
                        merged.extend(coordBlock)
                        skip = True
                    elif line_u.startswith('&END COORD') and skip:
                        skip = False
                    elif not skip:
                        merged.append(line)
                else:
                    merged.append(line)
                    
            success = True
        except Exception as e:
            warnMsg = str(e)
            
        return success, warnMsg, merged