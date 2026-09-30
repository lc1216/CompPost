from PyQt6.QtCore import QThread, pyqtSignal
from Chgcartools.core import ChgcarParser

class ChgcarLoadWorker(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, mode, paths):
        super().__init__()
        self.mode = mode      # "single" 或 "diff"
        self.paths = paths    # 单文件路径或 {"ab": ..., "a": ..., "b": ...}

    def run(self):
        try:
            if self.mode == "single":
                self.progress.emit("Loading and parsing file...")
                struct, total, diff, is_locpot = ChgcarParser.parse_chgcar_file(self.paths)
                res = {
                    'mode': 'single',
                    'structure': struct,
                    'total_grid': total,
                    'diff_grid': diff,
                    'is_locpot': is_locpot
                }
            else:
                self.progress.emit("Loading complex structure AB...")
                struct_ab, total_ab, _, _ = ChgcarParser.parse_chgcar_file(self.paths['ab'])
                self.progress.emit("Loading isolated component A...")
                _, total_a, _, _ = ChgcarParser.parse_chgcar_file(self.paths['a'])
                self.progress.emit("Loading isolated component B...")
                _, total_b, _, _ = ChgcarParser.parse_chgcar_file(self.paths['b'])
                
                self.progress.emit("Computing 3D difference grid (AB - A - B)...")
                diff_grid = ChgcarParser.compute_charge_difference(total_ab, total_a, total_b)
                res = {
                    'mode': 'diff',
                    'structure': struct_ab,
                    'total_grid': diff_grid,
                    'diff_grid': None,
                    'is_locpot': False
                }
            self.finished.emit(res)
        except Exception as e:
            self.error.emit(str(e))