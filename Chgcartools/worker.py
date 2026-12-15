from comppost_core.worker import ComputeWorker
from Chgcartools.core import ChgcarParser


class ChgcarLoadWorker(ComputeWorker):

    result_contract = "Chgcar"

    def __init__(self, mode, paths):
        super().__init__()
        self.mode = mode      # "single" 或 "diff"
        self.paths = paths    # 单文件路径或 {"ab": ..., "a": ..., "b": ...}

    def run(self):
        try:
            if self.mode == "single":
                if self.isInterruptionRequested():
                    return
                self.progress.emit("Loading and parsing file...")
                struct, total, diff, is_locpot = ChgcarParser.parse_chgcar_file(self.paths)
                res = {
                    'mode': 'single',
                    'structure': struct,
                    'total_grid': total,
                    'diff_grid': diff,
                    'is_locpot': is_locpot,
                    'diff_diagnostics': None,
                }
            else:
                if self.isInterruptionRequested():
                    return
                self.progress.emit("Loading complex structure AB...")
                struct_ab, total_ab, _, _ = ChgcarParser.parse_chgcar_file(self.paths['ab'])
                if self.isInterruptionRequested():
                    return
                self.progress.emit("Loading isolated component A...")
                struct_a, total_a, _, _ = ChgcarParser.parse_chgcar_file(self.paths['a'])
                if self.isInterruptionRequested():
                    return
                self.progress.emit("Loading isolated component B...")
                struct_b, total_b, _, _ = ChgcarParser.parse_chgcar_file(self.paths['b'])

                # 差分前校验：晶格、原子数、原子顺序必须一致，否则 Δρ 无物理意义
                ChgcarParser.validate_difference_structures(struct_ab, struct_a, struct_b)

                self.progress.emit("Computing 3D difference grid (AB - A - B)...")
                diff_grid = ChgcarParser.compute_charge_difference(total_ab, total_a, total_b)
                diagnostics = ChgcarParser.charge_difference_diagnostics(
                    total_ab, total_a, total_b, diff_grid)
                res = {
                    'mode': 'diff',
                    'structure': struct_ab,
                    'total_grid': diff_grid,
                    'diff_grid': None,
                    'is_locpot': False,
                    'diff_diagnostics': diagnostics,
                }
            self.publish_result(res)
        except Exception as e:
            self.error.emit(str(e))