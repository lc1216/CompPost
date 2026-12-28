"""PDOS main-window export action. Extracted from PDOStools/view.py."""
import os
import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QComboBox, QDoubleSpinBox, QFileDialog, 
                             QMessageBox, QCheckBox, QGroupBox, QGridLayout, 
                             QScrollArea, QTabWidget)
from PyQt6.QtCore import Qt

import matplotlib
matplotlib.use('qtagg') 
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from PDOStools.core import (THEMES, ORBITAL_GROUPS, scan_and_parse_dat_folder, 
                            calc_band_moments, detect_band_gap, parse_cohpcar_lobster)
from PDOStools.worker import COHPWorker, PDOSFolderWorker


class PDOSExportsMixin:
    def export_origin_data(self):
        """导出对齐的多列 Origin 数据矩阵 (包含 PDOS 与 COHP)"""
        active_chart = self.drop_active_chart.currentText()
        if "2. Crystal Orbital" in active_chart and self.cohp_data is not None:
            fname, _ = QFileDialog.getSaveFileName(self, "Export COHP Origin Data", "COHP_Matrix_Data.txt", "Text Files (*.txt);;Data Files (*.dat)")
            if not fname: return
            e_shift = self.spin_fermi.value() if self.chk_fermi.isChecked() else 0.0
            e_axis = self.cohp_data['energies'] - e_shift
            sel_b = self.drop_cohp_bond.currentText()
            b_info = self.cohp_data['data'][sel_b]
            
            headers = ["Energy(eV)"]
            cols = [e_axis]
            if self.cohp_data['is_spin']:
                headers.extend(["-COHP_UP", "-COHP_DW", "ICOHP_UP", "ICOHP_DW"])
                cols.extend([-b_info['cohp_up'], -b_info['cohp_dw'], b_info['icohp_up'], b_info['icohp_dw']])
            else:
                headers.extend(["-COHP_Total", "ICOHP_Total"])
                cols.extend([-b_info['cohp_tot'], b_info['icohp_tot']])
            
            mat = np.column_stack(cols)
            with open(fname, 'w', encoding='utf-8') as f:
                f.write(f"# LOBSTER COHP Data for: {sel_b}\n# " + "\t".join(headers) + "\n")
                np.savetxt(f, mat, fmt='%.6e', delimiter='\t')
            QMessageBox.information(self, "Success", "COHP data exported successfully!")
            return

        if self.plot_data is None: return
        fname, _ = QFileDialog.getSaveFileName(self, "Export Origin Data", "PDOS_Matrix_Data.txt", "Text Files (*.txt);;Data Files (*.dat)")
        if not fname: return

        e_shift = self.spin_fermi.value() if self.chk_fermi.isChecked() else 0.0
        e_axis = self.plot_data['E_common'] - e_shift

        headers = ["Energy(eV)", "Total_UP", "Total_DW"]
        cols = [e_axis, self.plot_data['GlobalTotal']['UP_interp']['tot'], -self.plot_data['GlobalTotal']['DW_interp']['tot']]

        for i, el in enumerate(self.plot_data['Names']):
            orb = self.plot_data['Orbitals'][i]
            headers.extend([f"{el}_tot_UP", f"{el}_tot_DW"])
            cols.append(orb['UP_interp']['tot'])
            cols.append(-orb['DW_interp']['tot'])
            for sub in ['s', 'p', 'd']:
                if sub in orb['UP_interp']:
                    headers.extend([f"{el}_{sub}_UP", f"{el}_{sub}_DW"])
                    cols.append(orb['UP_interp'][sub])
                    cols.append(-orb['DW_interp'][sub])

        mat = np.column_stack(cols)
        with open(fname, 'w', encoding='utf-8') as f:
            f.write("# " + "\t".join(headers) + "\n")
            np.savetxt(f, mat, fmt='%.6f', delimiter='\t')
        QMessageBox.information(self, "Success", f"Origin matrix data exported ({mat.shape[1]} columns) successfully!")
