import os
import re
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox, QDialog)

from core_utils import CV_Utils
from aimd.dialogs import ExportDialog, SuperposeSetupDialog, OverlapFixDialog
from aimd.worker import AIMDCalcWorker
from aimd.plots import AIMDPlotter, HAS_SCIPY

try:
    from scipy.ndimage import gaussian_filter
except ImportError:
    pass

class Mod6_AIMD(QWidget):
    def __init__(self, tab_left: QWidget, tab_right: QWidget):
        super().__init__()
        self.raw_xyz, self.xyz_headers, self.xyz_steps = [], [], []
        self.raw_cell, self.cell_steps, self.cell_data = [], [], []
        self.out_steps, self.out_energies = [], []
        self.plot_data = {}
        self.last_mode = ''
        self.superpose_element = ''
        self.superpose_indices = 'all'
        self.superpose_smoothing = 0.2
        self.init_ui(tab_left, tab_right)

    # ====================================================
    # 【二、面板设计】主视窗网格及只读状态栏布局
    # ====================================================
    def init_ui(self, tab_left, tab_right):
        layout_left = QVBoxLayout(tab_left)
        gb_params = QGroupBox("Trajectory & Parameters")
        lay_l = QVBoxLayout()
        
        self.btn_xyz = QPushButton("📂 1. Load Trajectory (.xyz)")
        self.btn_xyz.clicked.connect(lambda: self.load_xyz())
        self.lbl_xyz = QLabel("Not Loaded")
        self.btn_cell = QPushButton("📂 2. Load Lattice (.cell/.out)")
        self.btn_cell.clicked.connect(lambda: self.load_cell())
        self.lbl_cell = QLabel("Not Loaded")
        self.btn_out = QPushButton("📂 3. Load Energy (.out)")
        self.btn_out.clicked.connect(lambda: self.load_out())
        self.lbl_out = QLabel("Not Loaded (Optional)")
        self.btn_fix = QPushButton("🛠️ Fix Restart Overlap")
        self.btn_fix.setObjectName("btnWarning")
        self.btn_fix.clicked.connect(self.open_overlap_fix)

        lay_grid1 = QGridLayout()
        lay_grid1.addWidget(QLabel("4. Target Element:"), 0, 0)
        self.cb_elem = QComboBox()
        self.cb_elem.addItem("- Wait -")
        lay_grid1.addWidget(self.cb_elem, 0, 1)
        lay_grid1.addWidget(QLabel("5. Time Step dt(fs):"), 1, 0)
        
        self.spin_dt = QDoubleSpinBox()
        self.spin_dt.setRange(0.001, 999999.0)
        self.spin_dt.setValue(1.0)
        lay_grid1.addWidget(self.spin_dt, 1, 1)
        
        lay_grid2 = QGridLayout()
        lay_grid2.addWidget(QLabel("6. Temp T(K):"), 0, 0)
        self.spin_T = QDoubleSpinBox()
        self.spin_T.setRange(0, 5000)
        self.spin_T.setValue(300)
        lay_grid2.addWidget(self.spin_T, 0, 1)
        lay_grid2.addWidget(QLabel("7. Start Frame:"), 1, 0)
        self.spin_start = QSpinBox()
        self.spin_start.setRange(1, 999999)
        self.spin_start.setValue(1)
        lay_grid2.addWidget(self.spin_start, 1, 1)
        lay_grid2.addWidget(QLabel("End (0=Last):"), 2, 0)
        self.spin_end = QSpinBox()
        self.spin_end.setRange(0, 999999)
        self.spin_end.setValue(0)
        lay_grid2.addWidget(self.spin_end, 2, 1)

        lay_l.addWidget(self.btn_xyz)
        lay_l.addWidget(self.lbl_xyz)
        lay_l.addWidget(self.btn_cell)
        lay_l.addWidget(self.lbl_cell)
        lay_l.addWidget(self.btn_out)
        lay_l.addWidget(self.lbl_out)
        lay_l.addWidget(self.btn_fix)
        lay_l.addLayout(lay_grid1)
        lay_l.addLayout(lay_grid2)

        self.cb_com = QComboBox()
        self.cb_com.addItems(['None', 'Fix Framework Drift', 'Fix All Atoms Drift'])
        self.cb_com.setCurrentText('Fix Framework Drift')
        lay_l.addWidget(QLabel("8. COM Drift Fix:"))
        lay_l.addWidget(self.cb_com)

        lay_l.addWidget(QLabel("9. Superimposed POSCAR / CHGCAR:"))
        lay_super_mode = QHBoxLayout()
        self.cb_super = QComboBox()
        self.cb_super.addItems(['Avg Framework + Target (POSCAR)', 'Avg Framework + Density (CHGCAR)', 'Target Only (POSCAR)'])
        self.btn_super_setup = QPushButton("⚙️ Setup")
        self.btn_super_setup.clicked.connect(self.open_superpose_setup)
        lay_super_mode.addWidget(self.cb_super, 3)
        lay_super_mode.addWidget(self.btn_super_setup, 1)
        lay_l.addLayout(lay_super_mode)

        self.btn_unified_generate = QPushButton("📥 Generate Dynamic Artifact")
        self.btn_unified_generate.setObjectName("btnPrimary")
        self.btn_unified_generate.clicked.connect(self.handle_unified_generation)
        lay_l.addWidget(self.btn_unified_generate)
        lay_l.addStretch()
        
        self.btn_calc = QPushButton("⚡ Run Dynamics Analysis")
        self.btn_calc.setObjectName("btnPrimary")
        self.btn_calc.clicked.connect(self._start_analysis)
        self.btn_export = QPushButton("💾 Export Chart Data")
        self.btn_export.setObjectName("btnSuccess")
        self.btn_export.clicked.connect(self.export_data)
        lay_l.addWidget(self.btn_calc)
        lay_l.addWidget(self.btn_export)
        gb_params.setLayout(lay_l)
        layout_left.addWidget(gb_params)

        # ================= 右侧数据可视化画布与指标只读面板 =================
        layout_right = QHBoxLayout(tab_right)
        gb_plots = QGroupBox("Visualization & Plots")
        lay_p_inner = QVBoxLayout()
        
        lay_layout_ctrl = QHBoxLayout()
        self.cb_view_layout = QComboBox()
        self.cb_view_layout.addItems(['Split View (Std + FEL/PCA)', 'Single View (FEL/PCA Only)'])
        self.cb_view_layout.currentIndexChanged.connect(self.toggle_plot_layout)
        lay_layout_ctrl.addWidget(QLabel("Plot Layout:"))
        lay_layout_ctrl.addWidget(self.cb_view_layout)
        lay_layout_ctrl.addStretch()
        lay_p_inner.addLayout(lay_layout_ctrl)
        
        self.fig_top = Figure(figsize=(5, 3), dpi=100)
        self.canvas_top = FigureCanvas(self.fig_top)
        self.ax_top = self.fig_top.add_subplot(111)
        
        self.fig_bot = Figure(figsize=(5, 3), dpi=100)
        self.canvas_bot = FigureCanvas(self.fig_bot)
        self.ax_bot = self.fig_bot.add_subplot(111)
        lay_p_inner.addWidget(self.canvas_top)
        
        lay_drop = QHBoxLayout()
        self.cb_plot1 = QComboBox()
        self.cb_plot1.addItems(['- Std Dynamics Plots -', 'Eq. RMSD', 'Eq. RMSF', 'Eq. Radius of Gyration (Rg)', 'Full RMSD', 'Full RMSF', 'Full Rg'])
        self.cb_plot2 = QComboBox()
        self.cb_plot2.addItems(['- FEL Landscapes -', '🎨 Eq. RMSD vs Energy', '🎨 Eq. Rg vs Energy', '🎨 Eq. RMSD vs Rg (Energy CMap)', '🎨 Full RMSD vs Energy', '🎨 Full Rg vs Energy', '🎨 Full RMSD vs Rg (Energy CMap)'])
        self.cb_plot3 = QComboBox()
        self.cb_plot3.addItems(['- PCA Landscapes -', '✨ Eq. PC1 vs Energy', '✨ Eq. PC2 vs Energy', '✨ Eq. PC1 vs PC2 (Energy CMap)', '✨ Full PC1 vs Energy', '✨ Full PC2 vs Energy', '✨ Full PC1 vs PC2 (Energy CMap)'])
        self.cb_style = QComboBox()
        self.cb_style.addItems(['Scatter (Density/Energy)', '2D Contour (FEL)', '3D Surface (FEL)', '3D Proj. Surface (FEL)', '3D Line Proj.', '1D Profile (FEL)'])

        for cb in [self.cb_plot1, self.cb_plot2, self.cb_plot3]:
            cb.currentIndexChanged.connect(lambda _, c=cb: self.switch_plot(c.currentText()))
            lay_drop.addWidget(cb)
        self.cb_style.currentIndexChanged.connect(lambda: self.switch_plot(self.last_mode))
        lay_drop.addWidget(self.cb_style)
        lay_p_inner.addLayout(lay_drop)
        lay_p_inner.addWidget(self.canvas_bot)
        gb_plots.setLayout(lay_p_inner)

        gb_data = QGroupBox("Physicochemical Metrics")
        lay_data = QVBoxLayout()
        labels = ['Diff. Coeff. D (cm\u00b2/s):', 'Viscosity \u03b7 (cP):', 'Motion Index \u03b1:', 'Avg B-factor (\u00c5\u00b2):', 'Avg Gyration Rg (\u00c5):']
        self.metric_edits = {}
        
        for text in labels:
            lay_data.addWidget(QLabel(text))
            ed = QLineEdit("-")
            ed.setReadOnly(True)
            ed.setObjectName("codePreview")
            lay_data.addWidget(ed)
            self.metric_edits[text] = ed
        lay_data.addStretch() 
        gb_data.setLayout(lay_data)
        layout_right.addWidget(gb_plots, 4)
        layout_right.addWidget(gb_data, 1)

        self.ax_top.set_title("Mean Square Displacement (MSD)")
        self.ax_top.grid(True)
        self.ax_bot.set_title("Root Mean Square Deviation (RMSD)")
        self.ax_bot.grid(True)
        self.fig_top.tight_layout()
        self.fig_bot.tight_layout()

    # ====================================================
    # 【核心交互链路连接层】
    # ====================================================
    def open_overlap_fix(self):
        dlg = OverlapFixDialog(self, self.window())
        if dlg.exec_() == QDialog.Accepted:
            if dlg.generated_files.get('xyz'): self.load_xyz(dlg.generated_files['xyz'])
            if dlg.generated_files.get('cell'): self.load_cell(dlg.generated_files['cell'])
            if dlg.generated_files.get('out'): self.load_out(dlg.generated_files['out'])

    def open_superpose_setup(self):
        if not self.xyz_headers: return
        elements = [self.cb_elem.itemText(i) for i in range(self.cb_elem.count())]
        if "- Wait -" in elements: elements.remove("- Wait -")
        current_elem = self.superpose_element or self.cb_elem.currentText()
        if current_elem == "- Wait -": current_elem = elements[0] if elements else ""
        dlg = SuperposeSetupDialog(elements, current_elem, self.superpose_indices, self.cb_super.currentText(), getattr(self, 'superpose_smoothing', 0.2), self)
        if dlg.exec_() == QDialog.Accepted: 
            self.superpose_element, self.superpose_indices, self.superpose_smoothing = dlg.get_data()

    def toggle_plot_layout(self):
        is_single = (self.cb_view_layout.currentIndex() == 1)
        self.canvas_top.setVisible(not is_single)
        self.cb_plot1.setVisible(not is_single)
        self.switch_plot(self.last_mode)

    # ====================================================
    # 【一、数据读取与预处理】🌟 物理步长全对齐映射层
    # ====================================================
    def load_xyz(self, direct_path=None):
        fname = direct_path or QFileDialog.getOpenFileName(self, "Select XYZ File", "", "XYZ Files (*.xyz);;All Files (*)")[0]
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: 
            lines = [l.strip('\n') for l in f.readlines() if l.strip()]
        self.raw_xyz = lines
        
        has_time_format = False
        for idx in range(min(5, len(lines))):
            if 'time =' in lines[idx]:
                has_time_format = True
                break
                
        headers, steps = [], []
        if has_time_format:
            idx = 0
            while idx < len(lines):
                line = lines[idx].strip()
                if not line:
                    idx += 1
                    continue
                try:
                    natoms = int(line)
                    comment_idx = idx + 1
                    if comment_idx >= len(lines): break
                    header_line = lines[comment_idx]
                    match = re.search(r'\btime\s*=\s*([\d\.]+)', header_line, re.IGNORECASE)
                    
                    # =============== [MODIFIED: 修复时间对齐] ===============
                    if match:
                        step = len(steps) + 1  # 强制统一使用自增帧序号
                    else:
                        step = len(steps) + 1
                    # ======================================================

                    headers.append(comment_idx + 1)  
                    steps.append(step)
                    idx += 2 + natoms
                except ValueError:
                    idx += 1
        else:
            try: headers, steps = CV_Utils.parseXYZSteps(lines)
            except: pass
                
        self.xyz_headers, self.xyz_steps = headers, steps
        if self.xyz_steps:
            hLine = self.xyz_headers[0] - 1
            N = int(lines[hLine-1].strip())
            unique_syms = list(dict.fromkeys([lines[hLine + 1 + i].split()[0] for i in range(N)]))
            self.cb_elem.clear()
            self.cb_elem.addItems(unique_syms)
            self.lbl_xyz.setText(os.path.basename(fname))
            
            total_frames = len(self.xyz_steps)
            self.spin_start.setRange(1, total_frames)
            self.spin_end.setRange(0, total_frames)
            self.spin_start.setValue(max(1, int(total_frames * 0.1)))
            self.spin_end.setValue(total_frames)
        else: 
            self.lbl_xyz.setText("Failed to Parse")

    def load_cell(self, direct_path=None):
        fname = direct_path or QFileDialog.getOpenFileName(self, "Select Lattice File", "", "Lattice Files (*.cell *.out);;All Files (*)")[0]
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: 
            lines = [l.strip('\n') for l in f.readlines()]
            
        is_multi_col_cell = False
        for line in lines:
            if line.strip().startswith('#') or not line.strip(): continue
            parts = line.split()
            if len(parts) >= 11:
                is_multi_col_cell = True
            break
            
        steps, cell_data = [], []
        if is_multi_col_cell:
            frame_idx = 1
            for line in lines:
                if line.strip().startswith('#') or not line.strip(): continue
                parts = line.split()
                if len(parts) >= 11:
                    try:
                        # =============== [MODIFIED: 修复时间对齐] ===============
                        raw_cell_time = float(parts[1])
                        step = len(steps) + 1  # 强制统一使用自增帧序号
                        # ======================================================
                        
                        ax, ay, az = float(parts[2]), float(parts[3]), float(parts[4])
                        bx, by, bz = float(parts[5]), float(parts[6]), float(parts[7])
                        cx, cy, cz = float(parts[8]), float(parts[9]), float(parts[10])
                        matrix = np.array([[ax, ay, az], [bx, by, bz], [cx, cy, cz]])
                        steps.append(step)
                        cell_data.append(matrix)
                        frame_idx += 1
                    except ValueError: continue
        else:
            try:
                if fname.lower().endswith('.out'): steps, cell_data = CV_Utils.parseOUTSteps(lines)
                else:
                    valid = [l for l in lines if l.strip() and not l.strip().startswith('#')]
                    steps, cell_data = CV_Utils.parseCELLSteps(valid)
            except: pass
                
        self.cell_steps, self.cell_data = steps, cell_data
        self.raw_cell = lines
        if self.cell_steps: 
            self.lbl_cell.setText(os.path.basename(fname))

    def load_out(self, direct_path=None):
        fname = direct_path or QFileDialog.getOpenFileName(self, "Select Output File", "", "Output Files (*.out *.log);;All Files (*)")[0]
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: 
            lines = [l.strip('\n') for l in f.readlines()]
            
        is_traditional_cp2k = any('ENERGY| Total FORCE_EVAL' in l for l in lines)
                
        steps, energies = [], []
        
        # =====================================================================
        # 1. 解析非传统 CP2K 格式（能量单位：kcal/mol）
        # =====================================================================
        if not is_traditional_cp2k:
            for line in lines:
                if line.strip().startswith('Frame') or line.strip().startswith('(ps)') or not line.strip(): continue
                parts = line.split()
                if len(parts) >= 6:
                    try:
                        # 🛠️ 修复1：时间对齐 - 强制使用自增帧序号底座
                        t_ps = float(parts[1])
                        step = len(steps) + 1  
                        steps.append(step)
                        
                        # 🔄 修复2：单位换算 - 将 kcal/mol 转换为 eV (1 kcal/mol ≈ 0.0433641 eV)
                        raw_kcal = float(parts[5])
                        energies.append(raw_kcal * 0.0433641)
                    except ValueError: continue
        
        # =====================================================================
        # 2. 解析传统 CP2K 格式（能量单位：Hartree）
        # =====================================================================
        if is_traditional_cp2k or not steps:
            steps, energies = [], []
            last_e = np.nan
            for line in lines:
                line_str = line.strip()
                if 'ENERGY| Total FORCE_EVAL' in line_str:
                    try: 
                        last_e = float(line_str.split()[-1])
                    except ValueError: pass
                elif 'Step number' in line_str and ('MD|' in line_str or 'OPT|' in line_str): 
                    try:
                        # 验证当前步数是否合法
                        _ = int(line_str.split()[-1])
                        if not np.isnan(last_e):
                            # 🛠️ 修复1：时间对齐 - 强制使用自增帧序号底座
                            steps.append(len(steps) + 1)  
                            
                            # 🔄 修复2：单位换算 - 将 Hartree 转换为 eV (1 Hartree ≈ 27.211386 eV)
                            energies.append(last_e * 27.211386)
                    except ValueError: pass
                    
        # =====================================================================
        # 3. 数据绑定与界面状态更新
        # =====================================================================
        if steps: 
            self.out_steps, self.out_energies = steps, energies
            self.lbl_out.setText(f"{os.path.basename(fname)} ({len(steps)} frames)")
        else:
            self.lbl_out.setText("Failed to Parse Energy")

    # ====================================================
    # 【三、计算引擎】多线程与显式弹窗自诊断
    # ====================================================
    def _start_analysis(self):
        if not self.xyz_steps:
            QMessageBox.warning(self, "Data Missing", "Trajectory file (.xyz) is not loaded or parsed empty.")
            return
        if not self.cell_steps:
            QMessageBox.warning(self, "Data Missing", "Lattice file (.cell/.out) is not loaded or parsed empty.")
            return

        common_steps, idxXYZ, idxCELL = np.intersect1d(self.xyz_steps, self.cell_steps, return_indices=True)
        hasOut = bool(self.out_steps)
        alignedEnergies = []
        
        if hasOut:
            common_steps, idxCommon, idxOUT = np.intersect1d(common_steps, self.out_steps, return_indices=True)
            idxXYZ, idxCELL = idxXYZ[idxCommon], idxCELL[idxCommon]
            alignedEnergies = np.array(self.out_energies)[idxOUT]
            
        if len(common_steps) == 0:
            QMessageBox.critical(
                self, "Step Sync Mismatch", 
                f"Zero overlapping frames found between your uploaded files!\n\n"
                f"Parsed Steps Preview:\n"
                f"  - XYZ Trajectory steps sample: {list(self.xyz_steps[:3])}...\n"
                f"  - Lattice Cell steps sample: {list(self.cell_steps[:3])}...\n"
                f"  - Energy Log steps sample: {list(self.out_steps[:3]) if hasOut else 'Not Loaded'}\n\n"
                f"Please verify your files timesteps or timeline synchronizations."
            )
            return
            
        numFrames = len(common_steps)
        endFrame = self.spin_end.value()
        if endFrame <= 0 or endFrame > numFrames: 
            endFrame = numFrames
            
        if self.spin_start.value() >= endFrame:
            QMessageBox.warning(
                self, "Frame Range Error", 
                f"Start Frame ({self.spin_start.value()}) must be strictly less than End Frame ({endFrame})."
            )
            return

        params = {
            'raw_xyz': self.raw_xyz, 'xyz_headers': self.xyz_headers, 'idxXYZ': idxXYZ,
            'cell_data': self.cell_data, 'idxCELL': idxCELL, 'hasOut': hasOut, 'alignedEnergies': alignedEnergies,
            'targetElem': self.cb_elem.currentText(), 'dt_fs': self.spin_dt.value(), 'Temp_K': self.spin_T.value(),
            'startFrame': self.spin_start.value(), 'endFrame': endFrame, 'comMode': self.cb_com.currentText()
        }
        self.btn_calc.setEnabled(False)
        self.worker = AIMDCalcWorker(params)
        self.worker.error.connect(lambda e: self._on_worker_error(e))
        self.worker.finished.connect(self._on_analysis_finished)
        self.worker.start()

    def _on_worker_error(self, err_msg):
        self.btn_calc.setEnabled(True)
        QMessageBox.critical(self, "Execution Error", err_msg)

    def _on_analysis_finished(self, result):
        self.btn_calc.setEnabled(True)
        self.plot_data = result
        self.plot_data['hasOut'] = bool(self.out_steps)
        total_frames = len(result['time_ps_full'])
        start_val = self.spin_start.value()
        end_val = self.spin_end.value()
        if end_val <= 0 or end_val > total_frames: 
            end_val = total_frames
        self.plot_data['startFrame'] = start_val
        self.plot_data['endFrame'] = end_val
        self.plot_data['Temp_K'] = self.spin_T.value()

        self.metric_edits['Diff. Coeff. D (cm\u00b2/s):'].setText(f"{result['D_cm2s']:.2e}" if result['D_cm2s'] else "-")
        self.metric_edits['Motion Index \u03b1:'].setText(f"{result['Alpha']:.3f}" if result['Alpha'] else "N/A")
        self.metric_edits['Viscosity \u03b7 (cP):'].setText(f"{result['Visc_cP']:.2f}" if result['Visc_cP'] else "\u221e (Solid)")
        self.metric_edits['Avg B-factor (\u00c5\u00b2):'].setText(f"{result['Avg_B']:.2f}")
        self.metric_edits['Avg Gyration Rg (\u00c5):'].setText(f"{result['Avg_Rg']:.3f}")

        self.ax_top.clear()
        elem_name = self.cb_elem.currentText()
        self.ax_top.plot(result['time_ps_full'], result['msd_full'], color='#E0E0E0', lw=1.2, label='Total MSD (Full Path)')
        self.ax_top.plot(result['time_ps_trunc'], result['msd_trunc'], color='black', lw=2.0, label='Total MSD (Truncated)')
        self.ax_top.plot(result['time_ps_trunc'], result['msd_a_trunc'], color='#d62728', lw=1.8, label=f'{elem_name}-a axis')
        self.ax_top.plot(result['time_ps_trunc'], result['msd_b_trunc'], color='#bcbd22', lw=1.8, label=f'{elem_name}-b axis')
        self.ax_top.plot(result['time_ps_trunc'], result['msd_c_trunc'], color='#1f77b4', lw=1.8, label=f'{elem_name}-c axis')
        if result['D_cm2s']: 
            self.ax_top.plot(result['time_ps_trunc'], result['fit_msd_trunc'], 'k--', lw=1.2, label='Linear Fit (Total)')
        self.ax_top.set_title("Mean Square Displacement (MSD) & Crystal Axis Components")
        self.ax_top.set_xlabel("Time (ps)")
        self.ax_top.set_ylabel("MSD (\u00c5\u00b2)")
        self.ax_top.legend(loc='upper left')
        self.ax_top.grid(True)
        self.fig_top.tight_layout()
        self.canvas_top.draw()
        self.switch_plot(self.cb_plot1.currentText())

    # ====================================================
    # 【模块四：计算后的数据的绘图与分流】景观底座高阶调度
    # ====================================================
    def switch_plot(self, mode):
        if not mode or mode.startswith('-'): return
        pd = self.plot_data
        if not pd or pd.get('time_ps_full') is None: return
        self.last_mode = mode
        fig = self.fig_bot
        fig.clf()
        ax = fig.add_subplot(111)
        elem_name = self.cb_elem.currentText()
        style = self.cb_style.currentText()
        T = pd.get('Temp_K', 300)
        
        if '🎨' in mode:
            if not pd.get('hasOut'): 
                ax.set_title("⚠️ Energy (.out) not loaded. Cannot plot FEL!")
            else:
                if 'Eq. RMSD vs Energy' in mode: 
                    AIMDPlotter.plot_landscape(fig, ax, pd['rmsd_trunc'], pd['energies_trunc'], None, 'Eq. RMSD (\u00c5)', 'Relative Energy (eV)', style, T, False)
                elif 'Eq. Rg vs Energy' in mode: 
                    AIMDPlotter.plot_landscape(fig, ax, pd['rg_trunc'], pd['energies_trunc'], None, 'Eq. Rg (\u00c5)', 'Relative Energy (eV)', style, T, False)
                elif 'Eq. RMSD vs Rg' in mode: 
                    AIMDPlotter.plot_landscape(fig, ax, pd['rmsd_trunc'], pd['rg_trunc'], pd['energies_trunc'], 'Eq. RMSD (\u00c5)', 'Eq. Rg (\u00c5)', style, T, True)
                elif 'Full RMSD vs Energy' in mode: 
                    AIMDPlotter.plot_landscape(fig, ax, pd['rmsd_full'], pd['energies_full'], None, 'Full RMSD (\u00c5)', 'Relative Energy (eV)', style, T, False)
                elif 'Full Rg vs Energy' in mode: 
                    AIMDPlotter.plot_landscape(fig, ax, pd['rg_full'], pd['energies_full'], None, 'Full Rg (\u00c5)', 'Relative Energy (eV)', style, T, False)
                elif 'Full RMSD vs Rg' in mode: 
                    AIMDPlotter.plot_landscape(fig, ax, pd['rmsd_full'], pd['rg_full'], pd['energies_full'], 'Full RMSD (\u00c5)', 'Full Rg (\u00c5)', style, T, True)
        
        elif '✨' in mode:
            if not pd.get('hasOut'):
                ax.set_title("⚠️ Energy (.out) not loaded. Cannot plot PCA Landscape!")
            else:
                if 'Eq. PC1 vs Energy' in mode:
                    AIMDPlotter.plot_landscape(fig, ax, pd['pc1_trunc'], pd['energies_trunc'], None, 'PC1', 'Relative Energy (eV)', style, T, False)
                elif 'Eq. PC2 vs Energy' in mode:
                    AIMDPlotter.plot_landscape(fig, ax, pd['pc2_trunc'], pd['energies_trunc'], None, 'PC2', 'Relative Energy (eV)', style, T, False)
                elif 'Eq. PC1 vs PC2' in mode:
                    AIMDPlotter.plot_landscape(fig, ax, pd['pc1_trunc'], pd['pc2_trunc'], pd['energies_trunc'], 'PC1', 'PC2', style, T, True)
                elif 'Full PC1 vs Energy' in mode:
                    AIMDPlotter.plot_landscape(fig, ax, pd['pc1_full'], pd['energies_full'], None, 'PC1', 'Relative Energy (eV)', style, T, False)
                elif 'Full PC2 vs Energy' in mode:
                    AIMDPlotter.plot_landscape(fig, ax, pd['pc2_full'], pd['energies_full'], None, 'PC2', 'Relative Energy (eV)', style, T, False)
                elif 'Full PC1 vs PC2' in mode:
                    AIMDPlotter.plot_landscape(fig, ax, pd['pc1_full'], pd['pc2_full'], pd['energies_full'], 'Full PC1', 'Full PC2', style, T, True)
        else:
            if 'Full RMSD' in mode:
                ax.plot(pd['time_ps_full'], pd['rmsd_full'], color='black', lw=2, label='Total RMSD')
                ax.plot(pd['time_ps_full'], pd['rmsd_a_full'], color='#d62728', lw=1.2, alpha=0.8, label=f'{elem_name}-a axis')
                ax.plot(pd['time_ps_full'], pd['rmsd_b_full'], color='#bcbd22', lw=1.2, alpha=0.8, label=f'{elem_name}-b axis')
                ax.plot(pd['time_ps_full'], pd['rmsd_c_full'], color='#1f77b4', lw=1.2, alpha=0.8, label=f'{elem_name}-c axis')
                ax.set_title("Full RMSD & Crystal Axis Components"); ax.set_xlabel("Time (ps)"); ax.set_ylabel("RMSD (\u00c5)"); ax.legend(loc='best')
            elif 'Eq. RMSD' in mode:
                ax.plot(pd['time_ps_trunc'], pd['rmsd_trunc'], color='black', lw=2.5, label='Total RMSD')
                ax.plot(pd['time_ps_trunc'], pd['rmsd_a_trunc'], color='#d62728', lw=1.8, label=f'{elem_name}-a axis')
                ax.plot(pd['time_ps_trunc'], pd['rmsd_b_trunc'], color='#bcbd22', lw=1.8, label=f'{elem_name}-b axis')
                ax.plot(pd['time_ps_trunc'], pd['rmsd_c_trunc'], color='#1f77b4', lw=1.8, label=f'{elem_name}-c axis')
                ax.set_title("Equilibrated RMSD & Crystal Axis Components"); ax.set_xlabel("Time (ps)"); ax.set_ylabel("RMSD (\u00c5)"); ax.legend(loc='best')
            elif 'Eq. RMSF' in mode:
                indices = np.arange(1, len(pd['rmsf_trunc']) + 1)
                st1 = ax.stem(indices, pd['rmsf_a_trunc'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-a axis')
                plt.setp(st1.stemlines, color='#d62728'); plt.setp(st1.markerline, color='#d62728')
                st2 = ax.stem(indices, pd['rmsf_b_trunc'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-b axis')
                plt.setp(st2.stemlines, color='#bcbd22'); plt.setp(st2.markerline, color='#bcbd22')
                st3 = ax.stem(indices, pd['rmsf_c_trunc'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-c axis')
                plt.setp(st3.stemlines, color='#1f77b4'); plt.setp(st3.markerline, color='#1f77b4')
                ax.plot(indices, pd['rmsf_trunc'], color='black', marker='x', ls='--', lw=1.0, alpha=0.7, label='Total RMSF')
                ax.set_title("Equilibrated RMSF & Crystal Axis Components"); ax.set_xlabel("Atom Index"); ax.set_ylabel("RMSF (\u00c5)"); ax.legend(loc='upper right')
            elif 'Full RMSF' in mode:
                indices = np.arange(1, len(pd['rmsf_full']) + 1)
                st1 = ax.stem(indices, pd['rmsf_a_full'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-a axis')
                plt.setp(st1.stemlines, color='#d62728'); plt.setp(st1.markerline, color='#d62728')
                st2 = ax.stem(indices, pd['rmsf_b_full'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-b axis')
                plt.setp(st2.stemlines, color='#bcbd22'); plt.setp(st2.markerline, color='#bcbd22')
                st3 = ax.stem(indices, pd['rmsf_c_full'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-c axis')
                plt.setp(st3.stemlines, color='#1f77b4'); plt.setp(st3.markerline, color='#1f77b4')
                ax.plot(indices, pd['rmsf_full'], color='black', marker='x', ls='--', lw=1.0, alpha=0.7, label='Total RMSF')
                ax.set_title("Full RMSF & Crystal Axis Components"); ax.set_xlabel("Atom Index"); ax.set_ylabel("RMSF (\u00c5)"); ax.legend(loc='upper right')
            elif 'Eq. Radius of Gyration' in mode:
                ax.plot(pd['time_ps_trunc'], pd['rg_trunc'], color='#333333', lw=2, label='Rg (Total)')
                ax.plot(pd['time_ps_trunc'], pd['rgx_trunc'], color='#cc3333', lw=1.5, label='Rg_X')
                ax.plot(pd['time_ps_trunc'], pd['rgy_trunc'], color='#33cc33', lw=1.5, label='Rg_Y')
                ax.plot(pd['time_ps_trunc'], pd['rgz_trunc'], color='#3333cc', lw=1.5, label='Rg_Z')
                ax.set_title("Equilibrated Rg & Components"); ax.set_xlabel("Time (ps)"); ax.set_ylabel("Rg (\u00c5)"); ax.legend(loc='best')
            elif 'Full Rg' in mode:
                ax.plot(pd['time_ps_full'], pd['rg_full'], color='#333333', lw=2, label='Rg (Total)')
                ax.plot(pd['time_ps_full'], pd['rgx_full'], color='#cc3333', lw=1.5, label='Rg_X')
                ax.plot(pd['time_ps_full'], pd['rgy_full'], color='#33cc33', lw=1.5, label='Rg_Y')
                ax.plot(pd['time_ps_full'], pd['rgz_full'], color='#3333cc', lw=1.5, label='Rg_Z')
                ax.set_title("Full Rg & Components"); ax.set_xlabel("Time (ps)"); ax.set_ylabel("Rg (\u00c5)"); ax.legend(loc='best')

        if len(fig.axes) > 0 and fig.axes[0].name != '3d': fig.axes[0].grid(True)
        fig.tight_layout()
        self.canvas_bot.draw()

    # ====================================================
    # 【模块五：数据导出与构象生成】高级文件写出层
    # ====================================================
    def handle_unified_generation(self):
        if 'CHGCAR' in self.cb_super.currentText(): 
            self.export_density_chgcar()
        else: 
            self.export_superimposed()

    def export_superimposed(self):
        pd = self.plot_data
        if not pd or 'time_ps_full' not in pd: return
        targetElem = self.superpose_element or self.cb_elem.currentText()
        if targetElem == "- Wait -": targetElem = ""
        super_mode = self.cb_super.currentText()
        idx_str = self.superpose_indices.strip()
        sf = pd['startFrame'] - 1
        ef = pd['endFrame']
        common_steps, idxXYZ, idxCELL = np.intersect1d(self.xyz_steps, self.cell_steps, return_indices=True)
        if len(common_steps) == 0: return
        
        hLine1 = self.xyz_headers[idxXYZ[0]] - 1
        N_total = int(self.raw_xyz[hLine1 - 1].strip())
        elements = np.array([self.raw_xyz[hLine1 + 1 + i].strip().split()[0] for i in range(N_total) if len(self.raw_xyz[hLine1 + 1 + i].strip().split()) >= 4])
        target_indices = np.where(elements == targetElem)[0]
        fw_indices = np.where(elements != targetElem)[0]
        if len(target_indices) == 0: return

        num_targets = len(target_indices)
        if not idx_str or idx_str.lower() == 'all': 
            sel_rel_idx = list(range(num_targets))
        else:
            sel_rel_idx = set()
            for part in idx_str.split(','):
                part = part.strip()
                if '-' in part:
                    try: 
                        s, e = map(int, part.split('-'))
                        sel_rel_idx.update(range(s-1, e))
                    except: pass
                else:
                    try: 
                        sel_rel_idx.add(int(part)-1)
                    except: pass
            sel_rel_idx = sorted([i for i in sel_rel_idx if 0 <= i < num_targets])
        if not sel_rel_idx: return
            
        active_target_indices = target_indices[sel_rel_idx]
        numFrames = ef - sf
        unwrappedCartAll = np.zeros((numFrames, N_total, 3))
        prevFracAll = np.zeros((N_total, 3))
        
        for i_f, f in enumerate(range(sf, ef)):
            L = self.cell_data[idxCELL[f]]
            invL = np.linalg.inv(L)
            hLine = self.xyz_headers[idxXYZ[f]] - 1
            currCartAll = np.zeros((N_total, 3))
            for i in range(N_total):
                pts = self.raw_xyz[hLine + 1 + i].strip().split()
                if len(pts) >= 4: 
                    currCartAll[i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]
            currFracAll = currCartAll @ invL
            if i_f == 0: 
                unwrappedFracAll = currFracAll
            else:
                deltaF = currFracAll - prevFracAll
                deltaF = deltaF - np.round(deltaF)
                unwrappedFracAll = prevFracAll + deltaF
            prevFracAll = unwrappedFracAll
            unwrappedCartAll[i_f, :, :] = unwrappedFracAll @ L

        if "Framework" in self.cb_com.currentText() and len(fw_indices) > 0:
            com_fw = np.mean(unwrappedCartAll[:, fw_indices, :], axis=1, keepdims=True)
            unwrappedCartAll -= (com_fw - com_fw[0:1, :, :])
        elif "All Atoms" in self.cb_com.currentText():
            com_all = np.mean(unwrappedCartAll, axis=1, keepdims=True)
            unwrappedCartAll -= (com_all - com_all[0:1, :, :])

        final_elements, final_coords_cart = [], []
        if "Target Only" not in super_mode and len(fw_indices) > 0:
            avg_fw_cart = np.mean(unwrappedCartAll[:, fw_indices, :], axis=0)
            fw_elems = elements[fw_indices]
            unique_fw_elems = []
            for el in fw_elems:
                if el not in unique_fw_elems: unique_fw_elems.append(el)
            for u_el in unique_fw_elems:
                idx = np.where(fw_elems == u_el)[0]
                final_elements.extend([u_el] * len(idx))
                final_coords_cart.extend(avg_fw_cart[idx])
                
        target_trajs_flat = unwrappedCartAll[:, active_target_indices, :].reshape(-1, 3) 
        final_elements.extend([targetElem] * len(target_trajs_flat))
        final_coords_cart.extend(target_trajs_flat)
        
        base_cell = self.cell_data[idxCELL[sf]]
        unique_final_elems, counts = [], []
        for el in final_elements:
            if not unique_final_elems or unique_final_elems[-1] != el: 
                unique_final_elems.append(el)
                counts.append(1)
            else: 
                counts[-1] += 1

        poscar_lines = [f"Superimposed AIMD Path | Frames: {sf+1} to {ef} | Target: {targetElem} (Idx: {idx_str})", "1.0"]
        for row in base_cell: 
            poscar_lines.append(f"  {row[0]:16.8f}  {row[1]:16.8f}  {row[2]:16.8f}")
        poscar_lines.append("  " + "  ".join(unique_final_elems))
        poscar_lines.append("  " + "  ".join(map(str, counts)))
        poscar_lines.append("Cartesian")
        for c in final_coords_cart:
            frac_wrapped = (np.array(c) @ np.linalg.inv(base_cell)) % 1.0
            cart_wrapped = frac_wrapped @ base_cell
            poscar_lines.append(f"  {cart_wrapped[0]:16.8f}  {cart_wrapped[1]:16.8f}  {cart_wrapped[2]:16.8f}")

        fname, _ = QFileDialog.getSaveFileName(self, "Save Superimposed POSCAR", f"Superimposed_{targetElem}_{sf+1}to{ef}.vasp", "VASP POSCAR (*)")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f: 
                f.write("\n".join(poscar_lines))
            QMessageBox.information(self, "Success", "Superimposed POSCAR saved successfully!")

    def export_density_chgcar(self):
        import MDAnalysis as mda
        from MDAnalysis.analysis.density import DensityAnalysis
        from pymatgen.core import Structure, Lattice
        from pymatgen.io.vasp import Chgcar

        pd = self.plot_data
        if not pd or 'time_ps_full' not in pd: return
        targetElem = self.superpose_element or self.cb_elem.currentText()
        if targetElem == "- Wait -": targetElem = ""
        idx_str = self.superpose_indices.strip()
        sf = pd['startFrame'] - 1
        ef = pd['endFrame']
        common_steps, idxXYZ, idxCELL = np.intersect1d(self.xyz_steps, self.cell_steps, return_indices=True)
        if len(common_steps) == 0: return
        
        hLine1 = self.xyz_headers[idxXYZ[0]] - 1
        N_total = int(self.raw_xyz[hLine1 - 1].strip())
        base_cell = self.cell_data[idxCELL[sf]]
        elements = [self.raw_xyz[hLine1 + 1 + i].strip().split()[0] for i in range(N_total) if len(self.raw_xyz[hLine1 + 1 + i].strip().split()) >= 4]
        numFrames = ef - sf
        unwrappedCartAll = np.zeros((numFrames, N_total, 3))
        prevFracAll = np.zeros((N_total, 3))
        
        for i_f, f in enumerate(range(sf, ef)):
            L = self.cell_data[idxCELL[f]]
            invL = np.linalg.inv(L)
            hLine = self.xyz_headers[idxXYZ[f]] - 1
            currCartAll = np.zeros((N_total, 3))
            for i in range(N_total):
                pts = self.raw_xyz[hLine + 1 + i].strip().split()
                if len(pts) >= 4: 
                    currCartAll[i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]
            currFracAll = currCartAll @ invL
            if i_f == 0: 
                unwrappedFracAll = currFracAll
            else:
                deltaF = currFracAll - prevFracAll
                deltaF = deltaF - np.round(deltaF)
                unwrappedFracAll = prevFracAll + deltaF
            prevFracAll = unwrappedFracAll
            unwrappedCartAll[i_f, :, :] = unwrappedFracAll @ L

        fw_indices = [i for i, el in enumerate(elements) if el != targetElem]
        if "Framework" in self.cb_com.currentText() and len(fw_indices) > 0:
            com_fw = np.mean(unwrappedCartAll[:, fw_indices, :], axis=1, keepdims=True)
            unwrappedCartAll -= (com_fw - com_fw[0:1, :, :])
        elif "All Atoms" in self.cb_com.currentText():
            com_all = np.mean(unwrappedCartAll, axis=1, keepdims=True)
            unwrappedCartAll -= (com_all - com_all[0:1, :, :])

        target_indices = [i for i, el in enumerate(elements) if el == targetElem]
        num_targets = len(target_indices)
        if not idx_str or idx_str.lower() == 'all': 
            sel_rel_idx = list(range(num_targets))
        else:
            sel_rel_idx = set()
            for part in idx_str.split(','):
                part = part.strip()
                if '-' in part:
                    try: 
                        s, e = map(int, part.split('-'))
                        sel_rel_idx.update(range(s-1, e))
                    except: pass
                else:
                    try: 
                        sel_rel_idx.add(int(part)-1)
                    except: pass
            sel_rel_idx = sorted([i for i in sel_rel_idx if 0 <= i < num_targets])
        if not sel_rel_idx: return
        active_target_indices = [target_indices[i] for i in sel_rel_idx]

        target_trajs = unwrappedCartAll[:, active_target_indices, :]
        num_active_atoms = len(active_target_indices)
        u_mem = mda.Universe.empty(n_atoms=num_active_atoms, n_residues=1, atom_resindex=np.zeros(num_active_atoms, dtype=np.int32), trajectory=True)
        u_mem.add_TopologyAttr('name', [targetElem] * num_active_atoms)
        u_mem.add_TopologyAttr('type', [targetElem] * num_active_atoms)
            
        a_len, b_len, c_len = np.linalg.norm(base_cell[0]), np.linalg.norm(base_cell[1]), np.linalg.norm(base_cell[2])
        alpha = np.degrees(np.arccos(np.dot(base_cell[1], base_cell[2]) / (b_len * c_len)))
        beta  = np.degrees(np.arccos(np.dot(base_cell[0], base_cell[2]) / (a_len * c_len)))
        gamma = np.degrees(np.arccos(np.dot(base_cell[0], base_cell[1]) / (a_len * b_len)))
        u_mem.load_new(target_trajs, format=mda.coordinates.memory.MemoryReader, dimensions=[[a_len, b_len, c_len, alpha, beta, gamma]]*numFrames)
        
        grid_res = 60
        delta_spacing = min(a_len, b_len, c_len) / grid_res
        dens_anal = DensityAnalysis(u_mem.atoms, delta=delta_spacing, padding=0)
        dens_anal.run()
        density_grid = dens_anal.results.density.grid if hasattr(dens_anal, 'results') else dens_anal.density.grid
            
        sigma_val = getattr(self, 'superpose_smoothing', 0.2)
        if HAS_SCIPY and sigma_val > 0: 
            density_grid = gaussian_filter(density_grid, sigma=sigma_val/delta_spacing, mode='wrap')
            
        density_grid = (density_grid / numFrames) * np.abs(np.linalg.det(base_cell))
        pmg_lattice = Lattice(base_cell)
        avg_coords_cart = np.mean(unwrappedCartAll, axis=0) 
        pmg_struct = Structure(pmg_lattice, elements, avg_coords_cart, coords_are_cartesian=True)
        
        fname, _ = QFileDialog.getSaveFileName(self, "Save Diffusion Channel CHGCAR", f"CHGCAR_Density_{targetElem}_{sf+1}to{ef}", "VASP CHGCAR (*)")
        if fname: 
            Chgcar(pmg_struct, data={"total": density_grid}).write_file(fname)
            QMessageBox.information(self, "Success", "CHGCAR exported successfully!")

    def export_data(self):
        pd = self.plot_data
        if not pd or 'time_ps_full' not in pd: 
            QMessageBox.warning(self, "No Data", "Please run analysis before exporting data.")
            return
            
        dlg = ExportDialog(self)
        if dlg.exec_() != QDialog.Accepted: return
        selected_idx = dlg.get_selected_indices()
        if not selected_idx: return
        
        if any(i in selected_idx for i in [4, 5]) and not pd.get('hasOut'): 
            QMessageBox.warning(self, "Energy Missing", "FEL or PCA Landscape export requires energy (.out) file data.")
            return
            
        out_dir = QFileDialog.getExistingDirectory(self, "Select Export Directory")
        if not out_dir: return
        
        sf, ef, N = pd['startFrame'], pd['endFrame'], len(pd['time_ps_full'])
        T = pd.get('Temp_K', 300)
        N_trunc = len(pd['time_ps_trunc'])
        
        # 自由能常数定义 R = 8.314 J/(mol*K), 1 J = 6.242e18 eV, N_A = 6.022e23
        # 转换系数 k_B * T (eV) ≈ T * 8.617333e-5
        kB_T = T * 8.617333e-5
        
        try:
            for choice in selected_idx:
                # -----------------------------------------------------------------
                # 选项 1: MSD (Total & a,b,c Components) & Linear Fit
                # -----------------------------------------------------------------
                if choice == 0:
                    with open(os.path.join(out_dir, '01_MD_MSD_and_Fit.txt'), 'w', encoding='utf-8') as f:
                        f.write("Time_Eq(ps)\tMSD_Total(A^2)\tMSD_a(A^2)\tMSD_b(A^2)\tMSD_c(A^2)\tLinear_Fit(A^2)\n")
                        for i in range(N_trunc):
                            t = pd['time_ps_trunc'][i]
                            m_tot = pd['msd_trunc'][i]
                            m_a = pd['msd_a_trunc'][i]
                            m_b = pd['msd_b_trunc'][i]
                            m_c = pd['msd_c_trunc'][i]
                            m_fit = pd['fit_msd_trunc'][i] if (pd.get('fit_msd_trunc') is not None and i < len(pd['fit_msd_trunc'])) else 0.0
                            f.write(f"{t:.4f}\t{m_tot:.6f}\t{m_a:.6f}\t{m_b:.6f}\t{m_c:.6f}\t{m_fit:.6f}\n")
                            
                # -----------------------------------------------------------------
                # 选项 2: RMSD (Total & a,b,c Components) & Radius of Gyration (Rg)
                # -----------------------------------------------------------------
                elif choice == 1:
                    with open(os.path.join(out_dir, '02_MD_RMSD_and_Rg.txt'), 'w', encoding='utf-8') as f:
                        f.write("Time_Eq(ps)\tRMSD_Total(A)\tRMSD_a(A)\tRMSD_b(A)\tRMSD_c(A)\tRg_Total(A)\tRg_X(A)\tRg_Y(A)\tRg_Z(A)\n")
                        for i in range(N_trunc):
                            t = pd['time_ps_trunc'][i]
                            r_tot = pd['rmsd_trunc'][i]
                            r_a = pd['rmsd_a_trunc'][i]
                            r_b = pd['rmsd_b_trunc'][i]
                            r_c = pd['rmsd_c_trunc'][i]
                            rg_tot = pd['rg_trunc'][i]
                            rg_x = pd['rgx_trunc'][i]
                            rg_y = pd['rgy_trunc'][i]
                            rg_z = pd['rgz_trunc'][i]
                            f.write(f"{t:.4f}\t{r_tot:.6f}\t{r_a:.6f}\t{r_b:.6f}\t{r_c:.6f}\t{rg_tot:.6f}\t{rg_x:.6f}\t{rg_y:.6f}\t{rg_z:.6f}\n")
                            
                # -----------------------------------------------------------------
                # -----------------------------------------------------------------
                elif choice == 2:
                    with open(os.path.join(out_dir, '03_MD_RMSF_per_Atom.txt'), 'w', encoding='utf-8') as f:
                        f.write("Atom_Index\tRMSF_Total(A)\tRMSF_a(A)\tRMSF_b(A)\tRMSF_c(A)\n")
                        N_atoms = len(pd['rmsf_trunc'])
                        for i in range(N_atoms):
                            f.write(f"{i+1}\t{pd['rmsf_trunc'][i]:.6f}\t{pd['rmsf_a_trunc'][i]:.6f}\t{pd['rmsf_b_trunc'][i]:.6f}\t{pd['rmsf_c_trunc'][i]:.6f}\n")
                            
                # -----------------------------------------------------------------
                # 选项 4: Physicochemical Report
                # -----------------------------------------------------------------
                elif choice == 3:
                    diff_val = self.metric_edits['Diff. Coeff. D (cm\u00b2/s):'].text()
                    alpha_val = self.metric_edits['Motion Index \u03b1:'].text()
                    visc_val = self.metric_edits['Viscosity \u03b7 (cP):'].text()
                    bfac_val = self.metric_edits['Avg B-factor (\u00c5\u00b2):'].text()
                    rg_avg_val = self.metric_edits['Avg Gyration Rg (\u00c5):'].text()

                    with open(os.path.join(out_dir, '04_MD_PhysChem_Report.txt'), 'w', encoding='utf-8') as f:
                        f.write("==================================================\n")
                        f.write("         AIMD PHYSICOCHEMICAL METRICS REPORT       \n")
                        f.write("==================================================\n")
                        f.write(f"Simulation Temperature T :  {T:.1f} K\n")
                        f.write(f"Diffusion Coefficient D  :  {diff_val} cm^2/s\n")
                        f.write(f"Motion Index alpha (\u03b1)  :  {alpha_val}\n")
                        f.write(f"Viscosity eta (\u03b7)       :  {visc_val} cP\n")
                        f.write(f"Average B-factor         :  {bfac_val} A^2\n")
                        f.write(f"Average Gyration Rg      :  {rg_avg_val} A\n")
                        f.write("==================================================\n")
                        
                # -----------------------------------------------------------------
                # 选项 5: 🌟 FEL Landscapes (补全：二维网格密度分布 & 自由能矩阵)
                # -----------------------------------------------------------------
                elif choice == 4:
                    x, y = pd['rmsd_trunc'], pd['rg_trunc']
                    # 在生成的网格空间内进行 2D Histogram 计算概率密度底座
                    counts, xedges, yedges = np.histogram2d(x, y, bins=50)
                    xcenters = 0.5 * (xedges[:-1] + xedges[1:])
                    ycenters = 0.5 * (yedges[:-1] + yedges[1:])
                    
                    # 使用高斯平滑让概率景观更平滑（对齐 matplotlib 绘图效果）
                    if 'gaussian_filter' in globals() or 'gaussian_filter' in locals():
                        counts = gaussian_filter(counts, sigma=1.0)
                    
                    # 计算自由能景观： \Delta G = -k_B * T * ln(P)
                    # 先归一化为概率
                    P = counts / (np.sum(counts) + 1e-15)
                    max_P = np.max(P)
                    fel_matrix = np.zeros_like(P)
                    for r in range(P.shape[0]):
                        for c in range(P.shape[1]):
                            if P[r, c] > 0:
                                fel_matrix[r, c] = -kB_T * np.log(P[r, c] / max_P)
                            else:
                                fel_matrix[r, c] = 5.0 # 无概率区域赋予一个自由能高截断值
                                
                    # 导出 1：XYZ 规整化的三维矩阵表（最适合 Origin -> Matrix -> Contour 绘图）
                    with open(os.path.join(out_dir, '05_FEL_Grid_Matrix.txt'), 'w', encoding='utf-8') as f:
                        f.write("RMSD_Center(A) \\ Rg_Center(A) -> \t" + "\t".join([f"{v:.4f}" for v in ycenters]) + "\n")
                        for r_idx in range(len(xcenters)):
                            row_str = f"{xcenters[r_idx]:.4f}\t" + "\t".join([f"{fel_matrix[r_idx, c_idx]:.6f}" for c_idx in range(len(ycenters))])
                            f.write(row_str + "\n")
                            
                    # 导出 2：打散的轨迹散点对应能图（保留备用）
                    with open(os.path.join(out_dir, '05_FEL_Scatter_Raw.txt'), 'w', encoding='utf-8') as f:
                        f.write("RMSD_Eq(A)\tRg_Eq(A)\tRelative_Energy(eV)\n")
                        for i in range(len(pd['energies_trunc'])):
                            f.write(f"{x[i]:.6f}\t{y[i]:.6f}\t{pd['energies_trunc'][i]:.6f}\n")
                            
                # -----------------------------------------------------------------
                # 选项 6: 🌟 PCA Landscapes (补全：二维主成分密度分布 & 自由能矩阵)
                # -----------------------------------------------------------------
                elif choice == 5:
                    x, y = pd['pc1_trunc'], pd['pc2_trunc']
                    counts, xedges, yedges = np.histogram2d(x, y, bins=50)
                    xcenters = 0.5 * (xedges[:-1] + xedges[1:])
                    ycenters = 0.5 * (yedges[:-1] + yedges[1:])
                    
                    if 'gaussian_filter' in globals() or 'gaussian_filter' in locals():
                        counts = gaussian_filter(counts, sigma=1.0)
                        
                    P = counts / (np.sum(counts) + 1e-15)
                    max_P = np.max(P)
                    pca_matrix = np.zeros_like(P)
                    for r in range(P.shape[0]):
                        for c in range(P.shape[1]):
                            if P[r, c] > 0:
                                pca_matrix[r, c] = -kB_T * np.log(P[r, c] / max_P)
                            else:
                                pca_matrix[r, c] = 5.0
                                
                    # 导出 1：矩阵格式表格
                    with open(os.path.join(out_dir, '06_PCA_Grid_Matrix.txt'), 'w', encoding='utf-8') as f:
                        f.write("PC1_Center \\ PC2_Center -> \t" + "\t".join([f"{v:.4f}" for v in ycenters]) + "\n")
                        for r_idx in range(len(xcenters)):
                            row_str = f"{xcenters[r_idx]:.4f}\t" + "\t".join([f"{pca_matrix[r_idx, c_idx]:.6f}" for c_idx in range(len(ycenters))])
                            f.write(row_str + "\n")
                            
                    # 导出 2：原始散点
                    with open(os.path.join(out_dir, '06_PCA_Scatter_Raw.txt'), 'w', encoding='utf-8') as f:
                        f.write("PC1_Eq\tPC2_Eq\tRelative_Energy(eV)\n")
                        for i in range(len(pd['energies_trunc'])):
                            f.write(f"{x[i]:.6f}\t{y[i]:.6f}\t{pd['energies_trunc'][i]:.6f}\n")
                            
                # -----------------------------------------------------------------
                # 选项 7: Export Current Preview Data Only
                # -----------------------------------------------------------------
                elif choice == 6:
                    mode = self.last_mode
                    with open(os.path.join(out_dir, '07_Current_Preview_Data.txt'), 'w', encoding='utf-8') as f:
                        f.write(f"# Active Chart Preview Mode: {mode}\n")
                        if 'RMSD' in mode:
                            if 'Full' in mode:
                                f.write("Time(ps)\tRMSD_Full(A)\n")
                                for i in range(len(pd['time_ps_full'])):
                                    f.write(f"{pd['time_ps_full'][i]:.4f}\t{pd['rmsd_full'][i]:.6f}\n")
                            else:
                                f.write("Time(ps)\tRMSD_Eq(A)\n")
                                for i in range(len(pd['time_ps_trunc'])):
                                    f.write(f"{pd['time_ps_trunc'][i]:.4f}\t{pd['rmsd_trunc'][i]:.6f}\n")
                        elif 'RMSF' in mode:
                            target_arr = pd['rmsf_full'] if 'Full' in mode else pd['rmsf_trunc']
                            f.write("Atom_Index\tRMSF(A)\n")
                            for i in range(len(target_arr)):
                                f.write(f"{i+1}\t{target_arr[i]:.6f}\n")
                        elif 'Gyration' in mode or 'Rg' in mode:
                            if 'Full' in mode:
                                f.write("Time(ps)\tRg_Full(A)\n")
                                for i in range(len(pd['time_ps_full'])):
                                    f.write(f"{pd['time_ps_full'][i]:.4f}\t{pd['rg_full'][i]:.6f}\n")
                            else:
                                f.write("Time(ps)\tRg_Eq(A)\n")
                                for i in range(len(pd['time_ps_trunc'])):
                                    f.write(f"{pd['time_ps_trunc'][i]:.4f}\t{pd['rg_trunc'][i]:.6f}\n")
                        elif 'PC' in mode:
                            if 'Full' in mode:
                                f.write("PC1_Full\tPC2_Full\tEnergy_Full(eV)\n")
                                for i_p in range(len(pd['energies_full'])):
                                    f.write(f"{pd['pc1_full'][i_p]:.6f}\t{pd['pc2_full'][i_p]:.6f}\t{pd['energies_full'][i_p]:.6f}\n")
                            else:
                                f.write("PC1_Eq\tPC2_Eq\tEnergy_Eq(eV)\n")
                                for i_p in range(len(pd['energies_trunc'])):
                                    f.write(f"{pd['pc1_trunc'][i_p]:.6f}\t{pd['pc2_trunc'][i_p]:.6f}\t{pd['energies_trunc'][i_p]:.6f}\n")
                        else:
                            f.write("Time(ps)\tMSD_Eq(A^2)\n")
                            for i in range(N_trunc):
                                f.write(f"{pd['time_ps_trunc'][i]:.4f}\t{pd['msd_trunc'][i]:.6f}\n")
                                
            QMessageBox.information(self, "Success", f"All selected data blocks ({len(selected_idx)}) exported successfully for Origin!")
        except Exception as e: 
            QMessageBox.critical(self, "Error", f"Export failed due to system reason: {str(e)}")