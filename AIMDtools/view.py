import os
import itertools
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox, QDialog,
                             QCheckBox, QScrollArea, QFrame, QSizePolicy)
from PyQt6.QtCore import Qt
import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from AIMDtools.utils import AIMDParser
from AIMDtools.physics import DIFFUSION_SPACES, number_density, nernst_einstein_sigma
from comppost_core.pbc import format_ambiguity_warning, unwrap_trajectory
from AIMDtools.dialogs import ExportDialog, SuperposeSetupDialog, OverlapFixDialog
from AIMDtools.worker import AIMDCalcWorker
from AIMDtools.plots import AIMDPlotter, HAS_SCIPY
from AIMDtools.exports import AIMDExportsMixin
from AIMDtools.plot_dispatch import AIMDPlotDispatchMixin

try:
    from scipy.ndimage import gaussian_filter
except ImportError:
    pass

class AIMDMainWidget(AIMDPlotDispatchMixin, AIMDExportsMixin, QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.raw_xyz, self.xyz_headers, self.xyz_steps = [], [], []
        self.raw_cell, self.cell_steps, self.cell_data = [], [], []
        self.out_steps, self.out_energies = [], []
        self.plot_data = {}
        self.last_mode = ''
        self.superpose_element = ''
        self.superpose_indices = 'all'
        self.superpose_smoothing = 0.2
        self.worker = None
        self.init_ui()

    def closeEvent(self, event):
        """窗口/控件关闭时优雅终止仍在运行的后台计算线程，避免悬挂线程崩溃。"""
        from comppost_core.worker import shutdown_worker
        w = getattr(self, 'worker', None)
        shutdown_worker(w)
        if w is not None:
            w.deleteLater()
            self.worker = None
        super().closeEvent(event)

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        # ================= 左侧控制面板布局 =================
        panel_left = QWidget()
        panel_left.setMinimumWidth(360)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(8)
        
        gb_io = QGroupBox("1. Trajectory & Lattice Data")
        lay_io = QVBoxLayout(gb_io)
        self.btn_xyz = QPushButton("📂 1. Load Trajectory (.xyz)")
        self.btn_xyz.clicked.connect(lambda: self.load_xyz())
        self.lbl_xyz = QLabel("Not Loaded")
        
        self.btn_cell = QPushButton("📂 2. Load Lattice (.cell/.out)")
        self.btn_cell.clicked.connect(lambda: self.load_cell())
        self.lbl_cell = QLabel("Not Loaded")
        
        self.btn_out = QPushButton("📂 3. Load Energy (.out)")
        self.btn_out.clicked.connect(lambda: self.load_out())
        self.lbl_out = QLabel("Not Loaded (Optional)")
        
        self.btn_fix = QPushButton("🛠 Fix Restart Overlap")
        self.btn_fix.clicked.connect(self.open_overlap_fix)

        lay_io.addWidget(self.btn_xyz); lay_io.addWidget(self.lbl_xyz)
        lay_io.addWidget(self.btn_cell); lay_io.addWidget(self.lbl_cell)
        lay_io.addWidget(self.btn_out); lay_io.addWidget(self.lbl_out)
        lay_io.addWidget(self.btn_fix)
        lay_left.addWidget(gb_io)

        gb_params = QGroupBox("2. Simulation Parameters & Cage Settings")
        lay_p = QGridLayout(gb_params)
        lay_p.addWidget(QLabel("Target Ion:"), 0, 0)
        self.cb_elem = QComboBox(); self.cb_elem.addItem("- Wait -")
        lay_p.addWidget(self.cb_elem, 0, 1)

        lay_p.addWidget(QLabel("Anion / Motif:"), 1, 0)
        self.cb_anion = QComboBox()
        self.cb_anion.setEditable(True)  # 支持用户手动输入自定义基团或混合阴离子
        self.cb_anion.addItems([
            "O", "S", "F", "Cl", "O, F", "O, S",
            "PO4 (Phosphate)", "SO4 (Sulfate)", "SiO4 (Silicate)", "VO4 (Vanadate)"
        ])
        self.cb_anion.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_anion.setMinimumContentsLength(8)
        lay_p.addWidget(self.cb_anion, 1, 1)

        lay_p.addWidget(QLabel("Cage Cutoff (Å):"), 2, 0)
        self.spin_rcut = QDoubleSpinBox()
        self.spin_rcut.setRange(1.0, 8.0); self.spin_rcut.setValue(3.0); self.spin_rcut.setSingleStep(0.1)
        lay_p.addWidget(self.spin_rcut, 2, 1)

        lay_p.addWidget(QLabel("Time Step dt (fs):"), 3, 0)
        self.spin_dt = QDoubleSpinBox(); self.spin_dt.setRange(0.01, 999999.0); self.spin_dt.setValue(1.0)
        lay_p.addWidget(self.spin_dt, 3, 1)
        
        lay_p.addWidget(QLabel("Temp T (K):"), 4, 0)
        self.spin_T = QDoubleSpinBox(); self.spin_T.setRange(0, 5000); self.spin_T.setValue(600)
        lay_p.addWidget(self.spin_T, 4, 1)

        lay_p.addWidget(QLabel("Start Frame:"), 5, 0)
        self.spin_start = QSpinBox(); self.spin_start.setRange(1, 999999); self.spin_start.setValue(100)
        lay_p.addWidget(self.spin_start, 5, 1)

        # 勾选后以 Start Frame 的结构为位移原点：该帧处 MSD / RMSD 恒为 0
        self.chk_origin = QCheckBox("Start frame = origin")
        self.chk_origin.setToolTip(
            "勾选：以 Start Frame 的结构为参考，MSD / RMSD 在该帧为 0，\n"
            "拟合与扩散系数只反映截取窗口内的演化。\n"
            "不勾选：沿用原行为，始终以第 1 帧为参考。")
        lay_p.addWidget(self.chk_origin, 6, 0, 1, 2)

        lay_p.addWidget(QLabel("End (0=Last):"), 7, 0)
        self.spin_end = QSpinBox(); self.spin_end.setRange(0, 999999); self.spin_end.setValue(0)
        lay_p.addWidget(self.spin_end, 7, 1)

        self.cb_com = QComboBox()
        self.cb_com.addItems(['None', 'Fix Framework Drift', 'Fix All Atoms Drift'])
        self.cb_com.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_com.setMinimumContentsLength(10)
        self.cb_com.setCurrentText('Fix Framework Drift')
        lay_p.addWidget(QLabel("COM Drift Fix:"), 8, 0); lay_p.addWidget(self.cb_com, 8, 1)

        lay_p.addWidget(QLabel("MSD Mode:"), 9, 0)
        self.cb_msd = QComboBox()
        self.cb_msd.addItems(['Single-origin', 'Time-averaged (TAMSD)'])
        self.cb_msd.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_msd.setMinimumContentsLength(9)
        self.cb_msd.setToolTip(
            "Single-origin: 只以参考帧为起点（经典单时间原点 MSD）。\n"
            "Time-averaged (TAMSD): 对所有时间起点求平均，曲线更平滑、统计更稳健。\n"
            "TAMSD 使用 Start Frame ~ End 的分析窗口。")
        lay_p.addWidget(self.cb_msd, 9, 1)

        lay_p.addWidget(QLabel("Fit Window (%):"), 10, 0)
        fit_row = QHBoxLayout()
        self.spin_fit_lo = QDoubleSpinBox()
        self.spin_fit_lo.setRange(0.0, 100.0); self.spin_fit_lo.setValue(0.0)
        self.spin_fit_lo.setSingleStep(5.0); self.spin_fit_lo.setDecimals(1)
        self.spin_fit_lo.setSuffix("%")
        self.spin_fit_hi = QDoubleSpinBox()
        self.spin_fit_hi.setRange(0.0, 100.0); self.spin_fit_hi.setValue(100.0)
        self.spin_fit_hi.setSingleStep(5.0); self.spin_fit_hi.setDecimals(1)
        self.spin_fit_hi.setSuffix("%")
        self.spin_fit_lo.setToolTip(
            "线性拟合区间的下界，单位是分析窗口（Start~End）时长的百分比。\n"
            "先用 MSD Local Derivative / Fit R² vs Upper Limit 图观察线性扩散段，\n"
            "再把短时弹道/受限段排除掉。")
        self.spin_fit_hi.setToolTip(
            "线性拟合区间的上界（分析窗口时长的百分比）。\n"
            "分块误差要求每个区块长度容纳此拟合窗口；若要分 N 块，\n"
            "Fit Upper 需低于约 100/N %（例如 Blocks=4 时应 <25%，建议 20%）；\n"
            "否则区块数会自动减少或显示 N/A。")
        fit_row.addWidget(self.spin_fit_lo)
        fit_row.addWidget(QLabel("–"))
        fit_row.addWidget(self.spin_fit_hi)
        lay_p.addLayout(fit_row, 10, 1)

        lay_p.addWidget(QLabel("Diffusion Space:"), 11, 0)
        self.cb_space = QComboBox()
        self.cb_space.addItems(list(DIFFUSION_SPACES.keys()))
        self.cb_space.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_space.setMinimumContentsLength(8)
        self.cb_space.setToolTip(
            "按 D = slope / (2d) 选择纳入 MSD 求和的笛卡尔分量：\n"
            "3D (xyz) 除以 6；2D (xy/xz/yz) 除以 4；1D 单方向除以 2。\n"
            "表面/真空体系可选 2D 面内分量，排除受约束的法向运动。")
        lay_p.addWidget(self.cb_space, 11, 1)

        lay_p.addWidget(QLabel("Blocks (error):"), 12, 0)
        self.spin_blocks = QSpinBox()
        self.spin_blocks.setRange(0, 50); self.spin_blocks.setValue(4)
        self.spin_blocks.setToolTip(
            "把分析窗口分成多少个不重叠区块来估计 D 的采样误差（RSD）。\n"
            "每个区块长度必须容纳拟合窗口；若 Blocks=N，Fit Upper 需低于约 100/N %\n"
            "（例如 N=4 → Fit Upper < 25%，建议 20%），否则区块数会自动减少，\n"
            "不足 2 块则分块误差记为 N/A。区块间仍可能相关，应与独立重复轨迹互相印证。")
        lay_p.addWidget(self.spin_blocks, 12, 1)
        lay_left.addWidget(gb_params)

        gb_artifact = QGroupBox("3. Superimposed Channel Artifact")
        lay_art = QVBoxLayout(gb_artifact)
        lay_super_mode = QHBoxLayout()
        self.cb_super = QComboBox()
        self.cb_super.addItems(['Avg Framework + Target (POSCAR)', 'Avg Framework + Density (CHGCAR)', 'Target Only (POSCAR)'])
        self.cb_super.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_super.setMinimumContentsLength(12)
        self.btn_super_setup = QPushButton("⚙️️")
        self.btn_super_setup.clicked.connect(self.open_superpose_setup)
        lay_super_mode.addWidget(self.cb_super, 3); lay_super_mode.addWidget(self.btn_super_setup, 1)
        lay_art.addLayout(lay_super_mode)

        self.btn_unified_generate = QPushButton("📥 Export Superimposed Artifact")
        self.btn_unified_generate.clicked.connect(self.handle_unified_generation)
        lay_art.addWidget(self.btn_unified_generate)
        lay_left.addWidget(gb_artifact)
        lay_left.addStretch()
        
        self.btn_calc = QPushButton("⚡ Run Dynamics Analysis")
        self.btn_calc.setFixedHeight(40)
        self.btn_calc.clicked.connect(self._start_analysis)
        self.btn_export = QPushButton("💾 Export Chart Data")
        self.btn_export.clicked.connect(self.export_data)
        lay_left.addWidget(self.btn_calc); lay_left.addWidget(self.btn_export)

        # ================= 右侧可视化区域 =================
        panel_right = QWidget()
        layout_right = QHBoxLayout(panel_right)
        layout_right.setSpacing(12)
        layout_right.setContentsMargins(0, 0, 0, 0)

        gb_plots = QGroupBox("Visualization & Plots")
        lay_p_inner = QVBoxLayout(gb_plots)
        lay_p_inner.setSpacing(6)
        
        lay_layout_ctrl = QHBoxLayout()
        self.cb_view_layout = QComboBox()
        self.cb_view_layout.addItems(['Split View (Std + Secondary)', 'Single View (Active Only)'])
        self.cb_view_layout.currentIndexChanged.connect(self.toggle_plot_layout)
        lay_layout_ctrl.addWidget(QLabel("Plot Layout:")); lay_layout_ctrl.addWidget(self.cb_view_layout); lay_layout_ctrl.addStretch()
        lay_p_inner.addLayout(lay_layout_ctrl)
        
        self.fig_top = Figure(figsize=(5.0, 3.2), dpi=100)
        self.canvas_top = FigureCanvas(self.fig_top)
        self.ax_top = self.fig_top.add_subplot(111)
        
        self.fig_bot = Figure(figsize=(5.0, 3.2), dpi=100)
        self.canvas_bot = FigureCanvas(self.fig_bot)
        self.ax_bot = self.fig_bot.add_subplot(111)
        lay_p_inner.addWidget(self.canvas_top)
        
        lay_drop = QHBoxLayout()
        lay_drop.setSpacing(6)
        self.cb_plot1 = QComboBox()
        self.cb_plot1.addItems([
            '- Std Dynamics Plots -', 'Full RMSD', 'Full RMSF', 'Full Rg',
            'Eq. RMSD', 'Eq. RMSF', 'Eq. Radius of Gyration (Rg)',
            'MSD Local Derivative (dMSD/dt)', 'Fit Quality R² vs Upper Limit',
            'Segment MSD (blocks)',
            'Collective vs Tracer MSD', 'Velocity Autocorrelation (VACF)', 'Phonon VDOS Spectrum',
            '🧭 3D Diffusion Tensor Ellipsoid', '🕸️ Cage Hopping Transition Matrix', '🕸️ Cage Residence Lifetimes'
        ])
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

        # 右侧指标卡 (扩充各向异性张量指标)
        gb_data = QGroupBox("Physicochemical & Tensor Metrics")
        gb_data.setFixedWidth(310)
        lay_gb_data = QVBoxLayout(gb_data)
        lay_gb_data.setContentsMargins(6, 6, 6, 6)
        metrics_scroll = QScrollArea()
        metrics_scroll.setWidgetResizable(True)
        metrics_scroll.setFrameShape(QFrame.Shape.NoFrame)
        metrics_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        metrics_widget = QWidget()
        lay_data = QVBoxLayout(metrics_widget)
        lay_data.setContentsMargins(2, 2, 2, 2)
        lay_data.setSpacing(5)
        
        labels = [
            'D_total (cm²/s):', 'Collective D_σ (cm²/s):', 'Haven Ratio (H_R):',
            'D_a (cm²/s):', 'D_b (cm²/s):', 'D_c (cm²/s):',
            'D1_principal (cm²/s):', 'D2_second (cm²/s):', 'D3_minor (cm²/s):', 'Anisotropy (FA):',
            'Viscosity η (cP):', 'Motion Index α:', 'Avg B-factor (Å²):', 'Avg Gyration Rg (Å):',
            'σ_NE (S/cm):', 'σ_collective (S/cm):',
            'Fit R² / window:', 'D space / block RSD:'
        ]
        self.metric_edits = {}
        for text in labels:
            lbl = QLabel(text); lbl.setStyleSheet("font-weight: bold; font-size: 10.5px;")
            lay_data.addWidget(lbl)
            ed = QLineEdit("-"); ed.setReadOnly(True)
            lay_data.addWidget(ed)
            self.metric_edits[text] = ed

        self.metric_edits['Fit R² / window:'].setToolTip(
            "R² 只描述所选拟合窗口内的线性形状，不是独立统计误差。\n"
            "窗口敏感性请看 Fit Quality R² vs Upper Limit 图。")
        self.metric_edits['D space / block RSD:'].setToolTip(
            "分块 RSD：将分析窗口分成不重叠区块，每块内部按相同拟合窗口重新求 D，\n"
            "再取区块间 D 的标准差 / 均值。区块长度必须容纳所选拟合窗口，\n"
            "否则块数自动减少或显示 N/A；区块之间仍可能相关，宜与多条独立轨迹互证。")

        # 电导率换算需要载流子电荷数（Li⁺/Na⁺ = 1，Mg²⁺ = 2，Al³⁺ = 3）
        lbl_z = QLabel("Carrier charge z:")
        lbl_z.setStyleSheet("font-weight: bold; font-size: 10.5px;")
        lay_data.addWidget(lbl_z)
        self.spin_z = QSpinBox(); self.spin_z.setRange(1, 4); self.spin_z.setValue(1)
        lay_data.addWidget(self.spin_z)

        lay_data.addStretch()
        metrics_scroll.setWidget(metrics_widget)
        lay_gb_data.addWidget(metrics_scroll)
        layout_right.addWidget(gb_plots, 1); layout_right.addWidget(gb_data, 0)

        # 左侧参数面板较高：放进滚动区，避免小屏/高缩放下底部按钮被裁切
        scroll_left = QScrollArea()
        scroll_left.setWidgetResizable(True)
        scroll_left.setFixedWidth(430)
        scroll_left.setFrameShape(QFrame.Shape.NoFrame)
        scroll_left.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_left.setWidget(panel_left)
        main_layout.addWidget(scroll_left); main_layout.addWidget(panel_right, 1)

        self.ax_top.set_title("Mean Square Displacement (MSD) & Crystal Axis Components")
        self.ax_top.grid(True); self.ax_bot.set_title("Root Mean Square Deviation (RMSD)"); self.ax_bot.grid(True)
        self.fig_top.tight_layout(); self.fig_bot.tight_layout()

    def open_overlap_fix(self):
        dlg = OverlapFixDialog(self, self.window())
        if dlg.exec() == QDialog.DialogCode.Accepted:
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
        if dlg.exec() == QDialog.DialogCode.Accepted: self.superpose_element, self.superpose_indices, self.superpose_smoothing = dlg.get_data()

    def toggle_plot_layout(self):
        is_single = (self.cb_view_layout.currentIndex() == 1)
        self.canvas_top.setVisible(not is_single); self.cb_plot1.setVisible(not is_single)
        self.switch_plot(self.last_mode)

    def load_xyz(self, direct_path=None):
        fname = direct_path or QFileDialog.getOpenFileName(self, "Select XYZ", "", "XYZ Files (*.xyz);;All Files (*)")[0]
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines() if l.strip()]
        self.raw_xyz = lines; self.xyz_headers, self.xyz_steps = AIMDParser.parseXYZSteps(lines)
        if self.xyz_steps:
            hLine = self.xyz_headers[0] - 1; N = int(lines[hLine-1].strip())
            unique_syms = list(dict.fromkeys([lines[hLine + 1 + i].split()[0] for i in range(N)]))
            self.cb_elem.clear(); self.cb_elem.addItems(unique_syms)
            
            # 动态检测是否存在 P、S、Si 等中心原子，智能推荐聚阴离子或阴离子配体
            current_anions = [s for s in unique_syms if s in ['O', 'S', 'F', 'Cl', 'Br', 'I', 'N']]
            presets = list(current_anions)
            if 'P' in unique_syms and 'O' in unique_syms:
                presets.append("PO4 (Phosphate)")
            if 'S' in unique_syms and 'O' in unique_syms:
                presets.append("SO4 (Sulfate)")
            if 'Si' in unique_syms and 'O' in unique_syms:
                presets.append("SiO4 (Silicate)")
            if 'V' in unique_syms and 'O' in unique_syms:
                presets.append("VO4 (Vanadate)")
            if 'O' in unique_syms and 'F' in unique_syms:
                presets.append("O, F")
                
            self.cb_anion.clear()
            self.cb_anion.addItems(presets if presets else unique_syms)
            
            self.lbl_xyz.setText(os.path.basename(fname))
            self.spin_start.setValue(max(1, int(len(self.xyz_steps) * 0.1)))
        else: self.lbl_xyz.setText("Failed to Parse")

    def load_cell(self, direct_path=None):
        fname = direct_path or QFileDialog.getOpenFileName(self, "Select CELL", "", "Lattice Files (*.cell *.out);;All Files (*)")[0]
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines()]
        if fname.lower().endswith('.out'): self.cell_steps, self.cell_data = AIMDParser.parseOUTSteps(lines); self.raw_cell = lines
        else:
            valid = [l for l in lines if l.strip() and not l.strip().startswith('#')]; self.raw_cell = valid
            self.cell_steps, self.cell_data = AIMDParser.parseCELLSteps(valid)
        if self.cell_steps: self.lbl_cell.setText(os.path.basename(fname))

    def load_out(self, direct_path=None):
        fname = direct_path or QFileDialog.getOpenFileName(self, "Select OUT", "", "Output Files (*.out *.log);;All Files (*)")[0]
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines()]
        steps, energies, last_e = [], [], np.nan
        for line in lines:
            line_str = line.strip()
            if line_str.startswith('ENERGY| Total FORCE_EVAL'): last_e = float(line_str.split()[-1])
            elif 'Step number' in line_str and ('MD|' in line_str or 'OPT|' in line_str): steps.append(int(line_str.split()[-1])); energies.append(last_e)
        if steps: self.out_steps, self.out_energies = steps, energies; self.lbl_out.setText(f"{os.path.basename(fname)} ({len(steps)} frames)")

    def _start_analysis(self):
        if not self.xyz_steps or not self.cell_steps: return
        common_steps, idxXYZ, idxCELL = np.intersect1d(self.xyz_steps, self.cell_steps, return_indices=True)
        hasOut = bool(self.out_steps); alignedEnergies = []
        if hasOut:
            common_steps, idxCommon, idxOUT = np.intersect1d(common_steps, self.out_steps, return_indices=True)
            idxXYZ, idxCELL = idxXYZ[idxCommon], idxCELL[idxCommon]; alignedEnergies = np.array(self.out_energies)[idxOUT]
        if len(common_steps) == 0: return
        numFrames = len(common_steps); endFrame = self.spin_end.value()
        if endFrame <= 0 or endFrame > numFrames: endFrame = numFrames
        if self.spin_start.value() >= endFrame: return

        params = {
            'raw_xyz': self.raw_xyz, 'xyz_headers': self.xyz_headers, 'idxXYZ': idxXYZ,
            'cell_data': self.cell_data, 'idxCELL': idxCELL, 'hasOut': hasOut, 'alignedEnergies': alignedEnergies,
            'targetElem': self.cb_elem.currentText(), 
            'anionChoice': self.cb_anion.currentText().strip(),
            'r_cut': self.spin_rcut.value(),
            'dt_fs': self.spin_dt.value(), 'Temp_K': self.spin_T.value(),
            'startFrame': self.spin_start.value(), 'endFrame': endFrame, 'comMode': self.cb_com.currentText(),
            'originAtStart': self.chk_origin.isChecked(),
            'msdMode': 'tamsd' if self.cb_msd.currentIndex() == 1 else 'single',
            'fitLoPct': self.spin_fit_lo.value(),
            'fitHiPct': self.spin_fit_hi.value(),
            'diffusionSpace': self.cb_space.currentText(),
            'blockCount': self.spin_blocks.value(),
        }
        self.btn_calc.setEnabled(False); self.worker = AIMDCalcWorker(params)
        self.worker.setParent(self)  # 由本控件管理 worker，避免运行中关窗导致悬空线程对象
        self.worker.error.connect(lambda e: self._on_worker_error(e))
        self.worker.result.connect(self._on_analysis_finished); self.worker.start()

    def _on_worker_error(self, err_msg):
        self.btn_calc.setEnabled(True); QMessageBox.critical(self, "Execution Error", err_msg)

    def _on_analysis_finished(self, result):
        self.btn_calc.setEnabled(True)
        self.plot_data = result
        self.plot_data['hasOut'] = bool(self.out_steps)
        # 勾选「以 Start Frame 为原点」时 *_full 序列已裁到起点之后，
        # 但 Start/End 仍使用原始帧编号，故优先取原始总帧数。
        total_frames = int(result.get('num_frames_total', len(result['time_ps_full'])))
        start_val = self.spin_start.value()
        end_val = self.spin_end.value()
        if end_val <= 0 or end_val > total_frames: end_val = total_frames
        self.plot_data['startFrame'] = start_val
        self.plot_data['endFrame'] = end_val
        self.plot_data['Temp_K'] = self.spin_T.value()

        unwrap_warning = format_ambiguity_warning(result.get('unwrap_diagnostics'))
        if unwrap_warning:
            QMessageBox.warning(self, "PBC Warning", unwrap_warning)

        self.metric_edits['D_total (cm²/s):'].setText(f"{result['D_tot']:.2e}")
        self.metric_edits['Collective D_σ (cm²/s):'].setText(f"{result['D_sigma']:.2e}")
        self.metric_edits['Haven Ratio (H_R):'].setText(f"{result['Haven_Ratio']:.3f}")
        self.metric_edits['D_a (cm²/s):'].setText(f"{result['D_a']:.2e}")
        self.metric_edits['D_b (cm²/s):'].setText(f"{result['D_b']:.2e}")
        self.metric_edits['D_c (cm²/s):'].setText(f"{result['D_c']:.2e}")
        
        # 刷新主对角化张量指标
        e1, e2, e3 = result['eig_vals']
        self.metric_edits['D1_principal (cm²/s):'].setText(f"{e1:.2e}")
        self.metric_edits['D2_second (cm²/s):'].setText(f"{e2:.2e}")
        self.metric_edits['D3_minor (cm²/s):'].setText(f"{e3:.2e}")
        self.metric_edits['Anisotropy (FA):'].setText(f"{result['anisotropy_fa']:.3f}")

        self.metric_edits['Motion Index α:'].setText(f"{result['Alpha']:.3f}" if result['Alpha'] else "N/A")
        self.metric_edits['Viscosity η (cP):'].setText(f"{result['Visc_cP']:.2f}" if result['Visc_cP'] else "∞ (Solid)")
        self.metric_edits['Avg B-factor (Å²):'].setText(f"{result['Avg_B']:.2f}")
        self.metric_edits['Avg Gyration Rg (Å):'].setText(f"{result['Avg_Rg']:.3f}")

        # Nernst–Einstein 电导率：把扩散系数换算成宏观可比较的 S/cm
        try:
            n_m3 = number_density(result.get('N_mobile', 0), result.get('volume_A3', 0.0))
            z_val = self.spin_z.value()
            t_val = self.spin_T.value()
            self.metric_edits['σ_NE (S/cm):'].setText(
                f"{nernst_einstein_sigma(result['D_tot'], n_m3, z_val, t_val):.3e}")
            self.metric_edits['σ_collective (S/cm):'].setText(
                f"{nernst_einstein_sigma(result['D_sigma'], n_m3, z_val, t_val):.3e}")
        except Exception:
            self.metric_edits['σ_NE (S/cm):'].setText("N/A")
            self.metric_edits['σ_collective (S/cm):'].setText("N/A")

        diag = result.get('fit_diagnostics') or {}
        fit_r2 = diag.get('fit_r2_total')
        fit_win = diag.get('fit_window_time_ps')
        if fit_r2 is not None and fit_win and fit_win[0] is not None:
            self.metric_edits['Fit R² / window:'].setText(
                f"R²={fit_r2:.4f} | {fit_win[0]:.2f}–{fit_win[1]:.2f} ps")
        else:
            self.metric_edits['Fit R² / window:'].setText("N/A")
        space_text = diag.get('diffusion_space', 'N/A')
        used_blocks = diag.get('block_count_used') or 0
        block_rsd = diag.get('block_D_rsd')
        if used_blocks >= 2 and block_rsd is not None:
            self.metric_edits['D space / block RSD:'].setText(
                f"{space_text} | N={used_blocks}, RSD={block_rsd:.3f}")
        else:
            self.metric_edits['D space / block RSD:'].setText(
                f"{space_text} | block RSD N/A")

        self.ax_top.clear()
        elem_name = self.cb_elem.currentText()
        diag = result.get('fit_diagnostics') or {}
        space = diag.get('diffusion_space', '3D (xyz)')
        fit_win = diag.get('fit_window_time_ps')
        active_t = diag.get('analysis_time_ps')
        active_msd = diag.get('analysis_msd')

        def _fit_mask(t):
            if fit_win and fit_win[0] is not None:
                return (t >= fit_win[0] - 1e-12) & (t <= fit_win[1] + 1e-12)
            return np.ones(len(t), dtype=bool)

        if result.get('msd_mode') == 'tamsd' and result.get('tamsd_time') is not None:
            t_lag = result['tamsd_time']
            self.ax_top.plot(t_lag, result['tamsd_total'], color='#111827', lw=1.8, label='Total TAMSD')
            self.ax_top.plot(t_lag, result['tamsd_a'], color='#e11d48', lw=1.2, alpha=0.9, label=f'{elem_name}-a axis')
            self.ax_top.plot(t_lag, result['tamsd_b'], color='#ca8a04', lw=1.2, alpha=0.9, label=f'{elem_name}-b axis')
            self.ax_top.plot(t_lag, result['tamsd_c'], color='#2563eb', lw=1.2, alpha=0.9, label=f'{elem_name}-c axis')
            if space != '3D (xyz)' and active_msd is not None and active_t is not None:
                self.ax_top.plot(active_t, active_msd, color='#7c3aed', lw=1.5, label=f'TAMSD ({space})')
            mask = _fit_mask(t_lag)
            if mask.sum() > 1:
                self.ax_top.plot(t_lag[mask], result['tamsd_fit_tot'][mask], color='#111827', ls='--', lw=1.4, label='Fit Total' if space == '3D (xyz)' else f'Fit {space}')
                self.ax_top.plot(t_lag[mask], result['tamsd_fit_a'][mask], color='#e11d48', ls='--', lw=1.2, label='Fit a')
                self.ax_top.plot(t_lag[mask], result['tamsd_fit_b'][mask], color='#ca8a04', ls='--', lw=1.2, label='Fit b')
                self.ax_top.plot(t_lag[mask], result['tamsd_fit_c'][mask], color='#2563eb', ls='--', lw=1.2, label='Fit c')
            self.ax_top.set_title("Time-Averaged MSD (TAMSD) & Crystal Axis Components")
            self.ax_top.set_xlabel("Lag Time Δt (ps)")
        else:
            t_full = result['time_ps_full']; t_trunc = result['time_ps_trunc']
            self.ax_top.plot(t_full, result['msd_full'], color='#111827', lw=1.8, label='Total MSD')
            self.ax_top.plot(t_full, result['msd_a_full'], color='#e11d48', lw=1.2, alpha=0.9, label=f'{elem_name}-a axis')
            self.ax_top.plot(t_full, result['msd_b_full'], color='#ca8a04', lw=1.2, alpha=0.9, label=f'{elem_name}-b axis')
            self.ax_top.plot(t_full, result['msd_c_full'], color='#2563eb', lw=1.2, alpha=0.9, label=f'{elem_name}-c axis')
            if space != '3D (xyz)' and active_msd is not None and active_t is not None:
                self.ax_top.plot(active_t, active_msd, color='#7c3aed', lw=1.5, label=f'MSD ({space})')
            if len(t_trunc) > 2:
                mask = _fit_mask(t_trunc)
                if mask.sum() > 1:
                    self.ax_top.plot(t_trunc[mask], result['fit_msd_tot'][mask], color='#111827', ls='--', lw=1.4, label='Fit Total' if space == '3D (xyz)' else f'Fit {space}')
                    self.ax_top.plot(t_trunc[mask], result['fit_msd_a'][mask], color='#e11d48', ls='--', lw=1.2, label='Fit a')
                    self.ax_top.plot(t_trunc[mask], result['fit_msd_b'][mask], color='#ca8a04', ls='--', lw=1.2, label='Fit b')
                    self.ax_top.plot(t_trunc[mask], result['fit_msd_c'][mask], color='#2563eb', ls='--', lw=1.2, label='Fit c')
            self.ax_top.set_title("Mean Square Displacement (MSD) & Crystal Axis Components")
            self.ax_top.set_xlabel("Time (ps)")
        self.ax_top.set_ylabel("MSD (Å²)")
        self.ax_top.legend(loc='upper left', ncol=2, fontsize=7.5); self.ax_top.grid(True, linestyle='--', alpha=0.5)
        self.fig_top.tight_layout(); self.canvas_top.draw()
        self.switch_plot('Full RMSD')


    def handle_unified_generation(self):
        if 'CHGCAR' in self.cb_super.currentText(): self.export_density_chgcar()
        else: self.export_superimposed()


