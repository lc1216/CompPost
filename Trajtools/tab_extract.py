import numpy as np
import os
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QTextEdit, QLineEdit, QCheckBox)
from Trajtools.compute_worker import FunctionWorker
from Trajtools.analysis import extract_polyhedra


class Tab3_Extract(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell, self.elements, self.coords, self.atom_labels = None, None, None, None
        self.extraction_dir = ""
        self._worker = None
        self._extract_btn_text = ""
        self.init_ui()

    def closeEvent(self, event):
        """关闭时终止仍在运行的批量切片线程。"""
        from comppost_core.worker import shutdown_worker
        w = getattr(self, '_worker', None)
        shutdown_worker(w)
        if w is not None:
            w.deleteLater()
            self._worker = None
        super().closeEvent(event)

    def init_ui(self):
        lay_tab = QHBoxLayout(self)
        panel_left = QWidget(); panel_left.setFixedWidth(380)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(10)
        
        gb_ext = QGroupBox("1. Polyhedron Cluster Extraction Engine")
        grid = QGridLayout(gb_ext)
        grid.setSpacing(8)

        grid.addWidget(QLabel("Target Center Element:"), 0, 0)
        self.cb_ext_center = QComboBox(); self.cb_ext_center.addItem("- Waiting for data -")
        grid.addWidget(self.cb_ext_center, 0, 1)

        grid.addWidget(QLabel("Atom Index Filter:"), 1, 0)
        self.edit_idx_filter = QLineEdit("all")
        self.edit_idx_filter.setPlaceholderText("all or 1, 3-5, 12")
        grid.addWidget(self.edit_idx_filter, 1, 1)
        
        grid.addWidget(QLabel("Coordinating Ligand:"), 2, 0)
        self.cb_ext_ligand = QComboBox(); self.cb_ext_ligand.addItem("- Waiting for data -")
        grid.addWidget(self.cb_ext_ligand, 2, 1)
        
        grid.addWidget(QLabel("Cutoff Radius r_max (Å):"), 3, 0)
        self.spin_ext_cutoff = QDoubleSpinBox()
        self.spin_ext_cutoff.setRange(0.5, 15.0); self.spin_ext_cutoff.setValue(3.0); self.spin_ext_cutoff.setSingleStep(0.1)
        grid.addWidget(self.spin_ext_cutoff, 3, 1)

        grid.addWidget(QLabel("Vacuum Padding (Å):"), 4, 0)
        self.spin_vacuum = QDoubleSpinBox()
        self.spin_vacuum.setRange(0.0, 30.0); self.spin_vacuum.setValue(0.0); self.spin_vacuum.setSingleStep(2.0)
        grid.addWidget(self.spin_vacuum, 4, 1)

        self.chk_center_origin = QCheckBox("Center Polyhedron to Origin [0,0,0]")
        self.chk_center_origin.setChecked(False)
        grid.addWidget(self.chk_center_origin, 5, 0, 1, 2)
        
        self.btn_select_dir = QPushButton("📁 Select Destination Workspace")
        self.btn_select_dir.clicked.connect(self.select_extraction_directory)
        grid.addWidget(self.btn_select_dir, 6, 0, 1, 2)
        
        self.lbl_dir_path = QLabel("Workspace: Not Selected")
        self.lbl_dir_path.setStyleSheet("color: #d35400; font-weight: bold;")
        grid.addWidget(self.lbl_dir_path, 7, 0, 1, 2)
        
        self.btn_execute_ext = QPushButton("🚀 Batch Slice & Export Polyhedra")
        self.btn_execute_ext.setObjectName("btnPrimary")
        self.btn_execute_ext.setFixedHeight(42)
        self.btn_execute_ext.setEnabled(False)
        self.btn_execute_ext.clicked.connect(self.batch_extract_polyhedra)
        grid.addWidget(self.btn_execute_ext, 8, 0, 1, 2)
        lay_left.addWidget(gb_ext); lay_left.addStretch()
        
        panel_right = QWidget(); lay_right = QVBoxLayout(panel_right)
        gb_log = QGroupBox("Extraction Console Monitor")
        lay_log = QVBoxLayout(gb_log)
        self.txt_ext_log = QTextEdit(); self.txt_ext_log.setReadOnly(True)
        self.txt_ext_log.setObjectName("codePreview")
        lay_log.addWidget(self.txt_ext_log); gb_log.setLayout(lay_log)
        lay_right.addWidget(gb_log)
        
        lay_tab.addWidget(panel_left); lay_tab.addWidget(panel_right)

    def update_data(self, cell, elements, coords, atom_labels):
        self.cell, self.elements, self.coords, self.atom_labels = cell, elements, coords, atom_labels
        unique_elems = list(dict.fromkeys(self.elements))
        self.cb_ext_center.clear(); self.cb_ext_center.addItems(unique_elems)
        self.cb_ext_ligand.clear(); self.cb_ext_ligand.addItems(["All Elements"] + unique_elems)
        if self.extraction_dir: self.btn_execute_ext.setEnabled(True)

    def select_extraction_directory(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Target Workspace Folder for Polyhedra")
        if dir_path:
            self.extraction_dir = dir_path
            self.lbl_dir_path.setText(f"Workspace: {os.path.basename(dir_path)}")
            if self.cell is not None: self.btn_execute_ext.setEnabled(True)

    def batch_extract_polyhedra(self):
        if self.coords is None or not self.extraction_dir: return

        c_elem = self.cb_ext_center.currentText()
        l_elem_filter = self.cb_ext_ligand.currentText()
        cutoff = self.spin_ext_cutoff.value()
        vac = self.spin_vacuum.value()
        center_to_origin = self.chk_center_origin.isChecked()
        filter_str = self.edit_idx_filter.text().strip().lower()

        # 快照参数后交给后台线程：工作线程不得读取任何 Qt 控件
        coords, elements, cell = self.coords, self.elements, self.cell
        atom_labels = self.atom_labels
        out_dir = self.extraction_dir

        self._extract_btn_text = self.btn_execute_ext.text()
        self.btn_execute_ext.setEnabled(False)
        self.btn_execute_ext.setText("⏳ Extracting Clusters ...")
        self._worker = FunctionWorker(
            lambda: extract_polyhedra(
                coords, elements, cell, atom_labels,
                c_elem, l_elem_filter, cutoff, vac,
                center_to_origin, filter_str, out_dir,
                cancel_check=lambda: self._worker is not None and self._worker.isInterruptionRequested()),
            required_fields=('log_lines', 'total_exported'), label='Extract',
            parent=self,
        )
        self._worker.result.connect(self._on_extract_computed)
        self._worker.error.connect(self._on_extract_error)
        self._worker.start()

    def _reset_extract_button(self):
        self.btn_execute_ext.setEnabled(True)
        self.btn_execute_ext.setText(getattr(self, "_extract_btn_text", "Execute Batch Extraction"))

    def _on_extract_error(self, msg):
        self._reset_extract_button()
        QMessageBox.critical(self, "Extraction Error", msg)

    def _on_extract_computed(self, payload):
        self._reset_extract_button()
        if not payload:
            return
        for line in payload["log_lines"]:
            self.txt_ext_log.append(line)
        QMessageBox.information(self, "Success", f"Batch slicing completed. Total {payload['total_exported']} polyhedral clusters exported!")