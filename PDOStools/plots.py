"""PDOS main-window plotting and frontier-descriptor actions. Extracted from PDOStools/view.py."""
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


class PDOSPlotMixin:
    def _pdos_theme_colors(self):
        """Return plot colors for the current PDOS palette selection."""
        name = self.drop_theme.currentText()
        if name in THEMES:
            return THEMES[name]
        try:
            from Settingstools.manager import PALETTES, ThemeManager
            cfg = ThemeManager.load_saved_config()
            palette_idx = str(cfg.get("theme", "")).split(".")[0].strip()
            c = PALETTES.get(palette_idx, PALETTES["5"])
            # accent, text, border, card text, hover text, card bg, accent
            return [c[8], c[1], c[4], c[3], c[6], c[2], c[8]]
        except Exception:
            return list(THEMES.values())[0]

    def compute_frontier_descriptors(self):
        """🌟 一键计算带隙、VBM/CBM、εd、εp、Δε(d-p) 以及指定键长 ICOHP"""
        bc_min, bc_max = self.edit_bc_min.value(), self.edit_bc_max.value()
        e_shift = self.spin_fermi.value() if self.chk_fermi.isChecked() else 0.0

        gap_str, vbm_str, cbm_str = "-", "-", "-"
        ed_str, ep_str, delta_edp_str = "-", "-", "-"
        icohp_str = "-"

        # 1. 计算带隙与 VBM/CBM
        if self.plot_data is not None:
            e_common = self.plot_data['E_common'] - e_shift
            tot_up = self.plot_data['GlobalTotal']['UP_interp']['tot']
            tot_dw = self.plot_data['GlobalTotal']['DW_interp']['tot']
            tot_dos = tot_up + tot_dw
            
            gap, vbm, cbm, st = detect_band_gap(
                e_common, tot_dos, threshold=float(self.spin_gap_thr.value()))
            gap_str = f"{gap:.3f} eV ({st})"
            vbm_str, cbm_str = f"{vbm:.2f} eV", f"{cbm:.2f} eV"

            # 2. 计算 TM d-带中心与配体 p-带中心
            tm_el = self.cb_tm.currentText()
            ligand_el = self.cb_ligand.currentText()

            e_d_val = np.nan
            if tm_el in self.plot_data['Names']:
                idx_tm = self.plot_data['Names'].index(tm_el)
                d_orb = self.plot_data['Orbitals'][idx_tm]
                if 'd' in d_orb['UP_interp']:
                    d_sum = d_orb['UP_interp']['d'] + d_orb['DW_interp']['d']
                    e_d_val, _ = calc_band_moments(e_common, d_sum, bc_min, bc_max)
                    ed_str = f"{e_d_val:.3f} eV"

            e_p_val = np.nan
            if ligand_el in self.plot_data['Names']:
                idx_lig = self.plot_data['Names'].index(ligand_el)
                p_orb = self.plot_data['Orbitals'][idx_lig]
                if 'p' in p_orb['UP_interp']:
                    p_sum = p_orb['UP_interp']['p'] + p_orb['DW_interp']['p']
                    e_p_val, _ = calc_band_moments(e_common, p_sum, bc_min, bc_max)
                    ep_str = f"{e_p_val:.3f} eV"

            if not np.isnan(e_d_val) and not np.isnan(e_p_val):
                delta_edp_str = f"{e_d_val - e_p_val:+.3f} eV"

        # 3. 计算 ICOHP 积分成键能
        if self.cohp_data is not None:
            sel_b = self.drop_cohp_bond.currentText()
            if sel_b in self.cohp_data['data']:
                b_info = self.cohp_data['data'][sel_b]
                e_cohp = self.cohp_data['energies'] - e_shift
                # 截取到费米能级 (E <= 0)
                mask = e_cohp <= 0.0
                if self.cohp_data['is_spin']:
                    c_up = b_info['cohp_up'][mask]
                    c_dw = b_info['cohp_dw'][mask]
                    # LOBSTER 中常规积分 COHP: 负值代表成键吸引
                    icohp_val = trapezoid(c_up + c_dw, e_cohp[mask])
                else:
                    c_tot = b_info['cohp_tot'][mask]
                    icohp_val = trapezoid(c_tot, e_cohp[mask])
                icohp_str = f"{icohp_val:.3f} eV/bond"

        self.lbl_desc_results.setText(
            f"Band Gap Eg    : {gap_str}\n"
            f"VBM / CBM      : {vbm_str} / {cbm_str}\n"
            f"TM d-Center εd : {ed_str}\n"
            f"Ligand p-Center: {ep_str}\n"
            f"p-d Energy Gap : {delta_edp_str}\n"
            f"ICOHP (E ≤ EF) : {icohp_str}"
        )
        self.bc_active = True
        self.refresh_current_view()


    def render_cohp_plot(self):
        """🌟 渲染晶体轨道重叠布居 (-COHP) 与积分 ICOHP 曲线"""
        if self.cohp_data is None: return
        self.ax_main.cla()
        self.drop_spin_channel.setVisible(self.cohp_data['is_spin'])
        self.drop_mid_mode.setVisible(False)

        e_shift = self.spin_fermi.value() if self.chk_fermi.isChecked() else 0.0
        e_axis = self.cohp_data['energies'] - e_shift
        sel_bond = self.drop_cohp_bond.currentText()
        if sel_bond not in self.cohp_data['data']: return

        b_data = self.cohp_data['data'][sel_bond]
        fill_alpha = self.spin_alpha.value() if self.chk_fill.isChecked() else 0.0

        # LOBSTER 国际惯例：画 -COHP，使得大于 0 为成键态，小于 0 为反键态
        if self.cohp_data['is_spin']:
            cohp_up = -b_data['cohp_up']
            cohp_dw = -b_data['cohp_dw']
            self.ax_main.plot(e_axis, cohp_up, color='#0284c7', lw=1.6, label='-COHP (Spin Up)')
            self.ax_main.plot(e_axis, -cohp_dw, color='#e11d48', lw=1.6, label='-COHP (Spin Down)')
            if fill_alpha > 0:
                self.ax_main.fill_between(e_axis, 0, cohp_up, where=(cohp_up > 0), color='#0284c7', alpha=fill_alpha, label='Bonding')
                self.ax_main.fill_between(e_axis, 0, cohp_up, where=(cohp_up < 0), color='#f97316', alpha=fill_alpha, label='Antibonding')
                self.ax_main.fill_between(e_axis, 0, -cohp_dw, color='#e11d48', alpha=fill_alpha)
        else:
            cohp_tot = -b_data['cohp_tot']
            self.ax_main.plot(e_axis, cohp_tot, color='#0284c7', lw=1.8, label=f'-COHP ({sel_bond})')
            if fill_alpha > 0:
                self.ax_main.fill_between(e_axis, 0, cohp_tot, where=(cohp_tot > 0), color='#0284c7', alpha=fill_alpha, label='Bonding')
                self.ax_main.fill_between(e_axis, 0, cohp_tot, where=(cohp_tot < 0), color='#f97316', alpha=fill_alpha, label='Antibonding')

        self.ax_main.axvline(0, color='black', ls='--', lw=1.0, alpha=0.8, label='Fermi Level')
        self.ax_main.axhline(0, color='gray', lw=0.8, alpha=0.6)
        
        self.ax_main.set_title(f"Crystal Orbital Hamilton Population (-COHP) | {sel_bond}", fontsize=11, fontweight='bold')
        self.ax_main.set_xlabel("E - E_F (eV)" if self.chk_fermi.isChecked() else "Energy (eV)", fontsize=10)
        self.ax_main.set_ylabel("-COHP / cell (eV⁻¹)", fontsize=10)
        self.ax_main.grid(True, ls='--', alpha=0.5)
        self.ax_main.legend(loc='upper right', fontsize=8.5)
        
        min_e, max_e = self.edit_min_e.value(), self.edit_max_e.value()
        if min_e < max_e: self.ax_main.set_xlim(min_e, max_e)
        # 主轴由 add_axes() 手动定位（右侧预留外置图例空间），与 tight_layout 不兼容；
        # 调用它会触发 "Axes not compatible with tight_layout" 警告并可能扰乱既定布局，故移除。
        self.canvas.draw()


    def render_pdos_plot(self):
        """渲染常规投影态密度 (PDOS)、自旋密度与净自旋积分"""
        if self.plot_data is None: return
        self.ax_main.cla()
        self.bc_text_obj = None

        e_shift = self.spin_fermi.value() if self.chk_fermi.isChecked() else 0.0
        e_common = self.plot_data['E_common'] - e_shift

        sel_el = self.drop_element.currentText()
        # 防御：程序化重建下拉框时可能处于空的中间态（clear() 后 addItems() 前），
        # 此时 currentText() 为 ''，直接返回而不是让 Names.index() 抛 ValueError。
        if sel_el not in self.plot_data['Names'] and sel_el not in ('Total System (Sum)', 'All Elements + Total'):
            return
        sel_l = self.drop_main_l.currentText()
        sel_m = self.drop_sub_m.currentText()
        spin_mode = self.drop_spin_channel.currentText()
        mid_mode = self.drop_mid_mode.currentText()
        active_chart = self.drop_active_chart.currentText()
        
        theme_colors = self._pdos_theme_colors()
        fill_alpha = self.spin_alpha.value() if self.chk_fill.isChecked() else 0.0

        self.drop_spin_channel.setVisible("1. Projected" in active_chart)
        self.drop_mid_mode.setVisible("3. Spin Property" in active_chart)

        targets = []
        show_global_total_overlay = False
        
        if sel_el in ['Total System (Sum)', 'All Elements + Total'] and sel_l == 's+p+d+f (All)':
            targets_l = ['s'] + [k for k in ORBITAL_GROUPS.keys() if any(sub in self.plot_data['SubOrbitals'] for sub in ORBITAL_GROUPS[k])]
            for l_key in targets_l: targets.append((l_key, -1, l_key, True))
            show_global_total_overlay = True
        elif sel_el == 'Total System (Sum)':
            key = 'tot' if sel_l in ['tot', 's+p+d+f (All)'] else sel_l if sel_l in ['s', 'p', 'd', 'f'] else sel_m
            targets.append((key, -1, key, True)) 
        elif sel_el == 'All Elements + Total':
            key = 'tot' if sel_l in ['tot', 's+p+d+f (All)'] else sel_l if sel_l in ['s', 'p', 'd', 'f'] else sel_m
            for i, name in enumerate(self.plot_data['Names']): targets.append((name, i, key, False))
            show_global_total_overlay = True 
        else:
            el_idx = self.plot_data['Names'].index(sel_el)
            if sel_l != 's+p+d+f (All)':
                if sel_l in ['tot', 's']: targets.append((sel_l, el_idx, sel_l, False))
                elif sel_m not in ['All Projections', 'N/A']: targets.append((sel_m, el_idx, sel_m, False))
                
        execution_queue = []
        if sel_el in ['Total System (Sum)', 'All Elements + Total'] or (sel_l != 's+p+d+f (All)' and sel_m != 'All Projections'):
            execution_queue.extend(targets)
        else:
            el_idx = self.plot_data['Names'].index(sel_el)
            if sel_l == 's+p+d+f (All)':
                targets_l = ['s'] + [k for k in ORBITAL_GROUPS.keys() if any(sub in self.plot_data['SubOrbitals'] for sub in ORBITAL_GROUPS[k])]
                for l_key in targets_l: execution_queue.append((l_key, el_idx, l_key, False))
            elif sel_m == 'All Projections':
                for sub_m in ORBITAL_GROUPS[sel_l]:
                    if sub_m in self.plot_data['SubOrbitals']: execution_queue.append((sub_m, el_idx, sub_m, False))
                        
        colors = theme_colors * (len(execution_queue) // len(theme_colors) + 1)
        sanitized_queue = []
        for item in execution_queue:
            o_key = item[2]
            test_target = self.plot_data['GlobalTotal'] if item[3] else self.plot_data['Orbitals'][max(0, item[1])]
            if o_key in test_target['UP_interp']: sanitized_queue.append(item)

        # 1. PDOS
        if "1. Projected" in active_chart:
            self.ax_main.set_title("Projected Density of States (PDOS)", fontsize=11, fontweight='bold')
            bc_min, bc_max = self.edit_bc_min.value(), self.edit_bc_max.value()
            bc_table_data = []

            for idx, (label, el_i, o_key, is_g) in enumerate(sanitized_queue):
                orb_data = self.plot_data['GlobalTotal'] if is_g else self.plot_data['Orbitals'][el_i]
                y_up = orb_data['UP_interp'][o_key]
                y_dw = orb_data['DW_interp'][o_key]
                
                if spin_mode == "Spin Comparison (Both Up & Down)":
                    self.ax_main.plot(e_common, y_up, color=colors[idx], label=label, lw=1.5)
                    self.ax_main.plot(e_common, -y_dw, color=colors[idx], label="_nolegend_", lw=1.5)
                    if fill_alpha > 0:
                        self.ax_main.fill_between(e_common, 0, y_up, color=colors[idx], alpha=fill_alpha)
                        self.ax_main.fill_between(e_common, 0, -y_dw, color=colors[idx], alpha=fill_alpha)
                    if self.bc_active:
                        bc_tot, _ = calc_band_moments(e_common, y_up + y_dw, bc_min, bc_max)
                        bc_table_data.append([label, f"{bc_tot:.3f}" if not np.isnan(bc_tot) else "-"])
                        if not np.isnan(bc_tot): self.ax_main.axvline(bc_tot, color=colors[idx], ls=':', lw=1.4)
                elif spin_mode == "Spin Up Only":
                    self.ax_main.plot(e_common, y_up, color=colors[idx], label=label, lw=1.5)
                    if fill_alpha > 0: self.ax_main.fill_between(e_common, 0, y_up, color=colors[idx], alpha=fill_alpha)
                elif spin_mode == "Spin Down Only":
                    self.ax_main.plot(e_common, -y_dw, color=colors[idx], label=label, lw=1.5)
                    if fill_alpha > 0: self.ax_main.fill_between(e_common, 0, -y_dw, color=colors[idx], alpha=fill_alpha)

            if show_global_total_overlay:
                g_data = self.plot_data['GlobalTotal']
                y_up_g = g_data['UP_interp']['tot']
                y_dw_g = g_data['DW_interp']['tot']
                self.ax_main.plot(e_common, y_up_g, color='black', lw=2.0, label="Total")
                if spin_mode == "Spin Comparison (Both Up & Down)":
                    self.ax_main.plot(e_common, -y_dw_g, color='black', lw=2.0, label="_nolegend_")

            self.ax_main.set_ylabel("DOS (states/eV)", fontsize=10)

        # 2. 自旋属性
        elif "3. Spin Property" in active_chart:
            is_density = (mid_mode == 'Spin Density (Up - Down)')
            self.ax_main.set_title("Spin Density (ΔD)" if is_density else "Spin Polarization (P)", fontsize=11, fontweight='bold')
            for idx, (label, el_i, o_key, is_g) in enumerate(sanitized_queue):
                orb_data = self.plot_data['GlobalTotal'] if is_g else self.plot_data['Orbitals'][el_i]
                sd = orb_data['UP_interp'][o_key] - orb_data['DW_interp'][o_key]
                if is_density:
                    self.ax_main.plot(e_common, sd, color=colors[idx], label=label, lw=1.5)
                    if fill_alpha > 0: self.ax_main.fill_between(e_common, 0, sd, color=colors[idx], alpha=fill_alpha)
                else:
                    denom = orb_data['UP_interp'][o_key] + orb_data['DW_interp'][o_key]
                    pr = np.zeros_like(e_common)
                    mask = denom > (denom.max() * 1e-4)
                    pr[mask] = sd[mask] / denom[mask]
                    self.ax_main.plot(e_common, pr, color=colors[idx], label=label, lw=1.5)
            self.ax_main.set_ylabel("ΔD (states/eV)" if is_density else "Ratio", fontsize=10)

        # 3. 净自旋累积电子数
        elif "4. Cumulative" in active_chart:
            self.ax_main.set_title("Cumulative Net Spin Electrons (ΔN)", fontsize=11, fontweight='bold')
            for idx, (label, el_i, o_key, is_g) in enumerate(sanitized_queue):
                orb_data = self.plot_data['GlobalTotal'] if is_g else self.plot_data['Orbitals'][el_i]
                sd = orb_data['UP_interp'][o_key] - orb_data['DW_interp'][o_key]
                int_p = cumulative_trapezoid(sd, e_common, initial=0)
                self.ax_main.plot(e_common, int_p, color=colors[idx], label=label, lw=1.5)
            self.ax_main.set_ylabel("ΔN (e)", fontsize=10)

        self.ax_main.axvline(0, color='black', ls='--', lw=1.0, alpha=0.8)
        self.ax_main.axhline(0, color='gray', lw=0.8, alpha=0.6)
        self.ax_main.set_xlabel("E - E_F (eV)" if self.chk_fermi.isChecked() else "Energy (eV)", fontsize=10)
        self.ax_main.grid(True, ls='--', alpha=0.5)
        self.ax_main.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8.0, frameon=True)

        min_e, max_e = self.edit_min_e.value(), self.edit_max_e.value()
        if min_e < max_e: self.ax_main.set_xlim(min_e, max_e)
        min_y, max_y = self.edit_min_y.value(), self.edit_max_y.value()
        if min_y < max_y: self.ax_main.set_ylim(min_y, max_y)

        # 同上：主轴为 add_axes 手动布局，移除 tight_layout 以免不兼容警告。
        self.canvas.draw()
