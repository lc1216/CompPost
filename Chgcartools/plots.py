"""CHGCAR main-window profile/plot rendering actions. Extracted from Chgcartools/view.py."""
import os
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QPushButton, QLabel, QFileDialog, QMessageBox, 
                             QGroupBox, QComboBox, QCheckBox, QDoubleSpinBox, 
                             QSpinBox, QTabWidget, QSlider, QScrollArea)
from PyQt6.QtCore import Qt, QTimer
import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.colors as mcolors

from Chgcartools.core import ChgcarParser
from Chgcartools.worker import ChgcarLoadWorker


class ChgcarPlotMixin:
    def calculate_profile(self):
        if self.structure is None or self.total_grid is None: return
        axis = self._get_axis_index()
        is_spin = (self.cb_channel.currentIndex() == 1) and (self.diff_grid is not None)
        active_grid = self.diff_grid if is_spin else self.total_grid

        lattice_matrix = self.structure.lattice.matrix
        dist_axis, profile, cumulative, h_proj, cross_area = ChgcarParser.calculate_planar_average(
            active_grid, lattice_matrix, axis=axis, is_locpot=self.is_locpot
        )

        macro_w = self.spin_macro_w.value()
        macro_profile = None
        if macro_w > 0:
            macro_profile = ChgcarParser.macroscopic_average(profile, dist_axis, macro_w)

        self.current_curve_data = {
            'dist_axis': dist_axis,
            'profile': profile,
            'macro_profile': macro_profile,
            'cumulative': cumulative,
            'h_proj': h_proj,
            'cross_area': cross_area,
            'axis_index': axis,
            'active_grid': active_grid
        }

        self.update_metrics_panel()
        self.render_1d_plot()
        self.render_2d_slice()


    def update_metrics_panel(self):
        if not self.current_curve_data: return
        p = self.current_curve_data['profile']
        h_proj = self.current_curve_data['h_proj']
        cross_area = self.current_curve_data['cross_area']
        macro_p = self.current_curve_data.get('macro_profile')
        
        if self.is_locpot:
            e_vac = np.max(p)
            e_f = self.spin_fermi.value()
            phi = e_vac - e_f
            
            if macro_p is not None:
                delta_v, v_l, v_r, dipole_mu = ChgcarParser.calculate_interface_dipole(macro_p, self.current_curve_data['dist_axis'], cross_area)
                self.lbl_metrics.setText(
                    f"Proj. Height h   : {h_proj:.3f} Å\n"
                    f"Vacuum Level     : {e_vac:.3f} eV\n"
                    f"Work Function Φ  : {phi:.3f} eV\n"
                    f"Potential Step ΔV: {delta_v:+.3f} V\n"
                    f"Dipole Moment μ  : {dipole_mu:+.3e} Debye/Å²\n"
                    f"Band Alignment   : VL={v_l:.2f}V, VR={v_r:.2f}V"
                )
            else:
                self.lbl_metrics.setText(
                    f"Proj. Height h   : {h_proj:.3f} Å\n"
                    f"Vacuum Level     : {e_vac:.3f} eV\n"
                    f"Work Function Φ  : {phi:.3f} eV\n"
                    f"Potential Span   : {np.max(p) - np.min(p):.3f} eV\n"
                    f"Tip: Set L > 0 to compute Interface Dipole ΔV"
                )
        else:
            total_elec = self.current_curve_data['cumulative'][-1]
            self.lbl_metrics.setText(
                f"Proj. Height h   : {h_proj:.3f} Å\n"
                f"Cross Section A  : {cross_area:.2f} Å²\n"
                f"Total Electrons  : {total_elec:.2f} e\n"
                f"Max Linear Dens  : {np.max(p):.4f} e/Å\n"
                f"Min Linear Dens  : {np.min(p):.4f} e/Å\n"
                f"Peak-to-Valley   : {np.max(p) - np.min(p):.4f}"
            )


    def render_1d_plot(self):
        if not self.current_curve_data: return
        self.fig_1d.clf()
        ax = self.fig_1d.add_subplot(111)

        d = self.current_curve_data['dist_axis']
        p = self.current_curve_data['profile']
        h_proj = self.current_curve_data['h_proj']
        macro_p = self.current_curve_data.get('macro_profile')
        axis_name = ["a", "b", "c"][self.current_curve_data['axis_index']]

        line_color = '#0284c7' if not self.is_locpot else '#7c3aed'
        label_raw = "Planar Average V̄(z)" if self.is_locpot else "Planar Density ρ̄(z)"
        ax.plot(d, p, color=line_color, lw=1.5, alpha=0.35 if macro_p is not None else 1.0, label=label_raw)
        
        if macro_p is not None:
            macro_w = self.spin_macro_w.value()
            ax.plot(d, macro_p, color='#dc2626', lw=2.2, label=f'Macroscopic Average (L = {macro_w:.1f} Å)')

        if not self.is_locpot:
            ax.fill_between(d, 0, p, color=line_color, alpha=0.15)

        if self.chk_cum_electrons.isChecked() and not self.is_locpot:
            ax_cum = ax.twinx()
            ax_cum.plot(d, self.current_curve_data['cumulative'], color='#10b981', lw=1.6, ls='--', label='Cumulative Integral Δq(z)')
            ax_cum.set_ylabel(r"Cumulative Electron Integral (e)", color='#10b981')
            ax_cum.tick_params(axis='y', labelcolor='#10b981')

        ax.set_title(f"Planar Average Profile along {axis_name}-axis (Normal Proj. Height)", fontsize=11, fontweight='bold')
        ax.set_xlabel(f"Projection Distance h({axis_name}) (Å)", fontsize=10)
        ax.set_ylabel("Electrostatic Potential (eV)" if self.is_locpot else "Linear Density ρ̄ (e/Å)", fontsize=10)
        ax.set_xlim(0, h_proj)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(loc='upper right', fontsize=8.5, frameon=True)

        self.fig_1d.tight_layout()
        self.canvas_1d.draw()


    def render_2d_slice(self):
        """2D 晶面截面渲染引擎 (支持 Miller 截交、顶刊级配色以及 Bader ZVAL-CHARGE 气泡叠加)"""
        if not self.current_curve_data or self.structure is None: 
            return
        grid = self.current_curve_data['active_grid']
        frac = self.spin_slice_pos.value()
        lattice = self.structure.lattice.matrix

        cmap_name = self.cb_cmap.currentText().split()[0].strip()

        self.fig_2d.clf()
        ax = self.fig_2d.add_subplot(111)

        is_miller = (self.cb_slice_mode.currentIndex() == 1)
        levels = self.spin_contour_lv.value()
        show_bader = self.chk_show_bader.isChecked() and (self.bader_net_charges is not None)
        bader_tol = self.spin_bader_tol.value()

        if is_miller:
            h, k, l = self.spin_h.value(), self.spin_k.value(), self.spin_l.value()
            res = ChgcarParser.slice_arbitrary_plane(grid, lattice, hkl=(h, k, l), frac_pos=frac, n_pts=220)
            
            # 安全判断：若切面在单胞外，直接优雅提示并退出
            if res is None or res[0] is None:
                ax.text(0.5, 0.5, "Cut plane is outside the unit cell.\nAdjust position slider.", 
                        ha='center', va='center', transform=ax.transAxes, color='#94a3b8', fontsize=12)
                self.canvas_2d.draw()
                return

            X, Y, masked_slice, poly_2d, center_cart, (u_vec, v_vec), d_plane, n_unit = res

            valid_data = masked_slice[~np.isnan(masked_slice)]
            if len(valid_data) == 0:
                # 切平面内无有效数值点：绘制提示信息而非留空，避免误导。
                ax.text(0.5, 0.5, "No valid data on this cut plane.\nAdjust position slider.", 
                        ha='center', va='center', transform=ax.transAxes, color='#94a3b8', fontsize=12)
                self.canvas_2d.draw()
                return

            if self.chk_center_zero.isChecked():
                max_abs = np.max(np.abs(valid_data)) if np.max(np.abs(valid_data)) > 0 else 1.0
                norm = mcolors.TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
            else:
                norm = mcolors.Normalize(vmin=np.min(valid_data), vmax=np.max(valid_data))

            mesh = ax.pcolormesh(X, Y, masked_slice, cmap=cmap_name, norm=norm, shading='auto')
            
            if levels > 0:
                cs = ax.contour(X, Y, masked_slice, levels=levels, colors='black', alpha=0.35, linewidths=0.6)
                if self.chk_contour_label.isChecked():
                    ax.clabel(cs, inline=True, fontsize=7.5, fmt='%.1f')

            # 真实单胞多边形闭合虚线
            poly_closed = np.vstack([poly_2d, poly_2d[0]])
            ax.plot(poly_closed[:, 0], poly_closed[:, 1], color='#0284c7', ls='--', lw=2.0)

            # 🌟 叠加 Bader 原子电荷气泡 (ZVAL-CHARGE: 负值为得电子红色，正值为失电子蓝色)
            if show_bader:
                for idx_atom, site in enumerate(self.structure.sites):
                    atom_cart = site.coords
                    dist_to_plane = np.dot(atom_cart, n_unit) - d_plane
                    if abs(dist_to_plane) <= bader_tol:
                        rel_v = atom_cart - center_cart
                        u_pos = np.dot(rel_v, u_vec)
                        v_pos = np.dot(rel_v, v_vec)
                        
                        # 防止原子个数不匹配
                        if idx_atom < len(self.bader_net_charges):
                            q_val = self.bader_net_charges[idx_atom]
                        else:
                            continue
                        
                        bubble_c = '#e11d48' if q_val < 0 else '#2563eb'
                        b_size = min(380, max(45, abs(q_val) * 80))
                        ax.scatter(u_pos, v_pos, s=b_size, color=bubble_c, alpha=0.75, edgecolors='black', lw=1.2, zorder=5)
                        ax.text(u_pos, v_pos, f"{site.specie.symbol}\n{q_val:+.2f}", color='white', 
                                fontsize=7.5, fontweight='bold', ha='center', va='center', zorder=6)

            ax.set_aspect('equal')
            ax.set_xlim(np.min(poly_2d[:, 0]) - 0.5, np.max(poly_2d[:, 0]) + 0.5)
            ax.set_ylim(np.min(poly_2d[:, 1]) - 0.5, np.max(poly_2d[:, 1]) + 0.5)

            cb = self.fig_2d.colorbar(mesh, ax=ax, label="Local Amplitude (e/Å³ or eV)", fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=8.5)
            ax.set_title(f"2D Miller Slice ({h} {k} {l}) Polygon at Normal Frac = {frac:.3f}", fontsize=11, fontweight='bold')
            ax.set_xlabel("In-plane Vector u (Å)", fontsize=10)
            ax.set_ylabel("In-plane Vector v (Å)", fontsize=10)

        else:
            # 晶轴主轴截面
            axis = self.current_curve_data['axis_index']
            ngrid = grid.shape[axis]
            idx = int(np.clip(frac * ngrid, 0, ngrid - 1))

            if axis == 0:
                slice_data = grid[idx, :, :]
                v1, v2 = lattice[1], lattice[2]; name1, name2 = "b", "c"
            elif axis == 1:
                slice_data = grid[:, idx, :]
                v1, v2 = lattice[0], lattice[2]; name1, name2 = "a", "c"
            else:
                slice_data = grid[:, :, idx]
                v1, v2 = lattice[0], lattice[1]; name1, name2 = "a", "b"

            n1, n2 = slice_data.shape
            u = np.linspace(0, 1, n1); v = np.linspace(0, 1, n2)
            U, V = np.meshgrid(u, v, indexing='ij')

            len_v1 = np.linalg.norm(v1)
            e1 = v1 / len_v1
            v2_x = np.dot(v2, e1)
            e2_cand = v2 - v2_x * e1
            v2_y = np.linalg.norm(e2_cand)

            X_cart = U * len_v1 + V * v2_x
            Y_cart = V * v2_y

            if self.chk_center_zero.isChecked():
                max_abs = np.max(np.abs(slice_data)) if np.max(np.abs(slice_data)) > 0 else 1.0
                norm = mcolors.TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
            else:
                norm = mcolors.Normalize(vmin=np.min(slice_data), vmax=np.max(slice_data))

            mesh = ax.pcolormesh(X_cart, Y_cart, slice_data, cmap=cmap_name, norm=norm, shading='auto')
            
            if levels > 0:
                cs = ax.contour(X_cart, Y_cart, slice_data, levels=levels, colors='black', alpha=0.35, linewidths=0.6)
                if self.chk_contour_label.isChecked():
                    ax.clabel(cs, inline=True, fontsize=7.5, fmt='%.1f')
            
            corners_x = [0, len_v1, len_v1 + v2_x, v2_x, 0]
            corners_y = [0, 0, v2_y, v2_y, 0]
            ax.plot(corners_x, corners_y, color='#0284c7', ls='--', lw=1.8)

            # 🌟 叠加主轴截面的 Bader ZVAL-CHARGE 气泡
            if show_bader:
                h_proj = self.current_curve_data['h_proj']
                cut_dist = frac * h_proj
                other_idx1, other_idx2 = [i for i in range(3) if i != axis]
                
                for idx_atom, site in enumerate(self.structure.sites):
                    atom_h = (site.frac_coords[axis] % 1.0) * h_proj
                    if abs(atom_h - cut_dist) <= bader_tol:
                        f1 = site.frac_coords[other_idx1] % 1.0
                        f2 = site.frac_coords[other_idx2] % 1.0
                        x_pos = f1 * len_v1 + f2 * v2_x
                        y_pos = f2 * v2_y
                        
                        if idx_atom < len(self.bader_net_charges):
                            q_val = self.bader_net_charges[idx_atom]
                        else:
                            continue
                        
                        bubble_c = '#e11d48' if q_val < 0 else '#2563eb'
                        b_size = min(380, max(45, abs(q_val) * 80))
                        ax.scatter(x_pos, y_pos, s=b_size, color=bubble_c, alpha=0.75, edgecolors='black', lw=1.2, zorder=5)
                        ax.text(x_pos, y_pos, f"{site.specie.symbol}\n{q_val:+.2f}", color='white', 
                                fontsize=7.5, fontweight='bold', ha='center', va='center', zorder=6)

            ax.set_aspect('equal')
            ax.set_xlim(min(0, v2_x) - 0.5, max(len_v1, len_v1 + v2_x) + 0.5)
            ax.set_ylim(-0.5, v2_y + 0.5)

            cb = self.fig_2d.colorbar(mesh, ax=ax, label="Local Amplitude (e/Å³ or eV)", fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=8.5)

            norm_axis_name = ["a", "b", "c"][axis]
            ax.set_title(f"2D Oblique Cell Slice at Fractional {norm_axis_name} = {frac:.3f}", fontsize=11, fontweight='bold')
            ax.set_xlabel(f"In-plane Distance along {name1} (Å)", fontsize=10)
            ax.set_ylabel(f"Perpendicular Height to {name1} in ({name1}-{name2}) Plane (Å)", fontsize=10)

        self.fig_2d.tight_layout()
        self.canvas_2d.draw()
