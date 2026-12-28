"""AIMD main-window plot switching/rendering dispatch. Extracted from AIMDtools/view.py."""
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

try:
    from scipy.ndimage import gaussian_filter
except ImportError:
    pass


class AIMDPlotDispatchMixin:
    def switch_plot(self, mode):
        if not mode or mode.startswith('-'): return
        pd = self.plot_data
        if not pd or pd.get('time_ps_full') is None: return
        self.last_mode = mode
        fig = self.fig_bot
        fig.clf()
        ax = fig.add_subplot(111)
        elem_name = self.cb_elem.currentText()
        
        def do_fel_plot(x, y, c, xlab, ylab, is_energy_cmap=False):
            style = self.cb_style.currentText(); T = pd.get('Temp_K', 300)
            if 'Scatter' in style:
                if is_energy_cmap: AIMDPlotter.plot_energy(fig, ax, x, y, c, xlab, ylab)
                else: AIMDPlotter.plot_density(fig, ax, x, y, xlab, ylab)
            elif '2D Contour' in style or '3D Surface' in style or '3D Proj. Surface' in style or '3D Line Proj.' in style or '1D Profile' in style:
                if not HAS_SCIPY: return
                if '2D Contour' in style: AIMDPlotter.plot_2d_contour_fel(fig, ax, x, y, xlab, ylab, T)
                elif '3D Surface' in style: AIMDPlotter.plot_3d_surface_fel(fig, ax, x, y, xlab, ylab, T)
                elif '3D Proj. Surface' in style: AIMDPlotter.plot_3d_surface_projections_fel(fig, ax, x, y, xlab, ylab, T)
                elif '3D Line Proj.' in style: AIMDPlotter.plot_3d_line_projections_fel(fig, ax, x, y, xlab, ylab, T)
                elif '1D Profile' in style: AIMDPlotter.plot_1d_profile_fel(fig, ax, x, xlab, T)
        
        if '3D Diffusion Tensor Ellipsoid' in mode or 'Ellipsoid' in mode:
            AIMDPlotter.plot_diffusion_ellipsoid(fig, pd['eig_vals'], pd['eig_vecs'], pd['anisotropy_fa'])
        elif 'Cage Hopping Transition Matrix' in mode:
            if pd.get('cage_results') is not None:
                AIMDPlotter.plot_cage_transition_matrix(fig, ax, pd['cage_results'])
            else:
                ax.text(0.5, 0.5, "No framework anion specified or detected.", ha='center', va='center')
        elif 'Cage Residence Lifetimes' in mode:
            if pd.get('cage_results') is not None:
                AIMDPlotter.plot_cage_lifetimes(fig, ax, pd['cage_results'])
            else:
                ax.text(0.5, 0.5, "No framework anion specified or detected.", ha='center', va='center')
        elif 'Collective vs Tracer' in mode or 'Haven' in mode:
            if pd.get('msd_mode') == 'tamsd' and pd.get('tamsd_time') is not None:
                AIMDPlotter.plot_haven_comparison(fig, ax, pd['tamsd_time'], pd['tamsd_total'], pd['tamsd_col'], pd['tamsd_fit_tot'], pd['tamsd_fit_col'], pd.get('Haven_Ratio', 1.0), elem_name)
            else:
                AIMDPlotter.plot_haven_comparison(fig, ax, pd['time_ps_trunc'], pd['msd_trunc'], pd['msd_col_trunc'], pd['fit_msd_tot'], pd['fit_msd_col'], pd.get('Haven_Ratio', 1.0), elem_name)
        elif 'Velocity Autocorrelation' in mode or 'VACF' in mode:
            AIMDPlotter.plot_vacf(fig, ax, pd['time_vacf_ps'], pd['vacf'], elem_name)
        elif 'Phonon VDOS' in mode:
            AIMDPlotter.plot_vdos(fig, ax, pd['freq_cm'], pd['vdos'], elem_name)
        elif '🎨' in mode or '✨' in mode:
            if not pd.get('hasOut'):
                ax.set_title("⚠️ Energy (.out) not loaded. Cannot plot FEL!")
            else:
                if 'Eq. RMSD vs Energy' in mode: do_fel_plot(pd['rmsd_trunc'], pd['energies_trunc'], None, 'Eq. RMSD (Å)', 'Relative Energy (eV)')
                elif 'Eq. Rg vs Energy' in mode: do_fel_plot(pd['rg_trunc'], pd['energies_trunc'], None, 'Eq. Rg (Å)', 'Relative Energy (eV)')
                elif 'Eq. RMSD vs Rg' in mode: do_fel_plot(pd['rmsd_trunc'], pd['rg_trunc'], pd['energies_trunc'], 'Eq. RMSD (Å)', 'Eq. Rg (Å)', True)
                elif 'Full RMSD vs Energy' in mode: do_fel_plot(pd['rmsd_full'], pd['energies_full'], None, 'Full RMSD (Å)', 'Relative Energy (eV)')
                elif 'Full Rg vs Energy' in mode: do_fel_plot(pd['rg_full'], pd['energies_full'], None, 'Full Rg (Å)', 'Relative Energy (eV)')
                elif 'Full RMSD vs Rg' in mode: do_fel_plot(pd['rmsd_full'], pd['rg_full'], pd['energies_full'], 'Full RMSD (Å)', 'Full Rg (Å)', True)
                elif 'Eq. PC1 vs Energy' in mode: do_fel_plot(pd['pc1_trunc'], pd['energies_trunc'], None, 'PC1', 'Relative Energy (eV)')
                elif 'Eq. PC2 vs Energy' in mode: do_fel_plot(pd['pc2_trunc'], pd['energies_trunc'], None, 'PC2', 'Relative Energy (eV)')
                elif 'Eq. PC1 vs PC2' in mode: do_fel_plot(pd['pc1_trunc'], pd['pc2_trunc'], pd['energies_trunc'], 'PC1', 'PC2', True)
                elif 'Full PC1 vs Energy' in mode: do_fel_plot(pd['pc1_full'], pd['energies_full'], None, 'PC1', 'Relative Energy (eV)')
                elif 'Full PC2 vs Energy' in mode: do_fel_plot(pd['pc2_full'], pd['energies_full'], None, 'PC2', 'Relative Energy (eV)')
                elif 'Full PC1 vs PC2' in mode: do_fel_plot(pd['pc1_full'], pd['pc2_full'], pd['energies_full'], 'Full PC1', 'Full PC2', True)
        else:
            diag = pd.get('fit_diagnostics') or {}
            if 'MSD Local Derivative' in mode:
                t = diag.get('analysis_time_ps')
                msd = diag.get('analysis_msd')
                deriv = diag.get('derivative')
                if t is None or msd is None or deriv is None or len(t) < 2:
                    ax.text(0.5, 0.5, "MSD derivative data unavailable.",
                            ha='center', va='center')
                else:
                    is_tamsd = diag.get('msd_mode') == 'tamsd'
                    ax.plot(t, msd, color='#111827', lw=1.8,
                            label='TAMSD' if is_tamsd else 'MSD')
                    ax.set_xlabel('Lag Time Δt (ps)' if is_tamsd else 'Time (ps)')
                    ax.set_ylabel('MSD (Å²)')
                    ax2 = ax.twinx()
                    ax2.plot(t, deriv, color='#dc2626', lw=1.3, label='dMSD/dt')
                    ax2.set_ylabel('dMSD/dt (Å²/ps)', color='#dc2626')
                    win = diag.get('fit_window_time_ps') or (None, None)
                    if win[0] is not None:
                        ax.axvline(win[0], color='0.45', ls=':', lw=1.2)
                    if win[1] is not None and win[1] != win[0]:
                        ax.axvline(win[1], color='0.45', ls=':', lw=1.2)
                    ax.set_title("MSD & Local Derivative (dMSD/dt)")
                    h1, l1 = ax.get_legend_handles_labels()
                    h2, l2 = ax2.get_legend_handles_labels()
                    if h1 or h2:
                        ax.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8)
            elif 'Fit Quality' in mode or 'R² vs' in mode or 'R2 vs' in mode:
                pcts = diag.get('fit_upper_pct')
                r2 = diag.get('fit_upper_r2')
                if pcts is None or r2 is None or len(pcts) == 0:
                    ax.text(0.5, 0.5, "Fit R² scan unavailable.",
                            ha='center', va='center')
                else:
                    valid = np.isfinite(r2)
                    ax.plot(pcts[valid], r2[valid], 'o-', color='#111827', ms=4, lw=1.2)
                    cur_hi = diag.get('fit_hi_pct')
                    if cur_hi is not None:
                        ax.axvline(cur_hi, color='#dc2626', ls=':', lw=1.2,
                                   label=f'Chosen upper = {cur_hi:.0f}%')
                    ax.set_xlabel('Fit upper limit (% of analysis window)')
                    ax.set_ylabel('R²')
                    ax.set_title('Fit Quality R² vs Upper Limit')
                    ax.text(0.02, 0.02, 'R² = linearity only; not a sampling error',
                            transform=ax.transAxes, fontsize=7, color='0.35')
                    ax.legend(loc='lower left', fontsize=8)
            elif 'Segment MSD' in mode or 'Block MSD' in mode:
                curves = diag.get('block_msd_curves')
                t = diag.get('block_time_ps')
                if curves is None or t is None or np.ndim(curves) != 2 or curves.shape[0] < 1:
                    note = diag.get('block_note') or 'Block MSD unavailable.'
                    ax.text(0.5, 0.5, note, ha='center', va='center', wrap=True)
                    ax.set_title('Segment MSD (blocks)')
                else:
                    for i, curve in enumerate(curves):
                        ax.plot(t, curve, lw=1.1, label=f'Segment {i+1}')
                    ax.set_xlabel('Lag Time Δt (ps)' if diag.get('msd_mode') == 'tamsd' else 'Time within block (ps)')
                    ax.set_ylabel('MSD (Å²)')
                    ax.set_title(f'Segment MSD ({curves.shape[0]} non-overlapping blocks)')
                    ax.legend(loc='upper left', fontsize=7.5, ncol=2)
                    requested = diag.get('block_count_requested')
                    if requested is not None and int(requested) > curves.shape[0]:
                        ax.text(0.02, 0.02,
                                f"Blocks auto-reduced from {requested} to {curves.shape[0]}: "
                                "each block must contain the selected fit window (Fit Upper).",
                                transform=ax.transAxes, fontsize=7, color='0.35')
            elif 'Full RMSD' in mode:
                if pd.get('msd_mode') == 'tamsd' and pd.get('tamsd_full_time') is not None:
                    t = pd['tamsd_full_time']
                    ax.plot(t, np.sqrt(np.maximum(pd['tamsd_full_total'], 0.0)), color='#111827', lw=1.8, label='Total TARMSD')
                    ax.plot(t, np.sqrt(np.maximum(pd['tamsd_full_a'], 0.0)), color='#e11d48', lw=1.2, label=f'{elem_name}-a axis')
                    ax.plot(t, np.sqrt(np.maximum(pd['tamsd_full_b'], 0.0)), color='#ca8a04', lw=1.2, label=f'{elem_name}-b axis')
                    ax.plot(t, np.sqrt(np.maximum(pd['tamsd_full_c'], 0.0)), color='#2563eb', lw=1.2, label=f'{elem_name}-c axis')
                    ax.set_title("Full Time-Averaged RMSD (TARMSD) & Crystal Axis Components")
                    ax.set_xlabel("Lag Time Δt (ps)")
                else:
                    t = pd['time_ps_full']
                    ax.plot(t, pd['rmsd_full'], color='#111827', lw=1.8, label='Total RMSD')
                    ax.plot(t, pd['rmsd_a_full'], color='#e11d48', lw=1.2, label=f'{elem_name}-a axis')
                    ax.plot(t, pd['rmsd_b_full'], color='#ca8a04', lw=1.2, label=f'{elem_name}-b axis')
                    ax.plot(t, pd['rmsd_c_full'], color='#2563eb', lw=1.2, label=f'{elem_name}-c axis')
                    ax.set_title("Full RMSD & Crystal Axis Components"); ax.set_xlabel("Time (ps)")
                ax.set_ylabel("RMSD (Å)"); ax.legend(loc='upper left', fontsize=8)
            elif 'Eq. RMSD' in mode:
                if pd.get('msd_mode') == 'tamsd' and pd.get('tamsd_time') is not None:
                    t = pd['tamsd_time']
                    ax.plot(t, np.sqrt(np.maximum(pd['tamsd_total'], 0.0)), color='#111827', lw=1.8, label='Total TARMSD (Eq.)')
                    ax.plot(t, np.sqrt(np.maximum(pd['tamsd_a'], 0.0)), color='#e11d48', lw=1.2, label=f'{elem_name}-a axis')
                    ax.plot(t, np.sqrt(np.maximum(pd['tamsd_b'], 0.0)), color='#ca8a04', lw=1.2, label=f'{elem_name}-b axis')
                    ax.plot(t, np.sqrt(np.maximum(pd['tamsd_c'], 0.0)), color='#2563eb', lw=1.2, label=f'{elem_name}-c axis')
                    ax.set_title("Equilibrated Time-Averaged RMSD (TARMSD) & Crystal Axis Components")
                    ax.set_xlabel("Lag Time Δt (ps)")
                else:
                    t = pd['time_ps_trunc']
                    ax.plot(t, pd['rmsd_trunc'], color='#111827', lw=1.8, label='Total RMSD (Eq.)')
                    ax.plot(t, pd['rmsd_a_trunc'], color='#e11d48', lw=1.2, label=f'{elem_name}-a axis')
                    ax.plot(t, pd['rmsd_b_trunc'], color='#ca8a04', lw=1.2, label=f'{elem_name}-b axis')
                    ax.plot(t, pd['rmsd_c_trunc'], color='#2563eb', lw=1.2, label=f'{elem_name}-c axis')
                    ax.set_title("Equilibrated RMSD & Crystal Axis Components"); ax.set_xlabel("Time (ps)")
                ax.set_ylabel("RMSD (Å)"); ax.legend(loc='upper left', fontsize=8)
            elif 'Eq. RMSF' in mode:
                indices = np.arange(1, len(pd['rmsf_trunc']) + 1)
                st1 = ax.stem(indices, pd['rmsf_a_trunc'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-a')
                plt.setp(st1.stemlines, color='#e11d48'); plt.setp(st1.markerline, color='#e11d48')
                st2 = ax.stem(indices, pd['rmsf_b_trunc'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-b')
                plt.setp(st2.stemlines, color='#ca8a04'); plt.setp(st2.markerline, color='#ca8a04')
                st3 = ax.stem(indices, pd['rmsf_c_trunc'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-c')
                plt.setp(st3.stemlines, color='#2563eb'); plt.setp(st3.markerline, color='#2563eb')
                ax.plot(indices, pd['rmsf_trunc'], color='black', marker='x', ls='--', lw=1.0, alpha=0.7, label='Total')
                ax.set_title("Equilibrated RMSF & Components"); ax.set_xlabel("Atom Index"); ax.set_ylabel("RMSF (Å)"); ax.legend(loc='upper right', fontsize=8)
            elif 'Full RMSF' in mode:
                indices = np.arange(1, len(pd['rmsf_full']) + 1)
                st1 = ax.stem(indices, pd['rmsf_a_full'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-a')
                plt.setp(st1.stemlines, color='#e11d48'); plt.setp(st1.markerline, color='#e11d48')
                st2 = ax.stem(indices, pd['rmsf_b_full'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-b')
                plt.setp(st2.stemlines, color='#ca8a04'); plt.setp(st2.markerline, color='#ca8a04')
                st3 = ax.stem(indices, pd['rmsf_c_full'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-c')
                plt.setp(st3.stemlines, color='#2563eb'); plt.setp(st3.markerline, color='#2563eb')
                ax.plot(indices, pd['rmsf_full'], color='black', marker='x', ls='--', lw=1.0, alpha=0.7, label='Total')
                ax.set_title("Full RMSF & Components"); ax.set_xlabel("Atom Index"); ax.set_ylabel("RMSF (Å)"); ax.legend(loc='upper right', fontsize=8)
            elif 'Eq. Radius of Gyration' in mode:
                ax.plot(pd['time_ps_trunc'], pd['rg_trunc'], color='#111827', lw=1.8, label='Rg (Total)')
                ax.plot(pd['time_ps_trunc'], pd['rgx_trunc'], color='#e11d48', lw=1.2, label='Rg_X')
                ax.plot(pd['time_ps_trunc'], pd['rgy_trunc'], color='#ca8a04', lw=1.2, label='Rg_Y')
                ax.plot(pd['time_ps_trunc'], pd['rgz_trunc'], color='#2563eb', lw=1.2, label='Rg_Z')
                ax.set_title("Equilibrated Rg & Components"); ax.set_xlabel("Time (ps)"); ax.set_ylabel("Rg (Å)"); ax.legend(loc='best', fontsize=8)
            elif 'Full Rg' in mode:
                ax.plot(pd['time_ps_full'], pd['rg_full'], color='#111827', lw=1.8, label='Rg (Total)')
                ax.plot(pd['time_ps_full'], pd['rgx_full'], color='#e11d48', lw=1.2, label='Rg_X')
                ax.plot(pd['time_ps_full'], pd['rgy_full'], color='#ca8a04', lw=1.2, label='Rg_Y')
                ax.plot(pd['time_ps_full'], pd['rgz_full'], color='#2563eb', lw=1.2, label='Rg_Z')
                ax.set_title("Full Rg & Components"); ax.set_xlabel("Time (ps)"); ax.set_ylabel("Rg (Å)"); ax.legend(loc='best', fontsize=8)

        if len(fig.axes) > 0 and fig.axes[0].name != '3d':
            fig.axes[0].grid(True, linestyle='--', alpha=0.5)
        fig.tight_layout(); self.canvas_bot.draw()
