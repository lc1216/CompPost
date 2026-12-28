"""AIMD main-window export actions. Extracted from AIMDtools/view.py."""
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


class AIMDExportsMixin:
    def export_superimposed(self):
        pd = self.plot_data
        if not pd or 'time_ps_full' not in pd: return
        targetElem = self.superpose_element or self.cb_elem.currentText()
        if targetElem == "- Wait -": targetElem = ""
        super_mode = self.cb_super.currentText(); idx_str = self.superpose_indices.strip()
        sf = pd['startFrame'] - 1; ef = pd['endFrame']
        common_steps, idxXYZ, idxCELL = np.intersect1d(self.xyz_steps, self.cell_steps, return_indices=True)
        if len(common_steps) == 0: return
        
        hLine1 = self.xyz_headers[idxXYZ[0]] - 1; N_total = int(self.raw_xyz[hLine1 - 1].strip())
        elements = np.array([self.raw_xyz[hLine1 + 1 + i].strip().split()[0] for i in range(N_total) if len(self.raw_xyz[hLine1 + 1 + i].strip().split()) >= 4])
        target_indices = np.where(elements == targetElem)[0]; fw_indices = np.where(elements != targetElem)[0]
        if len(target_indices) == 0: return

        num_targets = len(target_indices)
        if not idx_str or idx_str.lower() == 'all': sel_rel_idx = list(range(num_targets))
        else:
            sel_rel_idx = set()
            for part in idx_str.split(','):
                part = part.strip()
                if '-' in part:
                    try: s, e = map(int, part.split('-')); sel_rel_idx.update(range(s-1, e))
                    except Exception: pass
                else:
                    try: sel_rel_idx.add(int(part)-1)
                    except Exception: pass
            sel_rel_idx = sorted([i for i in sel_rel_idx if 0 <= i < num_targets])
        if not sel_rel_idx: return
            
        active_target_indices = target_indices[sel_rel_idx]; numFrames = ef - sf
        rawCartFrames = np.zeros((numFrames, N_total, 3))
        for i_f, f in enumerate(range(sf, ef)):
            hLine = self.xyz_headers[idxXYZ[f]] - 1
            for i in range(N_total):
                pts = self.raw_xyz[hLine + 1 + i].strip().split()
                if len(pts) >= 4: rawCartFrames[i_f, i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]
        unwrappedCartAll, unwrap_diag = unwrap_trajectory(
            rawCartFrames, self.cell_data, [idxCELL[f] for f in range(sf, ef)])
        unwrap_warning = format_ambiguity_warning(unwrap_diag)
        if unwrap_warning:
            QMessageBox.warning(self, "PBC Warning", unwrap_warning)

        if "Framework" in self.cb_com.currentText() and len(fw_indices) > 0:
            com_fw = np.mean(unwrappedCartAll[:, fw_indices, :], axis=1, keepdims=True); unwrappedCartAll -= (com_fw - com_fw[0:1, :, :])
        elif "All Atoms" in self.cb_com.currentText():
            com_all = np.mean(unwrappedCartAll, axis=1, keepdims=True); unwrappedCartAll -= (com_all - com_all[0:1, :, :])

        final_elements, final_coords_cart = [], []
        if "Target Only" not in super_mode and len(fw_indices) > 0:
            avg_fw_cart = np.mean(unwrappedCartAll[:, fw_indices, :], axis=0); fw_elems = elements[fw_indices]
            unique_fw_elems = []
            for el in fw_elems:
                if el not in unique_fw_elems: unique_fw_elems.append(el)
            for u_el in unique_fw_elems:
                idx = np.where(fw_elems == u_el)[0]; final_elements.extend([u_el] * len(idx)); final_coords_cart.extend(avg_fw_cart[idx])
                
        target_trajs_flat = unwrappedCartAll[:, active_target_indices, :].reshape(-1, 3) 
        final_elements.extend([targetElem] * len(target_trajs_flat)); final_coords_cart.extend(target_trajs_flat)
        
        base_cell = self.cell_data[idxCELL[sf]]; unique_final_elems, counts = [], []
        for el in final_elements:
            if not unique_final_elems or unique_final_elems[-1] != el: unique_final_elems.append(el); counts.append(1)
            else: counts[-1] += 1

        poscar_lines = [f"Superimposed AIMD Path | Frames: {sf+1} to {ef} | Target: {targetElem} (Idx: {idx_str})", "1.0"]
        for row in base_cell: poscar_lines.append(f"  {row[0]:16.8f}  {row[1]:16.8f}  {row[2]:16.8f}")
        poscar_lines.append("  " + "  ".join(unique_final_elems)); poscar_lines.append("  " + "  ".join(map(str, counts))); poscar_lines.append("Cartesian")
        for c in final_coords_cart:
            frac_wrapped = (np.array(c) @ np.linalg.inv(base_cell)) % 1.0; cart_wrapped = frac_wrapped @ base_cell
            poscar_lines.append(f"  {cart_wrapped[0]:16.8f}  {cart_wrapped[1]:16.8f}  {cart_wrapped[2]:16.8f}")

        fname, _ = QFileDialog.getSaveFileName(self, "Save Superimposed POSCAR", f"Superimposed_{targetElem}_{sf+1}to{ef}.vasp", "VASP POSCAR (*)")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f: f.write("\n".join(poscar_lines))
            QMessageBox.information(self, "Success", "Superimposed POSCAR saved successfully!")


    def export_density_chgcar(self):
        from pymatgen.core import Structure, Lattice
        from pymatgen.io.vasp import Chgcar

        pd = self.plot_data
        if not pd or 'time_ps_full' not in pd: return
        targetElem = self.superpose_element or self.cb_elem.currentText()
        if targetElem == "- Wait -": targetElem = ""
        idx_str = self.superpose_indices.strip(); sf = pd['startFrame'] - 1; ef = pd['endFrame']
        common_steps, idxXYZ, idxCELL = np.intersect1d(self.xyz_steps, self.cell_steps, return_indices=True)
        if len(common_steps) == 0: return
        
        hLine1 = self.xyz_headers[idxXYZ[0]] - 1; N_total = int(self.raw_xyz[hLine1 - 1].strip()); base_cell = self.cell_data[idxCELL[sf]]
        elements = [self.raw_xyz[hLine1 + 1 + i].strip().split()[0] for i in range(N_total) if len(self.raw_xyz[hLine1 + 1 + i].strip().split()) >= 4]
        numFrames = ef - sf
        rawCartFrames = np.zeros((numFrames, N_total, 3))
        for i_f, f in enumerate(range(sf, ef)):
            hLine = self.xyz_headers[idxXYZ[f]] - 1
            for i in range(N_total):
                pts = self.raw_xyz[hLine + 1 + i].strip().split()
                if len(pts) >= 4: rawCartFrames[i_f, i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]
        unwrappedCartAll, unwrap_diag = unwrap_trajectory(
            rawCartFrames, self.cell_data, [idxCELL[f] for f in range(sf, ef)])
        unwrap_warning = format_ambiguity_warning(unwrap_diag)
        if unwrap_warning:
            QMessageBox.warning(self, "PBC Warning", unwrap_warning)

        fw_indices = [i for i, el in enumerate(elements) if el != targetElem]
        if "Framework" in self.cb_com.currentText() and len(fw_indices) > 0:
            com_fw = np.mean(unwrappedCartAll[:, fw_indices, :], axis=1, keepdims=True); unwrappedCartAll -= (com_fw - com_fw[0:1, :, :])
        elif "All Atoms" in self.cb_com.currentText():
            com_all = np.mean(unwrappedCartAll, axis=1, keepdims=True); unwrappedCartAll -= (com_all - com_all[0:1, :, :])

        target_indices = [i for i, el in enumerate(elements) if el == targetElem]; num_targets = len(target_indices)
        if not idx_str or idx_str.lower() == 'all': sel_rel_idx = list(range(num_targets))
        else:
            sel_rel_idx = set()
            for part in idx_str.split(','):
                part = part.strip()
                if '-' in part:
                    try: s, e = map(int, part.split('-')); sel_rel_idx.update(range(s-1, e))
                    except Exception: pass
                else:
                    try: sel_rel_idx.add(int(part)-1)
                    except Exception: pass
            sel_rel_idx = sorted([i for i in sel_rel_idx if 0 <= i < num_targets])
        if not sel_rel_idx: return
        active_target_indices = [target_indices[i] for i in sel_rel_idx]

        target_trajs = unwrappedCartAll[:, active_target_indices, :]
        inv_base = np.linalg.inv(base_cell)
        frac_trajs = (target_trajs @ inv_base) % 1.0 
        flat_frac = frac_trajs.reshape(-1, 3)

        grid_base = 60
        cell_lens = np.linalg.norm(base_cell, axis=1)
        min_len = np.min(cell_lens)
        nx = max(30, int(np.round(grid_base * (cell_lens[0] / min_len))))
        ny = max(30, int(np.round(grid_base * (cell_lens[1] / min_len))))
        nz = max(30, int(np.round(grid_base * (cell_lens[2] / min_len))))

        H, _ = np.histogramdd(flat_frac, bins=(nx, ny, nz), range=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)])
        sigma_val = getattr(self, 'superpose_smoothing', 0.2)
        if HAS_SCIPY and sigma_val > 0:
            dx, dy, dz = cell_lens[0]/nx, cell_lens[1]/ny, cell_lens[2]/nz
            sigmas = (sigma_val / dx, sigma_val / dy, sigma_val / dz)
            H = gaussian_filter(H, sigma=sigmas, mode='wrap')

        total_atoms = len(active_target_indices)
        density_grid = (H / np.sum(H)) * total_atoms * np.abs(np.linalg.det(base_cell))

        pmg_lattice = Lattice(base_cell)
        avg_coords_cart = np.mean(unwrappedCartAll, axis=0)
        avg_frac = (avg_coords_cart @ inv_base) % 1.0
        pmg_struct = Structure(pmg_lattice, elements, avg_frac, coords_are_cartesian=False)
        
        fname, _ = QFileDialog.getSaveFileName(self, "Save Diffusion Channel CHGCAR", f"CHGCAR_Density_{targetElem}_{sf+1}to{ef}.vasp", "VASP CHGCAR (*)")
        if fname:
            Chgcar(pmg_struct, data={"total": density_grid}).write_file(fname)
            QMessageBox.information(self, "Success", "CHGCAR exported successfully with periodic grid aligned!")


    def export_data(self):
        pd = self.plot_data
        if not pd or 'time_ps_full' not in pd: return
        dlg = ExportDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted: return
        selected_idx = dlg.get_selected_indices()
        if not selected_idx: return
        
        if any(i in selected_idx for i in [4, 5]) and not pd.get('hasOut'): 
            QMessageBox.warning(self, "Warning", "Energy data (.out) is required for FEL/PCA exports.")
            return
            
        out_dir = QFileDialog.getExistingDirectory(self, "Select Directory")
        if not out_dir: return
        T = pd.get('Temp_K', 300)
        
        def get_density(x, y):
            if x is None or y is None or len(x) == 0 or len(y) == 0: return np.array([])
            H, xedges, yedges = np.histogram2d(x, y, bins=50)
            xidx = np.clip(np.digitize(x, xedges) - 1, 0, H.shape[0]-1)
            yidx = np.clip(np.digitize(y, yedges) - 1, 0, H.shape[1]-1)
            return H[xidx, yidx]
        
        try:
            for choice in selected_idx:
                if choice == 0:
                    with open(os.path.join(out_dir, '01_MD_MSD_and_Fits.txt'), 'w', encoding='utf-8') as f:
                        headers = [
                            "Time_Full(ps)", "MSD_Full(A^2)", "MSD_a_Full", "MSD_b_Full", "MSD_c_Full", "MSD_Col_Full",
                            "Time_Fit(ps)", "Fit_MSD_Total", "Fit_MSD_a", "Fit_MSD_b", "Fit_MSD_c", "Fit_MSD_Col"
                        ]
                        f.write("\t".join(headers) + "\n")
                        cols = [
                            pd['time_ps_full'], pd['msd_full'], pd['msd_a_full'], pd['msd_b_full'], pd['msd_c_full'], pd['msd_col_full'],
                            pd['time_ps_trunc'], pd['fit_msd_tot'], pd['fit_msd_a'], pd['fit_msd_b'], pd['fit_msd_c'], pd['fit_msd_col']
                        ]
                        for row in itertools.zip_longest(*cols, fillvalue=""):
                            f.write("\t".join([f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row]) + "\n")

                    if pd.get('msd_mode') == 'tamsd' and pd.get('tamsd_time') is not None:
                        with open(os.path.join(out_dir, '01b_MD_TAMSD_and_Fits.txt'), 'w', encoding='utf-8') as f:
                            headers = [
                                "Lag_Time(ps)", "TAMSD_Total(A^2)", "TAMSD_a", "TAMSD_b", "TAMSD_c", "TAMSD_Col",
                                "Fit_Total", "Fit_a", "Fit_b", "Fit_c", "Fit_Col"
                            ]
                            f.write("\t".join(headers) + "\n")
                            cols = [
                                pd['tamsd_time'], pd['tamsd_total'], pd['tamsd_a'], pd['tamsd_b'],
                                pd['tamsd_c'], pd['tamsd_col'],
                                pd['tamsd_fit_tot'], pd['tamsd_fit_a'], pd['tamsd_fit_b'],
                                pd['tamsd_fit_c'], pd['tamsd_fit_col']
                            ]
                            for row in zip(*cols):
                                f.write("\t".join([f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row]) + "\n")

                    diag = pd.get('fit_diagnostics') or {}
                    if diag.get('analysis_time_ps') is not None and len(diag.get('analysis_time_ps', [])) > 0:
                        with open(os.path.join(out_dir, '01c_MD_Local_Derivative.txt'), 'w', encoding='utf-8') as f:
                            f.write("Time(ps)\tMSD_selected(A^2)\tdMSD_dt(A^2/ps)\n")
                            for t_i, m_i, d_i in zip(diag['analysis_time_ps'], diag['analysis_msd'], diag['derivative']):
                                f.write(f"{t_i:.6f}\t{m_i:.6f}\t{d_i:.6f}\n")
                    if diag.get('fit_upper_pct') is not None and len(diag.get('fit_upper_pct', [])) > 0:
                        with open(os.path.join(out_dir, '01d_MD_Fit_R2_vs_UpperLimit.txt'), 'w', encoding='utf-8') as f:
                            f.write("UpperLimit_percent\tR2\n")
                            for p_i, r2_i in zip(diag['fit_upper_pct'], diag['fit_upper_r2']):
                                f.write(f"{p_i:.3f}\t{r2_i:.6f}\n")
                    if diag.get('block_msd_curves') is not None and diag.get('block_time_ps') is not None:
                        curves = diag['block_msd_curves']
                        with open(os.path.join(out_dir, '01e_MD_Block_MSD.txt'), 'w', encoding='utf-8') as f:
                            headers = ["Time(ps)"] + [f"Segment_{i+1}_MSD" for i in range(curves.shape[0])]
                            f.write("\t".join(headers) + "\n")
                            cols = [diag['block_time_ps']] + [curves[i] for i in range(curves.shape[0])]
                            for row in zip(*cols):
                                f.write("\t".join(f"{x:.6f}" for x in row) + "\n")

                elif choice == 1:
                    with open(os.path.join(out_dir, '02_MD_RMSD_and_Rg.txt'), 'w', encoding='utf-8') as f:
                        headers = ["Time_Full(ps)", "RMSD_Full", "RMSD_a_Full", "RMSD_b_Full", "RMSD_c_Full", "Rg_Full", "Rg_x_Full", "Rg_y_Full", "Rg_z_Full",
                                   "Time_Eq(ps)", "RMSD_Eq", "RMSD_a_Eq", "RMSD_b_Eq", "RMSD_c_Eq", "Rg_Eq", "Rg_x_Eq", "Rg_y_Eq", "Rg_z_Eq"]
                        f.write("\t".join(headers) + "\n")
                        cols = [pd['time_ps_full'], pd['rmsd_full'], pd['rmsd_a_full'], pd['rmsd_b_full'], pd['rmsd_c_full'], pd['rg_full'], pd['rgx_full'], pd['rgy_full'], pd['rgz_full'],
                                pd['time_ps_trunc'], pd['rmsd_trunc'], pd['rmsd_a_trunc'], pd['rmsd_b_trunc'], pd['rmsd_c_trunc'], pd['rg_trunc'], pd['rgx_trunc'], pd['rgy_trunc'], pd['rgz_trunc']]
                        for row in itertools.zip_longest(*cols, fillvalue=""):
                            f.write("\t".join([f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row]) + "\n")

                    if pd.get('msd_mode') == 'tamsd' and pd.get('tamsd_full_time') is not None:
                        with open(os.path.join(out_dir, '02b_MD_TARMSD.txt'), 'w', encoding='utf-8') as f:
                            headers = [
                                "Lag_Full(ps)", "TARMSD_Full_Total", "TARMSD_Full_a", "TARMSD_Full_b", "TARMSD_Full_c",
                                "Lag_Eq(ps)", "TARMSD_Eq_Total", "TARMSD_Eq_a", "TARMSD_Eq_b", "TARMSD_Eq_c"
                            ]
                            f.write("\t".join(headers) + "\n")
                            cols = [
                                pd['tamsd_full_time'], np.sqrt(np.maximum(pd['tamsd_full_total'], 0.0)),
                                np.sqrt(np.maximum(pd['tamsd_full_a'], 0.0)), np.sqrt(np.maximum(pd['tamsd_full_b'], 0.0)),
                                np.sqrt(np.maximum(pd['tamsd_full_c'], 0.0)),
                                pd['tamsd_time'], np.sqrt(np.maximum(pd['tamsd_total'], 0.0)),
                                np.sqrt(np.maximum(pd['tamsd_a'], 0.0)), np.sqrt(np.maximum(pd['tamsd_b'], 0.0)),
                                np.sqrt(np.maximum(pd['tamsd_c'], 0.0))
                            ]
                            for row in itertools.zip_longest(*cols, fillvalue=""):
                                f.write("\t".join([f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row]) + "\n")

                elif choice == 2:
                    with open(os.path.join(out_dir, '03_MD_RMSF.txt'), 'w', encoding='utf-8') as f:
                        headers = ["Atom_Index", "RMSF_Full", "RMSF_a_Full", "RMSF_b_Full", "RMSF_c_Full", 
                                   "RMSF_Eq", "RMSF_a_Eq", "RMSF_b_Eq", "RMSF_c_Eq"]
                        f.write("\t".join(headers) + "\n")
                        N_atoms = len(pd['rmsf_full'])
                        cols = [np.arange(1, N_atoms + 1), pd['rmsf_full'], pd['rmsf_a_full'], pd['rmsf_b_full'], pd['rmsf_c_full'],
                                pd['rmsf_trunc'], pd['rmsf_a_trunc'], pd['rmsf_b_trunc'], pd['rmsf_c_trunc']]
                        for row in zip(*cols):
                            f.write("\t".join([f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row]) + "\n")

                elif choice == 3:
                    with open(os.path.join(out_dir, '04_MD_PhysChem_and_Tensor_Report.txt'), 'w', encoding='utf-8') as f:
                        f.write("=== AIMD Physicochemical & 3D Tensor Report ===\n")
                        f.write(f"Temperature T:\t{T:.1f} K\n")
                        f.write(f"Start Frame (Eq.):\t{pd.get('startFrame', 1)}\n")
                        f.write(f"End Frame:\t{pd.get('endFrame', len(pd['time_ps_full']))}\n")
                        f.write("-" * 55 + "\n")
                        for k, v in self.metric_edits.items():
                            f.write(f"{k}\t{v.text()}\n")
                        f.write("\n=== 3D Diffusion Tensor Matrix D_ij (cm^2/s) ===\n")
                        for row in pd['D_tensor']:
                            f.write("\t".join([f"{x:.6e}" for x in row]) + "\n")
                        f.write("\n=== Eigenvalues (D1, D2, D3) & Principal Axis Eigenvectors ===\n")
                        for i in range(3):
                            v = pd['eig_vecs'][:, i]
                            f.write(f"Axis {i+1} (D={pd['eig_vals'][i]:.4e} cm^2/s):\t[{v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}]\n")

                        diag = pd.get('fit_diagnostics') or {}
                        if diag:
                            f.write("\n=== Fit Diagnostics (MSD / Diffusion) ===\n")
                            f.write(f"MSD mode:\t{diag.get('msd_mode')}\n")
                            f.write(f"Diffusion space:\t{diag.get('diffusion_space')} (d={diag.get('diffusion_dims')})\n")
                            f.write(f"Fit window (%):\t{diag.get('fit_lo_pct')} - {diag.get('fit_hi_pct')}\n")
                            win = diag.get('fit_window_time_ps')
                            if win and win[0] is not None:
                                f.write(f"Fit window (ps):\t{win[0]:.4f} - {win[1]:.4f}\n")
                            f.write(f"Fit R^2 (total):\t{diag.get('fit_r2_total', 0.0):.6f}\n")
                            f.write(f"Blocks requested / used:\t{diag.get('block_count_requested')} / {diag.get('block_count_used')}\n")
                            f.write(f"Block length (frames / ps):\t{diag.get('block_length_frames')} / {diag.get('block_length_ps', 0.0):.4f}\n")
                            bDs = diag.get('block_D_cm2_s')
                            if bDs is not None:
                                f.write(f"Block D mean (cm^2/s):\t{diag.get('block_D_mean'):.6e}\n")
                                f.write(f"Block D std (cm^2/s):\t{diag.get('block_D_std'):.6e}\n")
                                rsd = diag.get('block_D_rsd')
                                f.write(f"Block D RSD:\t{rsd if rsd is not None else 'N/A'}\n")
                                f.write("Block D values (cm^2/s):\t" + ", ".join(f"{v:.6e}" for v in bDs) + "\n")
                            if diag.get('block_note'):
                                f.write(f"Block note:\t{diag.get('block_note')}\n")

                elif choice == 4:
                    with open(os.path.join(out_dir, '05_MD_FEL_Landscapes.txt'), 'w', encoding='utf-8') as f:
                        headers = ["RMSD_Eq(A)", "Rg_Eq(A)", "Energy_Eq(eV)", "Dens_RMSD_E_Eq", "Dens_Rg_E_Eq",
                                   "RMSD_Full(A)", "Rg_Full(A)", "Energy_Full(eV)", "Dens_RMSD_E_Full", "Dens_Rg_E_Full"]
                        f.write("\t".join(headers) + "\n")
                        dens_rmsd_e_trunc = get_density(pd['rmsd_trunc'], pd['energies_trunc'])
                        dens_rg_e_trunc = get_density(pd['rg_trunc'], pd['energies_trunc'])
                        dens_rmsd_e_full = get_density(pd['rmsd_full'], pd['energies_full'])
                        dens_rg_e_full = get_density(pd['rg_full'], pd['energies_full'])
                        cols = [pd['rmsd_trunc'], pd['rg_trunc'], pd['energies_trunc'], dens_rmsd_e_trunc, dens_rg_e_trunc,
                                pd['rmsd_full'], pd['rg_full'], pd['energies_full'], dens_rmsd_e_full, dens_rg_e_full]
                        for row in itertools.zip_longest(*cols, fillvalue=""):
                            f.write("\t".join([f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row]) + "\n")

                elif choice == 5:
                    with open(os.path.join(out_dir, '06_MD_PCA_Landscapes.txt'), 'w', encoding='utf-8') as f:
                        headers = ["PC1_Eq", "PC2_Eq", "Energy_Eq(eV)", "Dens_PC1_E_Eq", "Dens_PC2_E_Eq", "Dens_PC1_PC2_Eq",
                                   "PC1_Full", "PC2_Full", "Energy_Full(eV)", "Dens_PC1_E_Full", "Dens_PC2_E_Full", "Dens_PC1_PC2_Full"]
                        f.write("\t".join(headers) + "\n")
                        dens_pc1_e_trunc = get_density(pd['pc1_trunc'], pd['energies_trunc'])
                        dens_pc2_e_trunc = get_density(pd['pc2_trunc'], pd['energies_trunc'])
                        dens_pc1_pc2_trunc = get_density(pd['pc1_trunc'], pd['pc2_trunc'])
                        dens_pc1_e_full = get_density(pd['pc1_full'], pd['energies_full'])
                        dens_pc2_e_full = get_density(pd['pc2_full'], pd['energies_full'])
                        dens_pc1_pc2_full = get_density(pd['pc1_full'], pd['pc2_full'])
                        cols = [pd['pc1_trunc'], pd['pc2_trunc'], pd['energies_trunc'], dens_pc1_e_trunc, dens_pc2_e_trunc, dens_pc1_pc2_trunc,
                                pd['pc1_full'], pd['pc2_full'], pd['energies_full'], dens_pc1_e_full, dens_pc2_e_full, dens_pc1_pc2_full]
                        for row in itertools.zip_longest(*cols, fillvalue=""):
                            f.write("\t".join([f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row]) + "\n")
                            
                elif choice == 6:
                    mode = self.last_mode
                    with open(os.path.join(out_dir, '07_MD_Current_Preview_Info.txt'), 'w', encoding='utf-8') as f:
                        f.write(f"Active Preview Mode Plotted: {mode}\n")

                elif choice == 7:
                    with open(os.path.join(out_dir, '08_MD_VACF_and_VDOS.txt'), 'w', encoding='utf-8') as f:
                        f.write("=== Part 1: Velocity Autocorrelation Function (VACF) ===\n")
                        f.write("Lag_Time(ps)\tNormalized_VACF\n")
                        for t_v, v_val in zip(pd['time_vacf_ps'], pd['vacf']):
                            f.write(f"{t_v:.6f}\t{v_val:.6f}\n")
                        f.write("\n=== Part 2: Vibrational Density of States (VDOS) ===\n")
                        f.write("Wavenumber(cm^-1)\tVDOS(arb_units)\n")
                        for w, v in zip(pd['freq_cm'], pd['vdos']):
                            f.write(f"{w:.4f}\t{v:.6e}\n")

                elif choice == 8:
                    if pd.get('cage_results') is not None:
                        cage_res = pd['cage_results']
                        with open(os.path.join(out_dir, '09_MD_Coordination_Cage_Hopping.txt'), 'w', encoding='utf-8') as f:
                            f.write(f"=== Part 1: Coordination Cage Transition Probability Matrix [{cage_res.get('anion_target')}] ===\n")
                            f.write("Source\\Target\t" + "\t".join(cage_res['state_names']) + "\n")
                            for i, row in enumerate(cage_res['trans_prob']):
                                f.write(cage_res['state_names'][i] + "\t" + "\t".join([f"{x:.4f}" for x in row]) + "\n")
                            f.write("\n=== Part 2: Mean Residence Lifetimes (ps) ===\n")
                            for k, v in cage_res['mean_lifetimes'].items():
                                f.write(f"{k}\t{v:.4f}\n")

            QMessageBox.information(self, "Success", "Selected data exported successfully for Origin!")
        except Exception as e: 
            QMessageBox.critical(self, "Error", f"Export failed: {str(e)}")
