import numpy as np

from comppost_core.pbc import (
    COM_DRIFT_MODES,
    format_ambiguity_warning,
    minimum_image_fractional,
    remove_com_drift,
    unwrap_trajectory,
)
from comppost_core.cancellation import ComputeCancelled
from comppost_core.worker import ComputeWorker

try:
    from scipy.spatial import ConvexHull
    HAS_HULL = True
except ImportError:
    HAS_HULL = False


def unwrap_trajectory_cartesian(raw_cart_all, cell_data, idx_cell):
    """兼容旧接口：返回展开后的连续笛卡尔坐标。

    实现统一在 :func:`comppost_core.pbc.unwrap_trajectory`（相邻帧最近像 +
    累积，倾斜晶胞下按笛卡尔最短像搜索）。需要“接近半盒”诊断的调用方请
    直接使用该函数。
    """
    unwrapped, _diagnostics = unwrap_trajectory(raw_cart_all, cell_data, idx_cell)
    return unwrapped


class PolyStrainWorker(ComputeWorker):

    result_contract = "PolyStrain"

    def __init__(self, p):
        super().__init__()
        self.p = p

    def run(self):
        try:
            self.progress.emit("🔄 Extracting coordinates & unwrapping PBC...")
            hLine1 = self.p['xyz_headers'][0] - 1
            N_total = int(self.p['raw_xyz'][hLine1 - 1].strip())

            all_elems = [self.p['raw_xyz'][hLine1 + 1 + i].split()[0] for i in range(N_total)]
            target_elem = self.p['targetElem']
            ligand_filter = self.p['ligandElem']
            poly_cutoff = self.p['polyCutoff']
            dt_ps = self.p['dt_fs'] / 1000.0

            targetIndices = [i for i, el in enumerate(all_elems) if el == target_elem]
            if not targetIndices:
                raise ValueError(f"Target cation [{target_elem}] not found in trajectory.")

            if ligand_filter == "All Ligands":
                ligandIndices = [i for i in range(N_total) if i not in targetIndices]
            else:
                ligandIndices = [i for i, el in enumerate(all_elems) if el == ligand_filter and i not in targetIndices]

            if len(ligandIndices) < 4:
                raise ValueError(f"Insufficient ligands [{ligand_filter}] to construct 3D polyhedral hulls.")

            numFrames = len(self.p['idxXYZ'])
            rawCartAll = np.zeros((numFrames, N_total, 3))
            
            for f in range(numFrames):
                if self.isInterruptionRequested():
                    return
                hLine = self.p['xyz_headers'][self.p['idxXYZ'][f]] - 1
                for i in range(N_total):
                    pts = self.p['raw_xyz'][hLine + 1 + i].strip().split()
                    if len(pts) >= 4:
                        rawCartAll[f, i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]

            # 周期性边界还原展开（相邻帧最近像 + 累积，见 comppost_core.pbc）
            unwrappedCartAll, unwrap_diag = unwrap_trajectory(
                rawCartAll, self.p['cell_data'], self.p['idxCELL'],
                cancel_check=self.isInterruptionRequested,
            )
            unwrap_warning = format_ambiguity_warning(unwrap_diag)
            if unwrap_warning:
                self.progress.emit("⚠️ " + unwrap_warning)

            com_mode = self.p.get('comMode', 'None') or 'None'
            if com_mode not in COM_DRIFT_MODES:
                raise ValueError(f"Unknown COM drift mode [{com_mode}].")
            framework_indices = None
            if "Framework" in com_mode:
                framework_indices = [i for i in range(N_total) if i not in targetIndices]
                if not framework_indices:
                    raise ValueError(
                        "COM drift mode 'Fix Framework Drift' requires at least one "
                        "non-target (framework) atom in the trajectory.")
            unwrappedCartAll = remove_com_drift(
                unwrappedCartAll, com_mode, framework_indices=framework_indices)

            self.progress.emit("📦 Solving instantaneous convex hulls and strain tensors...")
            time_ps = np.arange(numFrames) * dt_ps
            
            unwrappedTargetCart = unwrappedCartAll[:, targetIndices, :]
            disp_vecs = unwrappedTargetCart - unwrappedTargetCart[0:1, :, :]
            dist_time_all = np.linalg.norm(disp_vecs, axis=2)

            vol_time_all = np.zeros((numFrames, len(targetIndices)))
            area_time_all = np.zeros((numFrames, len(targetIndices)))
            sphericity_all = np.zeros((numFrames, len(targetIndices)))
            baur_distortion_all = np.zeros((numFrames, len(targetIndices)))
            cn_all = np.zeros((numFrames, len(targetIndices)), dtype=int)

            site_v0 = np.zeros(len(targetIndices))
            hull_failure_count = 0
            tensor_J_all = np.full((numFrames, len(targetIndices)), np.nan)
            tensor_vol_strain_all = np.full_like(tensor_J_all, np.nan)
            tensor_shear_all = np.full_like(tensor_J_all, np.nan)
            tensor_principal_all = np.full((numFrames, len(targetIndices), 3), np.nan)
            rotation_angle_all = np.full_like(tensor_J_all, np.nan)
            non_affine_all = np.full_like(tensor_J_all, np.nan)
            bond_angle_std_all = np.full_like(tensor_J_all, np.nan)
            bond_length_mean_all = np.full_like(tensor_J_all, np.nan)
            strain_failure_count = 0

            # Reference ligand vectors (frame 0) for deformation-gradient strain.
            ref_cell = np.asarray(self.p['cell_data'][self.p['idxCELL'][0]], dtype=float)
            ref_inv = np.linalg.inv(ref_cell)
            ref_ligands = []
            ref_vectors = []
            for c_global_idx in targetIndices:
                c_frac0 = rawCartAll[0, c_global_idx, :] @ ref_inv
                lig_idx_list, vec_list = [], []
                for l_idx in ligandIndices:
                    l_frac0 = rawCartAll[0, l_idx, :] @ ref_inv
                    delta_f = minimum_image_fractional(l_frac0 - c_frac0, ref_cell)
                    cart_vec = delta_f @ ref_cell
                    if np.linalg.norm(cart_vec) <= poly_cutoff:
                        lig_idx_list.append(l_idx)
                        vec_list.append(cart_vec)
                ref_ligands.append(lig_idx_list)
                ref_vectors.append(
                    np.asarray(vec_list, dtype=float) if vec_list else None)

            for f in range(numFrames):
                if self.isInterruptionRequested():
                    return
                L = self.p['cell_data'][self.p['idxCELL'][f]]
                invL = np.linalg.inv(L)

                for c_local_idx, c_global_idx in enumerate(targetIndices):
                    c_pos = rawCartAll[f, c_global_idx, :]
                    c_frac = c_pos @ invL

                    cluster_pts = []
                    bond_dists = []
                    bond_vecs = []
                    all_vectors = {}
                    bonded_ligands = set()
                    for l_idx in ligandIndices:
                        l_frac = rawCartAll[f, l_idx, :] @ invL
                        delta_f = minimum_image_fractional(l_frac - c_frac, L)
                        cart_vec = delta_f @ L
                        all_vectors[l_idx] = cart_vec
                        dist = np.linalg.norm(cart_vec)
                        if dist <= poly_cutoff:
                            cluster_pts.append(c_pos + cart_vec)
                            bond_dists.append(dist)
                            bond_vecs.append(cart_vec)
                            bonded_ligands.add(l_idx)

                    cn = len(cluster_pts)
                    cn_all[f, c_local_idx] = cn
                    if cn >= 2:
                        vecs = np.asarray(bond_vecs, dtype=float)
                        norms = np.linalg.norm(vecs, axis=1)
                        valid_norm = norms > 1e-12
                        if int(np.sum(valid_norm)) >= 2:
                            unit = vecs[valid_norm] / norms[valid_norm, None]
                            cos_ang = np.clip(unit @ unit.T, -1.0, 1.0)
                            tri = np.triu_indices(len(unit), 1)
                            angles = np.degrees(np.arccos(cos_ang[tri]))
                            bond_angle_std_all[f, c_local_idx] = float(np.std(angles))
                            bond_length_mean_all[f, c_local_idx] = float(
                                np.mean(norms[valid_norm]))

                    # Deformation gradient using reference/current ligands that
                    # remain bonded in both frames (tolerates ligand exchange).
                    ref_vecs = ref_vectors[c_local_idx]
                    ref_ligs = ref_ligands[c_local_idx]
                    if ref_vecs is not None and len(ref_ligs) >= 3:
                        ref_index = {l_idx: k for k, l_idx in enumerate(ref_ligs)}
                        common = [l_idx for l_idx in ref_ligs if l_idx in bonded_ligands]
                        if len(common) >= 3:
                            try:
                                ref_common = ref_vecs[[ref_index[l_idx] for l_idx in common]]
                                curr_common = np.asarray(
                                    [all_vectors[l_idx] for l_idx in common], dtype=float)
                                if (np.linalg.matrix_rank(ref_common) >= 3
                                        and np.linalg.matrix_rank(curr_common) >= 3):
                                    F = (np.linalg.pinv(ref_common) @ curr_common).T
                                    J = float(np.linalg.det(F))
                                    tensor_J_all[f, c_local_idx] = J
                                    tensor_vol_strain_all[f, c_local_idx] = J - 1.0
                                    C = F.T @ F
                                    eigvals = np.linalg.eigvalsh(C)
                                    stretches = np.sqrt(np.maximum(eigvals, 0.0))
                                    eng = stretches - 1.0
                                    tensor_principal_all[f, c_local_idx] = np.sort(eng)[::-1]
                                    tensor_shear_all[f, c_local_idx] = np.sqrt(max(
                                        0.0,
                                        np.sum(eng ** 2) - np.sum(eng) ** 2 / 3.0))
                                    U, _sing, Vt = np.linalg.svd(F)
                                    R = U @ Vt
                                    if np.linalg.det(R) < 0:
                                        U[:, -1] *= -1
                                        R = U @ Vt
                                    rotation_angle_all[f, c_local_idx] = np.degrees(
                                        np.arccos(np.clip(
                                            (np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
                                    residual = curr_common - ref_common @ F.T
                                    ref_scale = float(np.mean(
                                        np.linalg.norm(ref_common, axis=1)))
                                    if ref_scale > 1e-12:
                                        non_affine_all[f, c_local_idx] = float(
                                            np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))
                                            / ref_scale)
                            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                                strain_failure_count += 1
                    
                    if cn >= 4 and HAS_HULL:
                        try:
                            hull = ConvexHull(cluster_pts)
                            vol = hull.volume
                            area = hull.area
                            sphericity = (np.pi**(1/3)) * ((6.0 * vol)**(2/3)) / area if area > 1e-4 else 0.0
                            
                            vol_time_all[f, c_local_idx] = vol
                            area_time_all[f, c_local_idx] = area
                            sphericity_all[f, c_local_idx] = sphericity

                            if f == 0:
                                site_v0[c_local_idx] = vol

                            b_arr = np.array(bond_dists)
                            b_mean = np.mean(b_arr)
                            baur_d = np.mean(np.abs(b_arr - b_mean)) / b_mean if b_mean > 1e-4 else 0.0
                            baur_distortion_all[f, c_local_idx] = baur_d
                        except Exception:
                            hull_failure_count += 1

            mean_vol_t = np.mean(vol_time_all, axis=1)
            std_vol_t = np.std(vol_time_all, axis=1)
            mean_sphericity_t = np.mean(sphericity_all, axis=1)
            mean_baur_t = np.mean(baur_distortion_all, axis=1)

            def _nan_row_mean(arr):
                out = np.full(arr.shape[0], np.nan)
                for row_idx, row in enumerate(arr):
                    valid = np.isfinite(row)
                    if np.any(valid):
                        out[row_idx] = float(np.mean(row[valid]))
                return out

            mean_tensor_vol_strain_t = _nan_row_mean(tensor_vol_strain_all)
            mean_tensor_shear_t = _nan_row_mean(tensor_shear_all)
            mean_rotation_angle_t = _nan_row_mean(rotation_angle_all)
            mean_tensor_J_t = _nan_row_mean(tensor_J_all)
            mean_tensor_principal_strain_t = np.column_stack([
                _nan_row_mean(tensor_principal_all[:, :, k]) for k in range(3)
            ])
            mean_non_affine_t = _nan_row_mean(non_affine_all)
            mean_bond_angle_std_t = _nan_row_mean(bond_angle_std_all)
            mean_bond_length_t = _nan_row_mean(bond_length_mean_all)
            site_tensor_shear_mean = np.array([
                float(np.mean(vals[np.isfinite(vals)]))
                if np.any(np.isfinite(vals)) else 0.0
                for vals in tensor_shear_all.T
            ])
            site_rotation_mean = np.array([
                float(np.mean(vals[np.isfinite(vals)]))
                if np.any(np.isfinite(vals)) else 0.0
                for vals in rotation_angle_all.T
            ])
            n_sites_poly = len(targetIndices)
            site_volume_corr = np.eye(n_sites_poly)
            if n_sites_poly > 1:
                for a in range(n_sites_poly):
                    for b in range(a + 1, n_sites_poly):
                        valid = (vol_time_all[:, a] > 0) & (vol_time_all[:, b] > 0)
                        if np.sum(valid) >= 3:
                            x_a = vol_time_all[valid, a]
                            x_b = vol_time_all[valid, b]
                            if np.std(x_a) > 1e-9 and np.std(x_b) > 1e-9:
                                c_ab = float(np.corrcoef(x_a, x_b)[0, 1])
                                site_volume_corr[a, b] = c_ab
                                site_volume_corr[b, a] = c_ab
                mean_inter_site_corr = float(np.mean(
                    site_volume_corr[np.triu_indices(n_sites_poly, 1)]))
            else:
                mean_inter_site_corr = 0.0

            v0_ensemble = np.mean(site_v0[site_v0 > 0]) if np.any(site_v0 > 0) else mean_vol_t[0]
            vol_strain_t = (mean_vol_t - v0_ensemble) / v0_ensemble * 100.0
            shear_strain_t = np.abs(mean_vol_t - v0_ensemble) / v0_ensemble * 50.0

            valid_mask = vol_time_all > 0
            all_dist_flat = dist_time_all[valid_mask]
            all_vol_flat = vol_time_all[valid_mask]
            
            r_corr = 0.0
            slope_dv_dd = 0.0
            if len(all_dist_flat) > 2:
                cov = np.cov(all_dist_flat, all_vol_flat)
                std_d = np.std(all_dist_flat)
                std_v = np.std(all_vol_flat)
                if std_d > 1e-6 and std_v > 1e-6:
                    r_corr = cov[0, 1] / (std_d * std_v)
                    p_fit = np.polyfit(all_dist_flat, all_vol_flat, 1)
                    slope_dv_dd = p_fit[0]

            self.progress.emit("🔊 Analyzing breathing modes via FFT...")
            if hull_failure_count:
                self.progress.emit(
                    f"⚠️ Skipped {hull_failure_count} frame/site convex-hull failures.")
            if strain_failure_count:
                self.progress.emit(
                    f"⚠️ Skipped {strain_failure_count} frame/site strain-tensor failures.")
            if numFrames > 10 and dt_ps > 0:
                v_fluct = mean_vol_t - np.mean(mean_vol_t)
                window = np.hanning(len(v_fluct))
                v_fft = np.abs(np.fft.rfft(v_fluct * window))
                freq_thz = np.fft.rfftfreq(len(v_fluct), d=dt_ps)
                freq_wavenumber = freq_thz * 33.356
            else:
                freq_wavenumber, v_fft = np.array([0]), np.array([0])

            result = {
                'time_ps': time_ps,
                'mean_vol_t': mean_vol_t,
                'std_vol_t': std_vol_t,
                'vol_strain_t': vol_strain_t,
                'shear_strain_t': shear_strain_t,
                'mean_sphericity_t': mean_sphericity_t,
                'mean_baur_t': mean_baur_t,
                'mean_tensor_J_t': mean_tensor_J_t,
                'mean_tensor_vol_strain_t': mean_tensor_vol_strain_t,
                'mean_tensor_shear_t': mean_tensor_shear_t,
                'mean_tensor_principal_strain_t': mean_tensor_principal_strain_t,
                'mean_rotation_angle_t': mean_rotation_angle_t,
                'mean_non_affine_t': mean_non_affine_t,
                'mean_bond_angle_std_t': mean_bond_angle_std_t,
                'mean_bond_length_t': mean_bond_length_t,
                'tensor_J_all': tensor_J_all,
                'tensor_vol_strain_all': tensor_vol_strain_all,
                'tensor_shear_all': tensor_shear_all,
                'tensor_principal_strain_all': tensor_principal_all,
                'rotation_angle_all': rotation_angle_all,
                'site_tensor_shear_mean': site_tensor_shear_mean,
                'site_rotation_mean': site_rotation_mean,
                'non_affine_all': non_affine_all,
                'bond_angle_std_all': bond_angle_std_all,
                'bond_length_mean_all': bond_length_mean_all,
                'site_volume_corr': site_volume_corr,
                'mean_inter_site_corr': mean_inter_site_corr,
                'vol_time_all': vol_time_all,
                'dist_time_all': dist_time_all,
                'all_dist_flat': all_dist_flat,
                'all_vol_flat': all_vol_flat,
                'r_corr_dv': r_corr,
                'slope_dv_dd': slope_dv_dd,
                'site_v0': site_v0,
                'freq_cm': freq_wavenumber,
                'breathing_fft': v_fft,
                'targetElem': target_elem,
                'ligandElem': ligand_filter,
                'targetIndices': targetIndices,
                'unwrap_diagnostics': unwrap_diag,
                'metadata': {
                    'startFrame': self.p.get('startFrame', 1),
                    'endFrame': self.p.get('endFrame', numFrames),
                    'n_frames': int(numFrames),
                    'dt_fs': float(self.p.get('dt_fs', 0.0)),
                    'polyCutoff': float(self.p.get('polyCutoff', 0.0)),
                    'com_mode': com_mode,
                    'com_reference_frame': 0,
                    'com_framework_atom_count': (
                        len(framework_indices) if framework_indices is not None else None),
                    'com_all_atom_count': (N_total if com_mode == 'Fix All Atoms Drift' else None),
                    'hull_failure_count': int(hull_failure_count),
                    'strain_failure_count': int(strain_failure_count),
                    'strain_reference_frame': 0,
                },
            }
            self.progress.emit("✅ Dynamic polyhedral analysis complete!")
            self.publish_result(result)
        except ComputeCancelled:
            return
        except Exception as e:
            self.error.emit(f"Calculation failed: {str(e)}")
