import numpy as np

from comppost_core.worker import ComputeWorker

try:
    from scipy.spatial import ConvexHull
    HAS_HULL = True
except ImportError:
    HAS_HULL = False

def unwrap_trajectory_cartesian(raw_cart_all, cell_data, idx_cell):
    """把周期性轨迹还原为连续（展开）的笛卡尔坐标。

    逐帧取相邻两帧位移的**最小像**，并累加到上一帧的**展开**坐标上，从而在
    粒子跨越周期边界时保持轨迹连续。

    关键点：累加基准必须是上一帧的展开坐标 ``unwrapped_frac``，而不是上一帧的
    原始（已回卷）坐标 ``prev_raw_frac``。若用后者，粒子跨过边界后展开历史会被
    丢弃，位移与体积分析随之失真。

    Parameters
    ----------
    raw_cart_all : (n_frames, n_atoms, 3) array
        逐帧原始笛卡尔坐标（可含越界值）。
    cell_data : sequence of (3, 3) array
        所有出现过的晶格矩阵。
    idx_cell : sequence of int
        每帧对应的 ``cell_data`` 下标。

    Returns
    -------
    (n_frames, n_atoms, 3) ndarray
        展开后的连续笛卡尔坐标。
    """
    raw_cart_all = np.asarray(raw_cart_all, dtype=float)
    n_frames = raw_cart_all.shape[0]
    unwrapped_cart = np.zeros_like(raw_cart_all)
    prev_raw_frac = None
    unwrapped_frac = None

    for f in range(n_frames):
        L = np.asarray(cell_data[idx_cell[f]], dtype=float)
        inv_l = np.linalg.inv(L)
        curr_frac = raw_cart_all[f] @ inv_l

        if f == 0:
            unwrapped_frac = curr_frac.copy()
            unwrapped_cart[0] = raw_cart_all[0].copy()
        else:
            delta_f = curr_frac - prev_raw_frac
            delta_f -= np.round(delta_f)
            unwrapped_frac = unwrapped_frac + delta_f
            unwrapped_cart[f] = unwrapped_frac @ L

        prev_raw_frac = curr_frac.copy()

    return unwrapped_cart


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
                hLine = self.p['xyz_headers'][self.p['idxXYZ'][f]] - 1
                for i in range(N_total):
                    pts = self.p['raw_xyz'][hLine + 1 + i].strip().split()
                    if len(pts) >= 4:
                        rawCartAll[f, i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]

            # 周期性边界还原展开（逻辑见模块级 unwrap_trajectory_cartesian，便于单元测试）
            unwrappedCartAll = unwrap_trajectory_cartesian(
                rawCartAll, self.p['cell_data'], self.p['idxCELL']
            )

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

            for f in range(numFrames):
                L = self.p['cell_data'][self.p['idxCELL'][f]]
                invL = np.linalg.inv(L)

                for c_local_idx, c_global_idx in enumerate(targetIndices):
                    c_pos = rawCartAll[f, c_global_idx, :]
                    c_frac = c_pos @ invL
                    
                    cluster_pts = []
                    bond_dists = []
                    for l_idx in ligandIndices:
                        l_frac = rawCartAll[f, l_idx, :] @ invL
                        delta_f = l_frac - c_frac
                        delta_f -= np.round(delta_f)
                        cart_vec = delta_f @ L
                        dist = np.linalg.norm(cart_vec)
                        if dist <= poly_cutoff:
                            cluster_pts.append(c_pos + cart_vec)
                            bond_dists.append(dist)

                    cn = len(cluster_pts)
                    cn_all[f, c_local_idx] = cn
                    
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
                            pass

            mean_vol_t = np.mean(vol_time_all, axis=1)
            std_vol_t = np.std(vol_time_all, axis=1)
            mean_sphericity_t = np.mean(sphericity_all, axis=1)
            mean_baur_t = np.mean(baur_distortion_all, axis=1)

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
                'targetIndices': targetIndices
            }
            self.progress.emit("✅ Dynamic polyhedral analysis complete!")
            self.publish_result(result)
        except Exception as e:
            self.error.emit(f"Calculation failed: {str(e)}")