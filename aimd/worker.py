import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

try:
    from scipy.spatial import ConvexHull
    HAS_HULL = True
except ImportError:
    HAS_HULL = False

class AIMDCalcWorker(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, p):
        super().__init__()
        self.p = p

    def run(self):
        try:
            self.progress.emit("🔄 正在提取坐标并进行周期边界展开 (Unwrap)...")
            hLine1 = self.p['xyz_headers'][0] - 1
            
            N_total = 0
            for back in range(1, 4):
                if hLine1 - back >= 0:
                    txt = self.p['raw_xyz'][hLine1 - back].strip()
                    if txt.isdigit():
                        N_total = int(txt)
                        break
            if N_total == 0:
                raise ValueError("无法解析 XYZ 轨迹文件的原子总数！")

            targetIndices, frameworkIndices = [], []
            for i in range(N_total):
                pts = self.p['raw_xyz'][hLine1 + 1 + i].strip().split()
                if len(pts) >= 4:
                    if pts[0] == self.p['targetElem']:
                        targetIndices.append(i)
                    else:
                        frameworkIndices.append(i)

            if not targetIndices:
                raise ValueError(f"未在轨迹中找到目标元素 [{self.p['targetElem']}] 的原子！")

            numFrames = len(self.p['idxXYZ'])
            rawCartAll = np.zeros((numFrames, N_total, 3))
            
            for f in range(numFrames):
                hLine = self.p['xyz_headers'][self.p['idxXYZ'][f]] - 1
                for i in range(N_total):
                    pts = self.p['raw_xyz'][hLine + 1 + i].strip().split()
                    if len(pts) >= 4:
                        rawCartAll[f, i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]

            # 周期性边界还原展开 (Minimum Image Convention)
            unwrappedCartAll = np.zeros_like(rawCartAll)
            prevRawFrac = np.zeros((N_total, 3))

            for f in range(numFrames):
                L = self.p['cell_data'][self.p['idxCELL'][f]]
                invL = np.linalg.inv(L)
                currFrac = rawCartAll[f] @ invL

                if f == 0:
                    unwrappedFrac = currFrac.copy()
                    unwrappedCartAll[0] = rawCartAll[0].copy()
                else:
                    deltaF = currFrac - prevRawFrac
                    deltaF = deltaF - np.round(deltaF)
                    unwrappedFrac = unwrappedFrac + deltaF
                    unwrappedCartAll[f] = unwrappedFrac @ L
                    
                prevRawFrac = currFrac.copy()

            # 质心漂移校正 (COM Fix)
            self.progress.emit("🔄 正在执行质心漂移校正 (COM Fix)...")
            if "Framework" in self.p['comMode'] and frameworkIndices:
                com_fw = np.mean(unwrappedCartAll[:, frameworkIndices, :], axis=1, keepdims=True)
                unwrappedCartAll -= (com_fw - com_fw[0:1, :, :])
            elif "All Atoms" in self.p['comMode']:
                com_all = np.mean(unwrappedCartAll, axis=1, keepdims=True)
                unwrappedCartAll -= (com_all - com_all[0:1, :, :])

            # 提取目标原子轨迹
            self.progress.emit("📊 正在计算各向异性扩散与协同输运矩阵 (Tracer/Collective MSD)...")
            unwrappedCart = unwrappedCartAll[:, targetIndices, :]  # (numFrames, N_tgt, 3)
            N_tgt = len(targetIndices)
            time_ps_full = np.arange(numFrames) * self.p['dt_fs'] / 1000.0
            
            # 晶轴单位矢量
            L0 = self.p['cell_data'][self.p['idxCELL'][0]]
            va, vb, vc = L0[0, :], L0[1, :], L0[2, :]
            ua = va / np.linalg.norm(va)
            ub = vb / np.linalg.norm(vb)
            uc = vc / np.linalg.norm(vc)

            # 单粒子位移张量
            disp = unwrappedCart - unwrappedCart[0:1, :, :]
            disp_a = np.sum(disp * ua, axis=2)
            disp_b = np.sum(disp * ub, axis=2)
            disp_c = np.sum(disp * uc, axis=2)

            # 单粒子示踪 MSD (Tracer MSD, 单位: Å²)
            msd_full = np.mean(np.sum(disp**2, axis=2), axis=1)
            msd_a_full = np.mean(disp_a**2, axis=1)
            msd_b_full = np.mean(disp_b**2, axis=1)
            msd_c_full = np.mean(disp_c**2, axis=1)

            # 集体电荷质心位移与集体 MSD
            disp_collective = np.sum(disp, axis=1)
            msd_collective_full = np.sum(disp_collective**2, axis=1) / N_tgt

            rmsd_full = np.sqrt(np.maximum(0.0, msd_full))
            rmsd_a_full = np.sqrt(np.maximum(0.0, msd_a_full))
            rmsd_b_full = np.sqrt(np.maximum(0.0, msd_b_full))
            rmsd_c_full = np.sqrt(np.maximum(0.0, msd_c_full))

            # RMSF (Å)
            meanPos_full = np.mean(unwrappedCart, axis=0, keepdims=True)
            fluct = unwrappedCart - meanPos_full
            fluct_a = np.sum(fluct * ua, axis=2)
            fluct_b = np.sum(fluct * ub, axis=2)
            fluct_c = np.sum(fluct * uc, axis=2)
            
            rmsf_full = np.sqrt(np.mean(np.sum(fluct**2, axis=2), axis=0))
            rmsf_a_full = np.sqrt(np.mean(fluct_a**2, axis=0))
            rmsf_b_full = np.sqrt(np.mean(fluct_b**2, axis=0))
            rmsf_c_full = np.sqrt(np.mean(fluct_c**2, axis=0))

            # 回转半径 Rg (Å)
            cm_full = np.mean(unwrappedCart, axis=1, keepdims=True)
            delta_cm = unwrappedCart - cm_full
            rg_full = np.sqrt(np.mean(np.sum(delta_cm**2, axis=2), axis=1))
            rgx_full = np.sqrt(np.mean(delta_cm[:, :, 0]**2, axis=1))
            rgy_full = np.sqrt(np.mean(delta_cm[:, :, 1]**2, axis=1))
            rgz_full = np.sqrt(np.mean(delta_cm[:, :, 2]**2, axis=1))

            # 平衡分析区间截取
            start_f = max(0, self.p['startFrame'] - 1)
            end_f = self.p['endFrame']
            idx_range = slice(start_f, end_f)
            
            time_ps_trunc = time_ps_full[idx_range]
            msd_trunc = msd_full[idx_range]
            msd_a_trunc = msd_a_full[idx_range]
            msd_b_trunc = msd_b_full[idx_range]
            msd_c_trunc = msd_c_full[idx_range]
            msd_collective_trunc = msd_collective_full[idx_range]
            
            rmsd_trunc = rmsd_full[idx_range]
            rmsd_a_trunc = rmsd_a_full[idx_range]
            rmsd_b_trunc = rmsd_b_full[idx_range]
            rmsd_c_trunc = rmsd_c_full[idx_range]
            
            rg_trunc = rg_full[idx_range]
            rgx_trunc = rgx_full[idx_range]
            rgy_trunc = rgy_full[idx_range]
            rgz_trunc = rgz_full[idx_range]

            unwrappedCart_trunc = unwrappedCart[idx_range, :, :]
            meanPos_trunc = np.mean(unwrappedCart_trunc, axis=0, keepdims=True)
            fluct_t = unwrappedCart_trunc - meanPos_trunc
            rmsf_trunc = np.sqrt(np.mean(np.sum(fluct_t**2, axis=2), axis=0))
            rmsf_a_trunc = np.sqrt(np.mean((np.sum(fluct_t * ua, axis=2))**2, axis=0))
            rmsf_b_trunc = np.sqrt(np.mean((np.sum(fluct_t * ub, axis=2))**2, axis=0))
            rmsf_c_trunc = np.sqrt(np.mean((np.sum(fluct_t * uc, axis=2))**2, axis=0))

            # 线性回归拟合与 Haven Ratio 求解
            fit_msd_tot = np.zeros(len(time_ps_trunc))
            fit_msd_a = np.zeros(len(time_ps_trunc))
            fit_msd_b = np.zeros(len(time_ps_trunc))
            fit_msd_c = np.zeros(len(time_ps_trunc))
            fit_msd_col = np.zeros(len(time_ps_trunc))
            
            D_tot, D_a, D_b, D_c, D_sigma = 0.0, 0.0, 0.0, 0.0, 0.0
            Haven_Ratio = 1.0
            Alpha, Visc_cP = 0.0, 0.0
            
            if len(time_ps_trunc) > 2:
                P_tot = np.polyfit(time_ps_trunc, msd_trunc, 1)
                fit_msd_tot = np.polyval(P_tot, time_ps_trunc)
                D_tot = max(0.0, P_tot[0] / 6.0) * 1e-4

                P_a = np.polyfit(time_ps_trunc, msd_a_trunc, 1)
                fit_msd_a = np.polyval(P_a, time_ps_trunc)
                D_a = max(0.0, P_a[0] / 2.0) * 1e-4

                P_b = np.polyfit(time_ps_trunc, msd_b_trunc, 1)
                fit_msd_b = np.polyval(P_b, time_ps_trunc)
                D_b = max(0.0, P_b[0] / 2.0) * 1e-4

                P_c = np.polyfit(time_ps_trunc, msd_c_trunc, 1)
                fit_msd_c = np.polyval(P_c, time_ps_trunc)
                D_c = max(0.0, P_c[0] / 2.0) * 1e-4
                
                P_col = np.polyfit(time_ps_trunc, msd_collective_trunc, 1)
                fit_msd_col = np.polyval(P_col, time_ps_trunc)
                D_sigma = max(0.0, P_col[0] / 6.0) * 1e-4
                
                if D_sigma > 1e-15:
                    Haven_Ratio = D_tot / D_sigma
                else:
                    Haven_Ratio = 1.0
                
                t_rel = time_ps_trunc - time_ps_trunc[0]
                m_rel = msd_trunc - msd_trunc[0]
                valid = (t_rel > 0) & (m_rel > 0)
                if np.sum(valid) > 2:
                    try:
                        P_alpha = np.polyfit(np.log(t_rel[valid]), np.log(m_rel[valid]), 1)
                        Alpha = P_alpha[0]
                    except Exception:
                        Alpha = 1.0
                if D_tot > 1e-15:
                    eta_Pa_s = (1.38e-23 * self.p['Temp_K']) / (6 * np.pi * 1.0e-10 * D_tot * 1e-4)
                    Visc_cP = eta_Pa_s * 1000.0

            # 速度自相关 (VACF) 与声子态密度 (VDOS)
            dt_ps = self.p['dt_fs'] / 1000.0
            if numFrames > 10 and dt_ps > 0:
                velocities = np.gradient(unwrappedCart, dt_ps, axis=0)
                vacf_len = min(numFrames // 2, 2048)
                vacf = np.zeros(vacf_len)
                for tau in range(vacf_len):
                    v0 = velocities[:numFrames - tau]
                    vt = velocities[tau:]
                    vacf[tau] = np.mean(np.sum(v0 * vt, axis=2))
                vacf_norm = vacf / vacf[0] if vacf[0] > 1e-6 else vacf
                time_vacf_ps = np.arange(vacf_len) * dt_ps
                
                window = np.hanning(len(vacf_norm))
                vdos_fft = np.abs(np.fft.rfft(vacf_norm * window))
                freq_thz = np.fft.rfftfreq(len(vacf_norm), d=dt_ps)
                freq_wavenumber = freq_thz * 33.356
            else:
                time_vacf_ps, vacf_norm = np.array([0]), np.array([1.0])
                freq_wavenumber, vdos_fft = np.array([0]), np.array([0])

            # 🌟 动态多面体体积与配位应变张量追踪 (Dynamic Polyhedral Volume & Strain Tensor)
            self.progress.emit("📦 正在对 AIMD 轨迹逐帧求解多面体凸包体积演化与配位剪切应变...")
            ligand_filter = self.p.get('ligandElem', 'O')
            poly_cutoff = self.p.get('polyCutoff', 3.0)

            all_elems = [self.p['raw_xyz'][hLine1 + 1 + i].split()[0] for i in range(N_total)]
            if ligand_filter == "All Ligands":
                ligand_indices = [i for i in range(N_total) if i not in targetIndices]
            else:
                ligand_indices = [i for i, el in enumerate(all_elems) if el == ligand_filter and i not in targetIndices]

            vol_time_mean = np.zeros(numFrames)
            vol_time_std = np.zeros(numFrames)
            vol_strain_mean = np.zeros(numFrames)
            shear_strain_mean = np.zeros(numFrames)
            baur_distortion_mean = np.zeros(numFrames)

            if HAS_HULL and len(ligand_indices) >= 4 and len(targetIndices) > 0:
                site_v0 = {}
                for f in range(numFrames):
                    L = self.p['cell_data'][self.p['idxCELL'][f]]
                    invL = np.linalg.inv(L)
                    
                    frame_vols = []
                    frame_baur = []
                    frame_shear = []

                    for c_local_idx, c_global_idx in enumerate(targetIndices):
                        c_pos = rawCartAll[f, c_global_idx, :]
                        c_frac = c_pos @ invL
                        
                        cluster_pts = []
                        bond_dists = []
                        for l_idx in ligand_indices:
                            l_frac = rawCartAll[f, l_idx, :] @ invL
                            delta_f = l_frac - c_frac
                            delta_f -= np.round(delta_f)
                            cart_vec = delta_f @ L
                            dist = np.linalg.norm(cart_vec)
                            if dist <= poly_cutoff:
                                cluster_pts.append(c_pos + cart_vec)
                                bond_dists.append(dist)

                        if len(cluster_pts) >= 4:
                            try:
                                hull = ConvexHull(cluster_pts)
                                v_curr = hull.volume
                                frame_vols.append(v_curr)
                                
                                if c_global_idx not in site_v0:
                                    site_v0[c_global_idx] = v_curr
                                    
                                # Baur 畸变指数 D
                                b_arr = np.array(bond_dists)
                                b_mean = np.mean(b_arr)
                                baur_d = np.mean(np.abs(b_arr - b_mean)) / b_mean if b_mean > 1e-4 else 0.0
                                frame_baur.append(baur_d)

                                # 变形梯度与剪切应变
                                if f == 0:
                                    frame_shear.append(0.0)
                                else:
                                    v0 = site_v0[c_global_idx]
                                    eta_shear = np.abs(v_curr - v0) / v0 * 0.5
                                    frame_shear.append(eta_shear)
                            except Exception:
                                pass

                    if frame_vols:
                        vol_time_mean[f] = np.mean(frame_vols)
                        vol_time_std[f] = np.std(frame_vols)
                        if site_v0:
                            v0_mean = np.mean(list(site_v0.values()))
                            vol_strain_mean[f] = (vol_time_mean[f] - v0_mean) / v0_mean * 100.0
                        baur_distortion_mean[f] = np.mean(frame_baur) if frame_baur else 0.0
                        shear_strain_mean[f] = np.mean(frame_shear) if frame_shear else 0.0

            # PCA 降维
            coord_flat = unwrappedCart.reshape(numFrames, -1)
            X_centered = coord_flat - np.mean(coord_flat, axis=0)
            try:
                U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
                pc1_full = (U * S)[:, 0]
                pc2_full = (U * S)[:, 1]
            except Exception:
                pc1_full = np.zeros(numFrames)
                pc2_full = np.zeros(numFrames)

            result = {
                'time_ps_full': time_ps_full, 'msd_full': msd_full, 'rmsd_full': rmsd_full, 
                'rmsf_full': rmsf_full, 'rmsf_a_full': rmsf_a_full, 'rmsf_b_full': rmsf_b_full, 'rmsf_c_full': rmsf_c_full,
                'msd_a_full': msd_a_full, 'msd_b_full': msd_b_full, 'msd_c_full': msd_c_full,
                'rmsd_a_full': rmsd_a_full, 'rmsd_b_full': rmsd_b_full, 'rmsd_c_full': rmsd_c_full,
                'msd_col_full': msd_collective_full,
                
                'time_ps_trunc': time_ps_trunc, 'msd_trunc': msd_trunc, 'rmsd_trunc': rmsd_trunc, 
                'rmsf_trunc': rmsf_trunc, 'rmsf_a_trunc': rmsf_a_trunc, 'rmsf_b_trunc': rmsf_b_trunc, 'rmsf_c_trunc': rmsf_c_trunc,
                'msd_a_trunc': msd_a_trunc, 'msd_b_trunc': msd_b_trunc, 'msd_c_trunc': msd_c_trunc,
                'rmsd_a_trunc': rmsd_a_trunc, 'rmsd_b_trunc': rmsd_b_trunc, 'rmsd_c_trunc': rmsd_c_trunc,
                'msd_col_trunc': msd_collective_trunc,
                
                'fit_msd_tot': fit_msd_tot, 'fit_msd_a': fit_msd_a, 'fit_msd_b': fit_msd_b, 'fit_msd_c': fit_msd_c,
                'fit_msd_col': fit_msd_col,
                'D_tot': D_tot, 'D_a': D_a, 'D_b': D_b, 'D_c': D_c, 'D_sigma': D_sigma,
                'Haven_Ratio': Haven_Ratio,
                
                'rg_full': rg_full, 'rgx_full': rgx_full, 'rgy_full': rgy_full, 'rgz_full': rgz_full,
                'rg_trunc': rg_trunc, 'rgx_trunc': rgx_trunc, 'rgy_trunc': rgy_trunc, 'rgz_trunc': rgz_trunc,
                'pc1_full': pc1_full, 'pc2_full': pc2_full, 
                'pc1_trunc': pc1_full[idx_range], 'pc2_trunc': pc2_full[idx_range],
                
                'time_vacf_ps': time_vacf_ps, 'vacf': vacf_norm,
                'freq_cm': freq_wavenumber, 'vdos': vdos_fft,
                
                'vol_time_mean': vol_time_mean,
                'vol_time_std': vol_time_std,
                'vol_strain_mean': vol_strain_mean,
                'shear_strain_mean': shear_strain_mean,
                'baur_distortion_mean': baur_distortion_mean,
                'targetLigand': ligand_filter,
                
                'Alpha': Alpha, 'Visc_cP': Visc_cP,
                'Avg_B': (8 * np.pi**2 / 3) * np.mean(rmsf_trunc**2), 'Avg_Rg': np.mean(rg_trunc)
            }
            
            if self.p['hasOut']:
                e_rel_full = (self.p['alignedEnergies'] - np.min(self.p['alignedEnergies'])) * 27.211386
                result['energies_full'] = e_rel_full
                result['energies_trunc'] = e_rel_full[idx_range]
                
            self.progress.emit("✅ 动力学参数提取完毕！")
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(f"分析失败: {str(e)}")