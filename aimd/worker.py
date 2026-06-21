import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

class AIMDCalcWorker(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, p):
        super().__init__()
        self.p = p

    def run(self):
        try:
            # ----------------------------------------------------
            # 【三、计算引擎】核心流程 1：原子拓扑提取与周期边界条件连续展开(Unwrap)
            # ----------------------------------------------------
            self.progress.emit("🔄 Extracting coordinates and unwrapping periodic boundaries (PBC)...")
            N_total = int(self.p['raw_xyz'][self.p['xyz_headers'][0] - 2].strip())
            targetIndices, frameworkIndices = [], []
            
            hLine1 = self.p['xyz_headers'][0] - 1
            for i in range(N_total):
                pts = self.p['raw_xyz'][hLine1 + 1 + i].strip().split()
                if len(pts) >= 4:
                    if pts[0] == self.p['targetElem']: 
                        targetIndices.append(i)
                    else: 
                        frameworkIndices.append(i)

            if not targetIndices: 
                raise ValueError("Target element atoms not found in the trajectory file!")
                
            numFrames = len(self.p['idxXYZ'])
            unwrappedCartAll = np.zeros((numFrames, N_total, 3))
            prevFracAll = np.zeros((N_total, 3))

            for f in range(numFrames):
                L = self.p['cell_data'][self.p['idxCELL'][f]]
                invL = np.linalg.inv(L)
                hLine = self.p['xyz_headers'][self.p['idxXYZ'][f]] - 1
                currCartAll = np.zeros((N_total, 3)) 
                for i in range(N_total):
                    pts = self.p['raw_xyz'][hLine + 1 + i].strip().split()
                    if len(pts) >= 4: 
                        currCartAll[i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]
                
                currFracAll = currCartAll @ invL
                if f == 0: 
                    unwrappedFracAll = currFracAll
                else:
                    deltaF = currFracAll - prevFracAll
                    deltaF = deltaF - np.round(deltaF)
                    unwrappedFracAll = prevFracAll + deltaF
                prevFracAll = unwrappedFracAll
                unwrappedCartAll[f, :, :] = unwrappedFracAll @ L

            # ----------------------------------------------------
            # 【三、计算引擎】核心流程 2：质心漂移校正(COM Drift Fix)
            # ----------------------------------------------------
            self.progress.emit("🔄 Correcting center-of-mass drift (COM Fix)...")
            if "Framework" in self.p['comMode'] and frameworkIndices:
                com_fw = np.mean(unwrappedCartAll[:, frameworkIndices, :], axis=1, keepdims=True)
                unwrappedCartAll -= (com_fw - com_fw[0:1, :, :])
            elif "All Atoms" in self.p['comMode']:
                com_all = np.mean(unwrappedCartAll, axis=1, keepdims=True)
                unwrappedCartAll -= (com_all - com_all[0:1, :, :])

            # ----------------------------------------------------
            # 【三、计算引擎】核心流程 3：晶体主轴各项异性投影与动力学物理量提取
            # ----------------------------------------------------
            self.progress.emit("📊 Calculating anisotropic 3D principal axis components (MSD/RMSD/RMSF)...")
            unwrappedCart = unwrappedCartAll[:, targetIndices, :] 
            time_ps_full = np.arange(numFrames) * self.p['dt_fs'] / 1000.0
            pos0_full = unwrappedCart[0, :, :]
            
            L0 = self.p['cell_data'][self.p['idxCELL'][0]]  
            a_vec = L0[0, :] / np.linalg.norm(L0[0, :])     
            b_vec = L0[1, :] / np.linalg.norm(L0[1, :])     
            c_vec = L0[2, :] / np.linalg.norm(L0[2, :])     
            
            disp_full = unwrappedCart - pos0_full 
            msd_full = np.mean(np.sum(disp_full**2, axis=2), axis=1)
            msd_a_full = np.mean((disp_full @ a_vec)**2, axis=1)
            msd_b_full = np.mean((disp_full @ b_vec)**2, axis=1)
            msd_c_full = np.mean((disp_full @ c_vec)**2, axis=1)
            
            rmsd_full = np.sqrt(msd_full)
            rmsd_a_full = np.sqrt(msd_a_full)
            rmsd_b_full = np.sqrt(msd_b_full)
            rmsd_c_full = np.sqrt(msd_c_full)
            
            meanPos_full = np.mean(unwrappedCart, axis=0, keepdims=True) 
            fluct_full = unwrappedCart - meanPos_full                   
            rmsf_full = np.sqrt(np.mean(np.sum(fluct_full**2, axis=2), axis=0))
            rmsf_a_full = np.sqrt(np.mean((fluct_full @ a_vec)**2, axis=0))
            rmsf_b_full = np.sqrt(np.mean((fluct_full @ b_vec)**2, axis=0))
            rmsf_c_full = np.sqrt(np.mean((fluct_full @ c_vec)**2, axis=0))
            
            cm_full = np.mean(unwrappedCart, axis=1, keepdims=True)
            delta_full = unwrappedCart - cm_full
            rg_full = np.sqrt(np.mean(np.sum(delta_full**2, axis=2), axis=1))
            rgx_full = np.sqrt(np.mean(delta_full[:, :, 0]**2, axis=1))
            rgy_full = np.sqrt(np.mean(delta_full[:, :, 1]**2, axis=1))
            rgz_full = np.sqrt(np.mean(delta_full[:, :, 2]**2, axis=1))

            idx_range = slice(self.p['startFrame'] - 1, self.p['endFrame'])
            time_ps_trunc = time_ps_full[idx_range]
            unwrappedCart_trunc = unwrappedCart[idx_range, :, :]
            
            msd_trunc = msd_full[idx_range]
            msd_a_trunc = msd_a_full[idx_range]
            msd_b_trunc = msd_b_full[idx_range]
            msd_c_trunc = msd_c_full[idx_range]
            
            rmsd_trunc = rmsd_full[idx_range]
            rmsd_a_trunc = rmsd_a_full[idx_range]
            rmsd_b_trunc = rmsd_b_full[idx_range]
            rmsd_c_trunc = rmsd_c_full[idx_range]
            
            rg_trunc = rg_full[idx_range]
            rgx_trunc = rgx_full[idx_range]
            rgy_trunc = rgy_full[idx_range]
            rgz_trunc = rgz_full[idx_range]
            
            meanPos_trunc = np.mean(unwrappedCart_trunc, axis=0, keepdims=True)
            fluct_trunc = unwrappedCart_trunc - meanPos_trunc
            rmsf_trunc = np.sqrt(np.mean(np.sum(fluct_trunc**2, axis=2), axis=0))
            rmsf_a_trunc = np.sqrt(np.mean((fluct_trunc @ a_vec)**2, axis=0))
            rmsf_b_trunc = np.sqrt(np.mean((fluct_trunc @ b_vec)**2, axis=0))
            rmsf_c_trunc = np.sqrt(np.mean((fluct_trunc @ c_vec)**2, axis=0))

            # ----------------------------------------------------
            # 【三、计算引擎】核心流程 4：爱因斯坦方程拟合与流体学粘度物理量解算
            # ----------------------------------------------------
            fit_msd_trunc = np.zeros(len(time_ps_trunc))
            D_cm2s, Alpha, Visc_cP = 0.0, 0.0, 0.0
            if len(time_ps_trunc) > 2:
                P_D = np.polyfit(time_ps_trunc, msd_trunc, 1)
                D_cm2s = (P_D[0] / 6) * 1e-4
                fit_msd_trunc = np.polyval(P_D, time_ps_trunc)
                valid = (time_ps_trunc > 0) & (msd_trunc > 0)
                if np.any(valid):
                    P_alpha = np.polyfit(np.log(time_ps_trunc[valid]), np.log(msd_trunc[valid]), 1)
                    Alpha = P_alpha[0]
                if D_cm2s > 0:
                    eta_Pa_s = (1.38e-23 * self.p['Temp_K']) / (6 * np.pi * 1.0e-10 * D_cm2s * 1e-4)
                    Visc_cP = eta_Pa_s * 1000

            # ----------------------------------------------------
            # 【三、计算引擎】核心流程 5：多维构象空间主成分分析(SVD-PCA)
            # ----------------------------------------------------
            self.progress.emit("✨ Performing Principal Component Analysis (PCA) dimensional reduction...")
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
                
                'time_ps_trunc': time_ps_trunc, 'msd_trunc': msd_trunc, 'rmsd_trunc': rmsd_trunc, 
                'rmsf_trunc': rmsf_trunc, 'rmsf_a_trunc': rmsf_a_trunc, 'rmsf_b_trunc': rmsf_b_trunc, 'rmsf_c_trunc': rmsf_c_trunc,
                'msd_a_trunc': msd_a_trunc, 'msd_b_trunc': msd_b_trunc, 'msd_c_trunc': msd_c_trunc,
                'rmsd_a_trunc': rmsd_a_trunc, 'rmsd_b_trunc': rmsd_b_trunc, 'rmsd_c_trunc': rmsd_c_trunc,
                
                'rg_full': rg_full, 'rgx_full': rgx_full, 'rgy_full': rgy_full, 'rgz_full': rgz_full,
                'rg_trunc': rg_trunc, 'rgx_trunc': rgx_trunc, 'rgy_trunc': rgy_trunc, 'rgz_trunc': rgz_trunc,
                'fit_msd_trunc': fit_msd_trunc, 'pc1_full': pc1_full, 'pc2_full': pc2_full, 
                'pc1_trunc': pc1_full[idx_range], 'pc2_trunc': pc2_full[idx_range],
                'D_cm2s': D_cm2s, 'Alpha': Alpha, 'Visc_cP': Visc_cP,
                'Avg_B': (8 * np.pi**2 / 3) * np.mean(rmsf_trunc**2), 'Avg_Rg': np.mean(rg_trunc)
            }
            
            if self.p['hasOut']:
                # 基准转换为相对能量
                e_rel_full = (self.p['alignedEnergies'] - np.min(self.p['alignedEnergies']))
                result['energies_full'] = e_rel_full
                result['energies_trunc'] = e_rel_full[idx_range]
                
            self.progress.emit("✅ Trajectory dynamics analysis completed!")
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(f"Analysis failed: {str(e)}")