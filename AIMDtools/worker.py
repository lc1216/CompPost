import numpy as np
from scipy.spatial.distance import cdist

from comppost_core.worker import ComputeWorker
from AIMDtools.physics import (
    relative_displacement,
    resolve_origin_index,
    tamsd_tensor,
    trim_full_series,
)


class AIMDCalcWorker(ComputeWorker):

    result_contract = "AIMD"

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
            atom_species = []

            for i in range(N_total):
                pts = self.p['raw_xyz'][hLine1 + 1 + i].strip().split()
                if len(pts) >= 4:
                    sym = pts[0]
                    atom_species.append(sym)
                    if sym == self.p['targetElem']:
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

            # 周期性边界还原展开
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
            self.progress.emit("📊 正在计算各向异性扩散与协同输运矩阵...")
            unwrappedCart = unwrappedCartAll[:, targetIndices, :]
            N_tgt = len(targetIndices)
            time_ps_full = np.arange(numFrames) * self.p['dt_fs'] / 1000.0
            
            # 晶轴单位矢量
            L0 = self.p['cell_data'][self.p['idxCELL'][0]]
            va, vb, vc = L0[0, :], L0[1, :], L0[2, :]
            ua = va / np.linalg.norm(va)
            ub = vb / np.linalg.norm(vb)
            uc = vc / np.linalg.norm(vc)

            # 平衡分析截取（提前解析：起点选项需要 start_f）
            start_f = max(0, self.p['startFrame'] - 1)
            end_f = self.p['endFrame']
            idx_range = slice(start_f, end_f)

            # 位移参考原点：勾选后以 Start Frame 的结构为基准，使该帧处
            # MSD / RMSD 恒为 0；未勾选时沿用历史行为，始终以第 0 帧为原点。
            origin_idx = resolve_origin_index(
                self.p['startFrame'], numFrames, self.p.get('originAtStart', False))
            self.progress.emit(
                f"📍 位移参考原点: {'Start Frame' if origin_idx else 'Frame 0'} (#{origin_idx + 1})")

            # 单粒子位移张量
            disp = relative_displacement(unwrappedCart, origin_idx)
            disp_a = np.sum(disp * ua, axis=2)
            disp_b = np.sum(disp * ub, axis=2)
            disp_c = np.sum(disp * uc, axis=2)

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

            # ----------------- 1. 3D 扩散张量协方差矩阵与特征值分解 -----------------
            self.progress.emit("🧭 正在计算 3D 扩散协方差张量与对角化特征轴...")
            cov_tensor_time = np.zeros((numFrames, 3, 3))
            for a in range(3):
                for b in range(a, 3):
                    val = np.mean(disp[:, :, a] * disp[:, :, b], axis=1)
                    cov_tensor_time[:, a, b] = val
                    cov_tensor_time[:, b, a] = val

            D_tensor = np.zeros((3, 3))
            if len(time_ps_trunc) > 2:
                for a in range(3):
                    for b in range(3):
                        p_cov = np.polyfit(time_ps_trunc, cov_tensor_time[idx_range, a, b], 1)
                        D_tensor[a, b] = max(0.0, 0.5 * p_cov[0]) * 1e-4

            eig_vals, eig_vecs = np.linalg.eigh(D_tensor)
            sort_order = np.argsort(eig_vals)[::-1]
            eig_vals = np.maximum(0.0, eig_vals[sort_order])
            eig_vecs = eig_vecs[:, sort_order]

            d_mean = np.mean(eig_vals)
            fa_num = np.sqrt(1.5 * np.sum((eig_vals - d_mean)**2))
            fa_den = np.sqrt(np.sum(eig_vals**2)) + 1e-15
            anisotropy_fa = float(fa_num / fa_den)

            # ----------------- 🌟 2. 动态阴离子/基团配位多面体跃迁网络 -----------------
            cage_results = None
            anion_choice = self.p.get('anionChoice', 'O')
            r_cut = self.p.get('r_cut', 3.0)
            
            # 判定阴离子类型 (单原子 / 多原子阴离子基团)
            target_framework_pos = None
            n_trunc = len(time_ps_trunc)
            unwrapped_all_trunc = unwrappedCartAll[idx_range]

            if anion_choice in ["PO4 (Phosphate)", "SO4 (Sulfate)", "SiO4 (Silicate)", "VO4 (Vanadate)"]:
                # 聚阴离子基团模式：提取中心原子作为基团质心
                center_sym = anion_choice[:1] if anion_choice.startswith(('P', 'S', 'V')) else "Si"
                center_indices = [i for i, s in enumerate(atom_species) if s == center_sym]
                if center_indices:
                    self.progress.emit(f"🕸️ 正在追踪聚阴离子基团 [{anion_choice}] 质心配位网络...")
                    target_framework_pos = unwrapped_all_trunc[:, center_indices, :]
            else:
                # 单原子/混合配体阴离子模式（如 O, S, F, Cl 等）
                # 支持用户输入多个元素（用逗号或斜杠隔开，如 "O, F"）
                selected_elements = [x.strip() for x in anion_choice.replace('/', ',').split(',') if x.strip()]
                matched_indices = [i for i, s in enumerate(atom_species) if s in selected_elements]
                if matched_indices:
                    self.progress.emit(f"🕸️ 正在追踪阴离子配体 {selected_elements} 配位网络...")
                    target_framework_pos = unwrapped_all_trunc[:, matched_indices, :]

            if target_framework_pos is not None and target_framework_pos.shape[1] > 0:
                cn_timeline = np.zeros((n_trunc, N_tgt), dtype=int)

                for f in range(n_trunc):
                    dists = cdist(unwrappedCart_trunc[f], target_framework_pos[f])
                    cn_timeline[f] = np.sum(dists <= r_cut, axis=1)

                # 将配位数分类映射为微观笼状态:
                state_timeline = np.zeros_like(cn_timeline)
                state_timeline[cn_timeline <= 3] = 0
                state_timeline[cn_timeline == 4] = 1
                state_timeline[cn_timeline == 5] = 2
                state_timeline[cn_timeline == 6] = 3
                state_timeline[cn_timeline >= 7] = 4

                state_names = ["Low (≤3)", "CN=4 (Tet)", "CN=5 (Penta)", "CN=6 (Oct)", "High (≥7)"]
                n_states = 5

                trans_matrix = np.zeros((n_states, n_states), dtype=int)
                for m in range(N_tgt):
                    s_curr = state_timeline[:-1, m]
                    s_next = state_timeline[1:, m]
                    for sc, sn in zip(s_curr, s_next):
                        trans_matrix[sc, sn] += 1

                row_sums = trans_matrix.sum(axis=1, keepdims=True)
                trans_prob = np.divide(trans_matrix, row_sums, out=np.zeros_like(trans_matrix, dtype=float), where=row_sums != 0)

                dt_step_ps = self.p['dt_fs'] / 1000.0
                dwell_times = {i: [] for i in range(n_states)}
                for m in range(N_tgt):
                    curr_state = state_timeline[0, m]
                    curr_len = 1
                    for f in range(1, n_trunc):
                        if state_timeline[f, m] == curr_state:
                            curr_len += 1
                        else:
                            dwell_times[curr_state].append(curr_len * dt_step_ps)
                            curr_state = state_timeline[f, m]
                            curr_len = 1
                    dwell_times[curr_state].append(curr_len * dt_step_ps)

                mean_lifetimes = {state_names[i]: (np.mean(dwell_times[i]) if len(dwell_times[i]) > 0 else 0.0) 
                                  for i in range(n_states)}

                cage_results = {
                    'anion_target': anion_choice,
                    'state_names': state_names,
                    'trans_prob': trans_prob,
                    'mean_lifetimes': mean_lifetimes,
                    'cn_timeline': cn_timeline
                }

            # 经典 MSD 线性拟合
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
                
                Haven_Ratio = (D_tot / D_sigma) if D_sigma > 1e-15 else 1.0
                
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

            # ----------------- 可选：时间平均 MSD（TAMSD，多时间原点） -----------------
            msd_mode = ('tamsd' if str(self.p.get('msdMode', 'single')).lower() == 'tamsd'
                        else 'single')
            tamsd_time = tamsd_tot = tamsd_a = tamsd_b = tamsd_c = tamsd_col = None
            tamsd_fit_tot = tamsd_fit_a = tamsd_fit_b = tamsd_fit_c = tamsd_fit_col = None
            tamsd_full_time = tamsd_full_tot = tamsd_full_a = tamsd_full_b = tamsd_full_c = tamsd_full_col = None

            if msd_mode == 'tamsd':
                self.progress.emit("📈 正在计算时间平均 MSD (TAMSD) ...")
                win = unwrappedCart[idx_range]                  # (W, N_tgt, 3)
                W = win.shape[0]
                if W > 2:
                    T_tamsd = tamsd_tensor(win)                 # (W, 3, 3)
                    dt_ps_local = self.p['dt_fs'] / 1000.0
                    tamsd_time = np.arange(W) * dt_ps_local
                    tamsd_tot = T_tamsd[:, 0, 0] + T_tamsd[:, 1, 1] + T_tamsd[:, 2, 2]

                    U_axes = np.vstack([ua, ub, uc])
                    proj = np.einsum('ai,tij,bj->tab', U_axes, T_tamsd, U_axes)
                    tamsd_a = proj[:, 0, 0]
                    tamsd_b = proj[:, 1, 1]
                    tamsd_c = proj[:, 2, 2]

                    # 集体：可动离子位移之和的 TAMSD（除以 N_tgt，与单原点定义一致）
                    T_col = tamsd_tensor(win.sum(axis=1)[:, None, :])
                    tamsd_col = ((T_col[:, 0, 0] + T_col[:, 1, 1] + T_col[:, 2, 2])
                                 / max(1, N_tgt))

                    # 全轨迹 TAMSD（供 Full RMSD / Full MSD 的多时间原点展示使用）
                    T_all = tamsd_tensor(unwrappedCart)
                    tamsd_full_time = np.arange(numFrames) * dt_ps_local
                    tamsd_full_tot = T_all[:, 0, 0] + T_all[:, 1, 1] + T_all[:, 2, 2]
                    proj_all = np.einsum('ai,tij,bj->tab', U_axes, T_all, U_axes)
                    tamsd_full_a = proj_all[:, 0, 0]
                    tamsd_full_b = proj_all[:, 1, 1]
                    tamsd_full_c = proj_all[:, 2, 2]
                    T_col_all = tamsd_tensor(unwrappedCart.sum(axis=1)[:, None, :])
                    tamsd_full_col = ((T_col_all[:, 0, 0] + T_col_all[:, 1, 1] + T_col_all[:, 2, 2])
                                      / max(1, N_tgt))

                    P_tot = np.polyfit(tamsd_time, tamsd_tot, 1)
                    tamsd_fit_tot = np.polyval(P_tot, tamsd_time)
                    D_tot = max(0.0, P_tot[0] / 6.0) * 1e-4

                    P_a = np.polyfit(tamsd_time, tamsd_a, 1)
                    tamsd_fit_a = np.polyval(P_a, tamsd_time)
                    D_a = max(0.0, P_a[0] / 2.0) * 1e-4

                    P_b = np.polyfit(tamsd_time, tamsd_b, 1)
                    tamsd_fit_b = np.polyval(P_b, tamsd_time)
                    D_b = max(0.0, P_b[0] / 2.0) * 1e-4

                    P_c = np.polyfit(tamsd_time, tamsd_c, 1)
                    tamsd_fit_c = np.polyval(P_c, tamsd_time)
                    D_c = max(0.0, P_c[0] / 2.0) * 1e-4

                    P_col = np.polyfit(tamsd_time, tamsd_col, 1)
                    tamsd_fit_col = np.polyval(P_col, tamsd_time)
                    D_sigma = max(0.0, P_col[0] / 6.0) * 1e-4
                    Haven_Ratio = (D_tot / D_sigma) if D_sigma > 1e-15 else 1.0

                    valid_alpha = (tamsd_time > 0) & (tamsd_tot > 0)
                    if np.sum(valid_alpha) > 2:
                        try:
                            Alpha = np.polyfit(np.log(tamsd_time[valid_alpha]),
                                               np.log(tamsd_tot[valid_alpha]), 1)[0]
                        except Exception:
                            Alpha = 1.0

                    D_tensor = np.zeros((3, 3))
                    for a in range(3):
                        for b in range(3):
                            slope = np.polyfit(tamsd_time, T_tamsd[:, a, b], 1)[0]
                            D_tensor[a, b] = max(0.0, 0.5 * slope) * 1e-4
                    eig_vals, eig_vecs = np.linalg.eigh(D_tensor)
                    sort_order = np.argsort(eig_vals)[::-1]
                    eig_vals = np.maximum(0.0, eig_vals[sort_order])
                    eig_vecs = eig_vecs[:, sort_order]
                    d_mean = np.mean(eig_vals)
                    fa_num = np.sqrt(1.5 * np.sum((eig_vals - d_mean) ** 2))
                    fa_den = np.sqrt(np.sum(eig_vals ** 2)) + 1e-15
                    anisotropy_fa = float(fa_num / fa_den)

                    if D_tot > 1e-15:
                        eta_Pa_s = (1.38e-23 * self.p['Temp_K']) / (
                            6 * np.pi * 1.0e-10 * D_tot * 1e-4)
                        Visc_cP = eta_Pa_s * 1000.0

            # VACF 与 VDOS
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

            # 供 Nernst–Einstein 电导率换算使用：可动离子数与初始晶胞体积
            N_mobile = N_tgt
            volume_A3 = float(abs(np.linalg.det(L0)))

            result = {
                'N_mobile': N_mobile, 'volume_A3': volume_A3,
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
                'msd_mode': msd_mode,
                'tamsd_time': tamsd_time, 'tamsd_total': tamsd_tot,
                'tamsd_a': tamsd_a, 'tamsd_b': tamsd_b, 'tamsd_c': tamsd_c,
                'tamsd_col': tamsd_col,
                'tamsd_fit_tot': tamsd_fit_tot, 'tamsd_fit_a': tamsd_fit_a,
                'tamsd_fit_b': tamsd_fit_b, 'tamsd_fit_c': tamsd_fit_c,
                'tamsd_fit_col': tamsd_fit_col,
                'tamsd_full_time': tamsd_full_time, 'tamsd_full_total': tamsd_full_tot,
                'tamsd_full_a': tamsd_full_a, 'tamsd_full_b': tamsd_full_b,
                'tamsd_full_c': tamsd_full_c, 'tamsd_full_col': tamsd_full_col,
                'D_tot': D_tot, 'D_a': D_a, 'D_b': D_b, 'D_c': D_c, 'D_sigma': D_sigma,
                'Haven_Ratio': Haven_Ratio,
                
                'D_tensor': D_tensor, 'eig_vals': eig_vals, 'eig_vecs': eig_vecs, 'anisotropy_fa': anisotropy_fa,
                'cage_results': cage_results,
                
                'rg_full': rg_full, 'rgx_full': rgx_full, 'rgy_full': rgy_full, 'rgz_full': rgz_full,
                'rg_trunc': rg_trunc, 'rgx_trunc': rgx_trunc, 'rgy_trunc': rgy_trunc, 'rgz_trunc': rgz_trunc,
                'pc1_full': pc1_full, 'pc2_full': pc2_full, 
                'pc1_trunc': pc1_full[idx_range], 'pc2_trunc': pc2_full[idx_range],
                
                'time_vacf_ps': time_vacf_ps, 'vacf': vacf_norm,
                'freq_cm': freq_wavenumber, 'vdos': vdos_fft,
                'Alpha': Alpha, 'Visc_cP': Visc_cP,
                'Avg_B': (8 * np.pi**2 / 3) * np.mean(rmsf_trunc**2), 'Avg_Rg': np.mean(rg_trunc)
            }
            
            if self.p['hasOut']:
                e_rel_full = (self.p['alignedEnergies'] - np.min(self.p['alignedEnergies'])) * 27.211386
                result['energies_full'] = e_rel_full
                result['energies_trunc'] = e_rel_full[idx_range]
                
            # 记录原始总帧数：裁剪后 time_ps_full 会变短，但 Start/End 仍按原始帧编号
            result['num_frames_total'] = int(numFrames)
            result['origin_idx'] = int(origin_idx)

            # 勾选「以 Start Frame 为起点」时，起点之前的区间不再绘制
            trim_full_series(result, origin_idx)

            self.progress.emit("✅ 动力学与拓扑配位分析完毕！")
            self.publish_result(result)
        except Exception as e:
            self.error.emit(f"分析失败: {str(e)}")