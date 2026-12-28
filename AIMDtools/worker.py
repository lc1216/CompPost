import numpy as np
from scipy.spatial.distance import cdist

from comppost_core.cancellation import ComputeCancelled
from comppost_core.pbc import format_ambiguity_warning, unwrap_trajectory
from comppost_core.worker import ComputeWorker
from AIMDtools.physics import (
    DIFFUSION_SPACES,
    fit_window_indices,
    linear_fit_r2_scan,
    linear_fit_with_r2,
    relative_displacement,
    resolve_origin_index,
    split_blocks,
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
                if self.isInterruptionRequested():
                    return
                hLine = self.p['xyz_headers'][self.p['idxXYZ'][f]] - 1
                for i in range(N_total):
                    pts = self.p['raw_xyz'][hLine + 1 + i].strip().split()
                    if len(pts) >= 4:
                        rawCartAll[f, i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]

            # 周期性边界还原展开（相邻帧最近像 + 累积；倾斜晶胞按笛卡尔最短像）
            unwrappedCartAll, unwrap_diag = unwrap_trajectory(
                rawCartAll, self.p['cell_data'], self.p['idxCELL'],
                cancel_check=self.isInterruptionRequested)
            unwrap_warning = format_ambiguity_warning(unwrap_diag)
            if unwrap_warning:
                self.progress.emit("⚠️ " + unwrap_warning)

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

            # 拟合窗口 / 扩散空间 / 分块参数
            fit_lo_pct = float(self.p.get('fitLoPct', 0.0))
            fit_hi_pct = float(self.p.get('fitHiPct', 100.0))
            diffusion_space = str(self.p.get('diffusionSpace', '3D (xyz)'))
            if diffusion_space not in DIFFUSION_SPACES:
                diffusion_space = '3D (xyz)'
            d_space, diff_comps = DIFFUSION_SPACES[diffusion_space]
            block_count_requested = max(0, int(self.p.get('blockCount', 4)))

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

            # 笛卡尔分量 MSD（按扩散空间选取；D = slope / (2d)，见 physics.DIFFUSION_SPACES）
            msd_cart_full = np.stack([
                np.mean(disp[:, :, 0] ** 2, axis=1),
                np.mean(disp[:, :, 1] ** 2, axis=1),
                np.mean(disp[:, :, 2] ** 2, axis=1),
            ], axis=1)
            msd_sel_full = np.sum(msd_cart_full[:, list(diff_comps)], axis=1)
            msd_col_cart_full = np.stack([
                disp_collective[:, 0] ** 2 / N_tgt,
                disp_collective[:, 1] ** 2 / N_tgt,
                disp_collective[:, 2] ** 2 / N_tgt,
            ], axis=1)
            msd_col_sel_full = np.sum(msd_col_cart_full[:, list(diff_comps)], axis=1)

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
            msd_sel_trunc = msd_sel_full[idx_range]
            msd_col_sel_trunc = msd_col_sel_full[idx_range]
            fit_lo_idx, fit_hi_idx = fit_window_indices(
                len(time_ps_trunc), fit_lo_pct, fit_hi_pct)
            fit_slice = slice(fit_lo_idx, fit_hi_idx + 1)
            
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
            if len(time_ps_trunc[fit_slice]) > 2:
                t_fit = time_ps_trunc[fit_slice]
                for a in range(3):
                    for b in range(3):
                        p_cov = np.polyfit(
                            t_fit, cov_tensor_time[idx_range, a, b][fit_slice], 1)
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
                    if self.isInterruptionRequested():
                        return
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
                    if self.isInterruptionRequested():
                        return
                    s_curr = state_timeline[:-1, m]
                    s_next = state_timeline[1:, m]
                    for sc, sn in zip(s_curr, s_next):
                        trans_matrix[sc, sn] += 1

                row_sums = trans_matrix.sum(axis=1, keepdims=True)
                trans_prob = np.divide(trans_matrix, row_sums, out=np.zeros_like(trans_matrix, dtype=float), where=row_sums != 0)

                dt_step_ps = self.p['dt_fs'] / 1000.0
                dwell_times = {i: [] for i in range(n_states)}
                for m in range(N_tgt):
                    if self.isInterruptionRequested():
                        return
                    curr_state = state_timeline[0, m]
                    curr_len = 1
                    for f in range(1, n_trunc):
                        if self.isInterruptionRequested():
                            return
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
            
            t_fit = time_ps_trunc[fit_slice]
            if len(t_fit) > 2:
                P_tot = np.polyfit(t_fit, msd_sel_trunc[fit_slice], 1)
                fit_msd_tot = np.polyval(P_tot, time_ps_trunc)
                D_tot = max(0.0, P_tot[0] / (2.0 * d_space)) * 1e-4

                P_a = np.polyfit(t_fit, msd_a_trunc[fit_slice], 1)
                fit_msd_a = np.polyval(P_a, time_ps_trunc)
                D_a = max(0.0, P_a[0] / 2.0) * 1e-4

                P_b = np.polyfit(t_fit, msd_b_trunc[fit_slice], 1)
                fit_msd_b = np.polyval(P_b, time_ps_trunc)
                D_b = max(0.0, P_b[0] / 2.0) * 1e-4

                P_c = np.polyfit(t_fit, msd_c_trunc[fit_slice], 1)
                fit_msd_c = np.polyval(P_c, time_ps_trunc)
                D_c = max(0.0, P_c[0] / 2.0) * 1e-4

                P_col = np.polyfit(t_fit, msd_col_sel_trunc[fit_slice], 1)
                fit_msd_col = np.polyval(P_col, time_ps_trunc)
                D_sigma = max(0.0, P_col[0] / (2.0 * d_space)) * 1e-4

                Haven_Ratio = (D_tot / D_sigma) if D_sigma > 1e-15 else 1.0

                # 运动指数 α：整段分析窗口的 log-log 斜率
                t_rel = time_ps_trunc - time_ps_trunc[0]
                m_rel = msd_sel_trunc - msd_sel_trunc[0]
                valid = (t_rel > 0) & (m_rel > 0)
                if np.sum(valid) > 2:
                    try:
                        P_alpha = np.polyfit(np.log(t_rel[valid]), np.log(m_rel[valid]), 1)
                        Alpha = P_alpha[0]
                    except (ValueError, TypeError, np.linalg.LinAlgError, FloatingPointError):
                        Alpha = 1.0
                if D_tot > 1e-15:
                    eta_Pa_s = (1.38e-23 * self.p['Temp_K']) / (6 * np.pi * 1.0e-10 * D_tot * 1e-4)
                    Visc_cP = eta_Pa_s * 1000.0

            # ----------------- 可选：时间平均 MSD（TAMSD，多时间原点） -----------------
            msd_mode = ('tamsd' if str(self.p.get('msdMode', 'single')).lower() == 'tamsd'
                        else 'single')
            tamsd_time = tamsd_tot = tamsd_a = tamsd_b = tamsd_c = tamsd_col = None
            tamsd_sel = tamsd_col_sel = None
            tamsd_fit_tot = tamsd_fit_a = tamsd_fit_b = tamsd_fit_c = tamsd_fit_col = None
            tamsd_full_time = tamsd_full_tot = tamsd_full_a = tamsd_full_b = tamsd_full_c = tamsd_full_col = None

            if msd_mode == 'tamsd':
                self.progress.emit("📈 正在计算时间平均 MSD (TAMSD) ...")
                win = unwrappedCart[idx_range]                  # (W, N_tgt, 3)
                W = win.shape[0]
                if W > 2:
                    T_tamsd = tamsd_tensor(win, cancel_check=self.isInterruptionRequested)  # (W, 3, 3)
                    dt_ps_local = self.p['dt_fs'] / 1000.0
                    tamsd_time = np.arange(W) * dt_ps_local
                    tamsd_tot = T_tamsd[:, 0, 0] + T_tamsd[:, 1, 1] + T_tamsd[:, 2, 2]

                    U_axes = np.vstack([ua, ub, uc])
                    proj = np.einsum('ai,tij,bj->tab', U_axes, T_tamsd, U_axes)
                    tamsd_a = proj[:, 0, 0]
                    tamsd_b = proj[:, 1, 1]
                    tamsd_c = proj[:, 2, 2]

                    # 集体：可动离子位移之和的 TAMSD（除以 N_tgt，与单原点定义一致）
                    T_col = tamsd_tensor(
                        win.sum(axis=1)[:, None, :], cancel_check=self.isInterruptionRequested)
                    tamsd_col = ((T_col[:, 0, 0] + T_col[:, 1, 1] + T_col[:, 2, 2])
                                 / max(1, N_tgt))

                    # 按扩散空间选取的 TAMSD 与集体 TAMSD
                    tamsd_sel = sum(T_tamsd[:, k, k] for k in diff_comps)
                    tamsd_col_sel = (sum(T_col[:, k, k] for k in diff_comps)
                                     / max(1, N_tgt))

                    # 全轨迹 TAMSD（供 Full RMSD / Full MSD 的多时间原点展示使用）
                    T_all = tamsd_tensor(unwrappedCart, cancel_check=self.isInterruptionRequested)
                    tamsd_full_time = np.arange(numFrames) * dt_ps_local
                    tamsd_full_tot = T_all[:, 0, 0] + T_all[:, 1, 1] + T_all[:, 2, 2]
                    proj_all = np.einsum('ai,tij,bj->tab', U_axes, T_all, U_axes)
                    tamsd_full_a = proj_all[:, 0, 0]
                    tamsd_full_b = proj_all[:, 1, 1]
                    tamsd_full_c = proj_all[:, 2, 2]
                    T_col_all = tamsd_tensor(
                        unwrappedCart.sum(axis=1)[:, None, :],
                        cancel_check=self.isInterruptionRequested)
                    tamsd_full_col = ((T_col_all[:, 0, 0] + T_col_all[:, 1, 1] + T_col_all[:, 2, 2])
                                      / max(1, N_tgt))

                    t_lag_fit = tamsd_time[fit_slice]
                    if len(t_lag_fit) > 2:
                        P_tot = np.polyfit(t_lag_fit, tamsd_sel[fit_slice], 1)
                        tamsd_fit_tot = np.polyval(P_tot, tamsd_time)
                        D_tot = max(0.0, P_tot[0] / (2.0 * d_space)) * 1e-4

                        P_a = np.polyfit(t_lag_fit, tamsd_a[fit_slice], 1)
                        tamsd_fit_a = np.polyval(P_a, tamsd_time)
                        D_a = max(0.0, P_a[0] / 2.0) * 1e-4

                        P_b = np.polyfit(t_lag_fit, tamsd_b[fit_slice], 1)
                        tamsd_fit_b = np.polyval(P_b, tamsd_time)
                        D_b = max(0.0, P_b[0] / 2.0) * 1e-4

                        P_c = np.polyfit(t_lag_fit, tamsd_c[fit_slice], 1)
                        tamsd_fit_c = np.polyval(P_c, tamsd_time)
                        D_c = max(0.0, P_c[0] / 2.0) * 1e-4

                        P_col = np.polyfit(t_lag_fit, tamsd_col_sel[fit_slice], 1)
                        tamsd_fit_col = np.polyval(P_col, tamsd_time)
                        D_sigma = max(0.0, P_col[0] / (2.0 * d_space)) * 1e-4
                        Haven_Ratio = (D_tot / D_sigma) if D_sigma > 1e-15 else 1.0

                    valid_alpha = (tamsd_time > 0) & (tamsd_sel > 0)
                    if np.sum(valid_alpha) > 2:
                        try:
                            Alpha = np.polyfit(np.log(tamsd_time[valid_alpha]),
                                               np.log(tamsd_sel[valid_alpha]), 1)[0]
                        except (ValueError, TypeError, np.linalg.LinAlgError, FloatingPointError):
                            Alpha = 1.0

                    D_tensor = np.zeros((3, 3))
                    for a in range(3):
                        for b in range(3):
                            slope = np.polyfit(
                                t_lag_fit, T_tamsd[fit_slice, a, b], 1)[0]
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

            # ----------------- 拟合诊断：窗口、局部导数、R² 扫描、分块误差 -----------------
            dt_ps_fit = self.p['dt_fs'] / 1000.0
            if msd_mode == 'tamsd' and tamsd_sel is not None:
                active_time = tamsd_time
                active_msd = tamsd_sel
            else:
                active_time = time_ps_trunc
                active_msd = msd_sel_trunc
            n_active = len(active_time)

            fit_r2_total = 0.0
            fit_upper_pct = np.array([])
            fit_upper_r2 = np.array([])
            if n_active > 0:
                _, _, fit_r2_total = linear_fit_with_r2(
                    active_time[fit_slice], active_msd[fit_slice])
                fit_upper_pct, fit_upper_r2 = linear_fit_r2_scan(
                    active_time, active_msd, lo_index=fit_lo_idx)

            derivative = (np.gradient(active_msd, active_time)
                          if n_active > 1 else np.zeros(n_active))
            if n_active > 0:
                fit_window_time = (float(active_time[fit_lo_idx]),
                                   float(active_time[fit_hi_idx]))
            else:
                fit_window_time = (None, None)

            # 分块：每块内部重新计算 MSD（不跨块边界）。块长必须容纳拟合窗口，
            # 因此块数会按 fit_hi_idx 自动缩减；块数不足 2 时不估计采样误差。
            block_count_used = 0
            block_length_frames = 0
            block_time_ps = None
            block_msd_curves = None
            block_Ds = None
            block_D_mean = block_D_std = block_D_rsd = None
            block_note = None
            win_frames = unwrappedCart[idx_range]
            n_window_frames = win_frames.shape[0]

            if block_count_requested < 2:
                block_note = "Block count < 2: block error disabled."
            elif n_window_frames < 2:
                block_note = "Analysis window too short for block analysis."
            else:
                min_frames = max(fit_hi_idx + 1, 3)
                max_blocks = n_window_frames // min_frames
                if max_blocks >= 2:
                    block_count_used = int(min(block_count_requested, max_blocks))
                    blocks = split_blocks(n_window_frames, block_count_used)
                    if blocks:
                        block_length_frames = blocks[0][1] - blocks[0][0]
                        block_time_ps = np.arange(block_length_frames) * dt_ps_fit
                        t_fit_block = block_time_ps[fit_slice]
                        curves, Ds = [], []
                        for b_start, b_stop in blocks:
                            seg = win_frames[b_start:b_stop]
                            if msd_mode == 'tamsd':
                                Tb = tamsd_tensor(seg, cancel_check=self.isInterruptionRequested)
                                curve = sum(Tb[:, k, k] for k in diff_comps)
                            else:
                                db = seg - seg[0:1]
                                curve = np.mean(
                                    np.sum(db[:, :, list(diff_comps)] ** 2, axis=2), axis=1)
                            curves.append(curve)
                            if len(t_fit_block) > 2:
                                slope = np.polyfit(
                                    t_fit_block, curve[fit_slice], 1)[0]
                                Ds.append(max(0.0, slope / (2.0 * d_space)) * 1e-4)
                        block_msd_curves = np.asarray(curves)
                        if Ds:
                            block_Ds = np.asarray(Ds)
                            block_D_mean = float(np.mean(block_Ds))
                            block_D_std = (float(np.std(block_Ds, ddof=1))
                                           if len(block_Ds) > 1 else 0.0)
                            block_D_rsd = (float(block_D_std / block_D_mean)
                                           if block_D_mean > 0 else None)
                    if block_count_used < block_count_requested:
                        block_note = (
                            f"Fit window too long for {block_count_requested} blocks; "
                            f"block count reduced to {block_count_used} "
                            "(each block must contain the selected fit window).")
                else:
                    n_req = max(1, block_count_requested)
                    per_block_pct = 100.0 / n_req
                    max_hi_pct = (100.0 * ((n_window_frames // n_req) - 1)
                                  / max(1, n_window_frames - 1))
                    block_note = (
                        f"Block RSD unavailable: Fit Upper = {fit_hi_pct:.0f}% of the "
                        f"analysis window, but with {block_count_requested} blocks each "
                        f"block spans only ~{per_block_pct:.0f}% of the window. "
                        f"Set Fit Upper below ~{max(0.0, max_hi_pct):.0f}% "
                        "(or reduce Blocks) and rerun.")

            fit_diag = {
                'msd_mode': msd_mode,
                'diffusion_space': diffusion_space,
                'diffusion_dims': int(d_space),
                'diffusion_components': tuple(int(c) for c in diff_comps),
                'fit_lo_pct': float(fit_lo_pct),
                'fit_hi_pct': float(fit_hi_pct),
                'fit_lo_index': int(fit_lo_idx),
                'fit_hi_index': int(fit_hi_idx),
                'fit_window_time_ps': fit_window_time,
                'fit_r2_total': float(fit_r2_total),
                'analysis_time_ps': active_time,
                'analysis_msd': active_msd,
                'derivative': derivative,
                'fit_upper_pct': fit_upper_pct,
                'fit_upper_r2': fit_upper_r2,
                'block_count_requested': int(block_count_requested),
                'block_count_used': int(block_count_used),
                'block_length_frames': int(block_length_frames),
                'block_length_ps': float(block_length_frames * dt_ps_fit),
                'block_time_ps': block_time_ps,
                'block_msd_curves': block_msd_curves,
                'block_D_cm2_s': block_Ds,
                'block_D_mean': block_D_mean,
                'block_D_std': block_D_std,
                'block_D_rsd': block_D_rsd,
                'block_note': block_note,
            }

            # VACF 与 VDOS
            dt_ps = self.p['dt_fs'] / 1000.0
            if numFrames > 10 and dt_ps > 0:
                velocities = np.gradient(unwrappedCart, dt_ps, axis=0)
                vacf_len = min(numFrames // 2, 2048)
                vacf = np.zeros(vacf_len)
                for tau in range(vacf_len):
                    if self.isInterruptionRequested():
                        return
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
            except (ValueError, np.linalg.LinAlgError):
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
                'unwrap_diagnostics': unwrap_diag,
                'fit_diagnostics': fit_diag,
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
        except ComputeCancelled:
            return
        except Exception as e:
            self.error.emit(f"分析失败: {str(e)}")
