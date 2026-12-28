import numpy as np
from collections import Counter, defaultdict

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
    from scipy.spatial import Voronoi
    HAS_SCIPY_VORONOI = True
except ImportError:
    HAS_SCIPY_VORONOI = False


def _transition_probability(matrix):
    matrix = np.asarray(matrix, dtype=float)
    n = matrix.shape[0]
    prob = np.zeros((n, n), dtype=float)
    for i in range(n):
        row_sum = float(np.sum(matrix[i]))
        if row_sum > 0:
            prob[i] = matrix[i] / row_sum
        else:
            prob[i, i] = 1.0
    return prob


def _stationary_distribution(prob):
    n = prob.shape[0]
    if n == 0:
        return np.zeros(0, dtype=float)
    if n == 1 or np.allclose(prob, np.eye(n)):
        return np.full(n, 1.0 / max(1, n))
    try:
        vals, vecs = np.linalg.eig(prob.T)
        idx = int(np.argmin(np.abs(vals - 1.0)))
        vec = np.real(vecs[:, idx])
        vec = np.maximum(vec, 0.0)
        total = float(np.sum(vec))
        if total > 1e-12:
            return vec / total
    except np.linalg.LinAlgError:
        pass
    return np.full(n, 1.0 / max(1, n))


def _mean_first_passage_hops(prob):
    n = prob.shape[0]
    out = np.full((n, n), np.nan, dtype=float)
    if n == 0:
        return out
    out[np.arange(n), np.arange(n)] = 0.0
    for target in range(n):
        others = [i for i in range(n) if i != target]
        if not others:
            continue
        q = prob[np.ix_(others, others)]
        try:
            m = np.linalg.solve(np.eye(len(others)) - q, np.ones(len(others)))
            out[others, target] = m
        except np.linalg.LinAlgError:
            pass
    return out


class DynamicHopVoronoiWorker(ComputeWorker):

    result_contract = "HopTrack"

    def __init__(self, p):
        super().__init__()
        self.p = p

    def _cell(self, frame, cache):
        """Return (cell, inv_cell) for a frame, cached by cell index."""
        ci = int(self.p['idxCELL'][frame])
        if ci not in cache:
            cell = np.asarray(self.p['cell_data'][ci], dtype=float)
            cache[ci] = (cell, np.linalg.inv(cell))
        return cache[ci]

    def run(self):
        try:
            self.progress.emit("🔄 Unwrapping coordinates & aligning lattice framework...")
            hLine1 = self.p['xyz_headers'][0] - 1
            N_total = int(self.p['raw_xyz'][hLine1 - 1].strip())
            target_elem = self.p['targetElem']
            r_site = self.p['r_site']
            persist_window = self.p['persist_window']
            dt_ps = self.p['dt_fs'] / 1000.0

            target_indices = [
                i for i in range(N_total)
                if self.p['raw_xyz'][hLine1 + 1 + i].split()[0] == target_elem
            ]
            if not target_indices:
                raise ValueError(f"No atoms found for target ion [{target_elem}].")
            com_mode = self.p.get('comMode', 'None') or 'None'
            if com_mode not in COM_DRIFT_MODES:
                raise ValueError(f"Unknown COM drift mode [{com_mode}].")
            target_set = set(target_indices)
            framework_indices = [i for i in range(N_total) if i not in target_set]
            if "Framework" in com_mode and not framework_indices:
                raise ValueError(
                    "COM drift mode 'Fix Framework Drift' requires at least one "
                    "non-target (framework) atom in the trajectory.")

            numFrames = len(self.p['idxXYZ'])
            N_tgt = len(target_indices)
            coords_all = np.zeros((numFrames, N_tgt, 3))
            all_coords = (np.zeros((numFrames, N_total, 3))
                          if com_mode != 'None' else None)

            for f in range(numFrames):
                if self.isInterruptionRequested():
                    return
                hLine = self.p['xyz_headers'][self.p['idxXYZ'][f]] - 1
                if all_coords is not None:
                    for i in range(N_total):
                        pts = self.p['raw_xyz'][hLine + 1 + i].split()
                        if len(pts) >= 4:
                            all_coords[f, i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]
                    coords_all[f] = all_coords[f, target_indices, :]
                else:
                    for i_idx, g_idx in enumerate(target_indices):
                        pts = self.p['raw_xyz'][hLine + 1 + g_idx].split()
                        coords_all[f, i_idx, :] = [float(pts[1]), float(pts[2]), float(pts[3])]

            # 先做相邻帧 PBC 展开，再在展开后的分数坐标里求参考格点。
            # 这样可以避免“对已回卷坐标直接求平均”在跨边界时把格点拉到盒子中央，
            # 并且对变胞轨迹（NPT）保持仿射一致的分数参考位置。
            if all_coords is None:
                unwrapped_cart, unwrap_diag = unwrap_trajectory(
                    coords_all, self.p['cell_data'], self.p['idxCELL'],
                    cancel_check=self.isInterruptionRequested)
            else:
                unwrapped_all, unwrap_diag = unwrap_trajectory(
                    all_coords, self.p['cell_data'], self.p['idxCELL'],
                    cancel_check=self.isInterruptionRequested)
                corrected_all = remove_com_drift(
                    unwrapped_all, com_mode,
                    framework_indices=(framework_indices
                                       if "Framework" in com_mode else None))
                unwrapped_cart = corrected_all[:, target_indices, :]
            cell_cache = {}
            unwrapped_frac = np.zeros_like(coords_all)
            for f in range(numFrames):
                if self.isInterruptionRequested():
                    return
                _cell, inv_cell = self._cell(f, cell_cache)
                unwrapped_frac[f] = unwrapped_cart[f] @ inv_cell

            eq_frac = float(self.p.get('eqWindowFrac', 0.2))
            eq_window = max(1, min(numFrames, int(round(numFrames * eq_frac))))
            site_frac = np.mean(unwrapped_frac[:eq_window], axis=0)  # (N_tgt, 3)
            if not np.all(np.isfinite(site_frac)):
                raise ValueError("Reference sites are not finite; check trajectory/cell data.")

            # 1. 稳态格点分配与跳跃事件识别
            self.progress.emit("📊 Tracking interstitial site hops and residence intervals...")
            site_assignments = np.zeros((numFrames, N_tgt), dtype=int)
            nearest_site_dist = np.full((numFrames, N_tgt), np.nan)
            for f in range(numFrames):
                if self.isInterruptionRequested():
                    return
                cell, inv_cell = self._cell(f, cell_cache)
                # 在扣除 COM 漂移后的连续分数坐标中做格点匹配
                curr_frac = unwrapped_frac[f]                     # (N_tgt, 3)
                for i in range(N_tgt):
                    diff_frac = curr_frac[i] - site_frac          # (N_sites, 3)
                    min_frac = minimum_image_fractional(diff_frac, cell)
                    dists = np.linalg.norm(min_frac @ cell, axis=1)
                    min_idx = int(np.argmin(dists))
                    nearest_site_dist[f, i] = dists[min_idx]
                    site_assignments[f, i] = min_idx if dists[min_idx] <= r_site else -1
            assigned_mask = site_assignments >= 0
            site_assignment_fraction = float(np.mean(assigned_mask))
            if np.any(assigned_mask) and r_site > 1e-12:
                mean_site_confidence = float(np.mean(
                    np.clip(1.0 - nearest_site_dist[assigned_mask] / r_site, 0.0, 1.0)))
            else:
                mean_site_confidence = 0.0

            hop_events = []
            residence_times = []
            hop_vectors = []
            hop_transition_matrix = np.zeros((N_tgt, N_tgt), dtype=int)
            site_residence_times = [[] for _ in range(N_tgt)]
            hop_reversals = 0
            last_hop = {}

            for i in range(N_tgt):
                curr_site = site_assignments[0, i]
                res_duration = 0
                for f in range(1, numFrames):
                    if self.isInterruptionRequested():
                        return
                    assigned = site_assignments[f, i]
                    if assigned != -1 and assigned != curr_site:
                        future = site_assignments[f: min(f + persist_window, numFrames), i]
                        if np.all(future == assigned):
                            cell, inv_cell = self._cell(f, cell_cache)
                            if curr_site != -1:
                                p_from_frac = site_frac[curr_site]
                            else:
                                p_from_frac = unwrapped_frac[f - 1, i]
                            d_frac = minimum_image_fractional(
                                site_frac[assigned] - p_from_frac, cell)
                            jump_vec = d_frac @ cell
                            jump_d = float(np.linalg.norm(jump_vec))
                            time_ps = f * dt_ps
                            hop_events.append((
                                time_ps, i + 1,
                                f"Site #{curr_site+1}", f"Site #{assigned+1}", jump_d))
                            hop_vectors.append(jump_vec.tolist())
                            if curr_site != -1:
                                hop_transition_matrix[curr_site, assigned] += 1
                                site_residence_times[curr_site].append(
                                    res_duration * dt_ps)
                            if curr_site != -1 and assigned != -1:
                                if last_hop.get(i) == (assigned, curr_site):
                                    hop_reversals += 1
                                last_hop[i] = (curr_site, assigned)
                            elif curr_site == -1:
                                last_hop.pop(i, None)
                            residence_times.append(res_duration * dt_ps)
                            curr_site = assigned
                            res_duration = 1
                        else:
                            res_duration += 1
                    else:
                        res_duration += 1

            hop_vectors = (np.asarray(hop_vectors, dtype=float)
                           if hop_vectors else np.zeros((0, 3), dtype=float))
            site_occupancy = np.array(
                [float(np.mean(site_assignments == j)) for j in range(N_tgt)])
            site_mean_residence = np.array([
                float(np.mean(vals)) if vals else 0.0
                for vals in site_residence_times
            ])
            site_arrivals = hop_transition_matrix.sum(axis=0)
            site_departures = hop_transition_matrix.sum(axis=1)
            coincident_hop_pairs = 0
            coincident_window_ps = max(1, int(persist_window)) * dt_ps
            if len(hop_events) > 1:
                hop_times = np.array([h[0] for h in hop_events], dtype=float)
                hop_ions = np.array([h[1] for h in hop_events])
                order = np.argsort(hop_times)
                hop_times = hop_times[order]
                hop_ions = hop_ions[order]
                same_ion_in_window = Counter()
                left = 0
                for right in range(len(hop_times)):
                    while hop_times[right] - hop_times[left] > coincident_window_ps:
                        same_ion_in_window[hop_ions[left]] -= 1
                        left += 1
                    coincident_hop_pairs += (right - left) - same_ion_in_window[hop_ions[right]]
                    same_ion_in_window[hop_ions[right]] += 1
            if residence_times:
                r_sorted = np.sort(np.asarray(residence_times, dtype=float))
                residence_survival_t = r_sorted
                residence_survival = (
                    np.arange(len(r_sorted), 0, -1, dtype=float) / len(r_sorted))
                residence_median = float(np.median(r_sorted))
                residence_q25 = float(np.percentile(r_sorted, 25))
                residence_q75 = float(np.percentile(r_sorted, 75))
            else:
                residence_survival_t = np.zeros(0, dtype=float)
                residence_survival = np.zeros(0, dtype=float)
                residence_median = 0.0
                residence_q25 = 0.0
                residence_q75 = 0.0
            mean_res_value = float(np.mean(residence_times)) if residence_times else 0.0
            residence_weibull_tau = mean_res_value
            residence_weibull_beta = 1.0
            if len(residence_times) >= 3 and mean_res_value > 1e-8:
                try:
                    from scipy.optimize import curve_fit
                    def _weibull_survival(t, tau, beta):
                        return np.exp(-np.power(t / tau, beta))
                    popt, _pcov = curve_fit(
                        _weibull_survival, residence_survival_t, residence_survival,
                        p0=(mean_res_value, 1.0), bounds=((1e-8, 0.1), (np.inf, 5.0)),
                        maxfev=5000)
                    residence_weibull_tau = float(popt[0])
                    residence_weibull_beta = float(popt[1])
                except (RuntimeError, ValueError, TypeError, FloatingPointError):
                    pass

            # 2. 动态 Voronoi 拓扑与通道喉道半径求解 (Dynamic Bottleneck Throat Radius)
            self.progress.emit("🌐 Performing dynamic Voronoi tessellation and bottleneck analysis...")
            time_ps_arr = np.arange(numFrames) * dt_ps
            bottleneck_radius_t = np.zeros(numFrames)
            vor_index_timeline = defaultdict(lambda: np.zeros(numFrames))

            step_stride = max(1, numFrames // 100)
            sample_frames = list(range(0, numFrames, step_stride))
            bottleneck_site_samples = np.full((len(sample_frames), N_tgt), np.nan)

            if HAS_SCIPY_VORONOI and N_tgt >= 4:
                for sample_i, f in enumerate(sample_frames):
                    if self.isInterruptionRequested():
                        return
                    cell, _inv_cell = self._cell(f, cell_cache)
                    f_coords = coords_all[f]

                    super_pts = []
                    for ix in [-1, 0, 1]:
                        for iy in [-1, 0, 1]:
                            for iz in [-1, 0, 1]:
                                shift = ix * cell[0] + iy * cell[1] + iz * cell[2]
                                for c in f_coords:
                                    super_pts.append(c + shift)

                    vor = Voronoi(super_pts)
                    center_offset = 13 * N_tgt

                    frame_throats = []
                    for i_t in range(N_tgt):
                        site_throats = []
                        c_idx = center_offset + i_t
                        r_idx = vor.point_region[c_idx]
                        v_indices = vor.regions[r_idx]
                        if -1 in v_indices or len(v_indices) < 4:
                            continue

                        n_p = defaultdict(int)
                        for ridge_pts, ridge_verts in zip(vor.ridge_points, vor.ridge_vertices):
                            if c_idx in ridge_pts and -1 not in ridge_verts:
                                poly_pts = vor.vertices[ridge_verts]
                                v0 = poly_pts[0]
                                area = 0.5 * sum(
                                    np.linalg.norm(np.cross(poly_pts[m] - v0, poly_pts[m + 1] - v0))
                                    for m in range(1, len(poly_pts) - 1)
                                ) if len(poly_pts) >= 3 else 0.0
                                if area > 0.05:
                                    n_p[len(ridge_verts)] += 1
                                    throat_r = float(np.sqrt(area / np.pi))
                                    frame_throats.append(throat_r)
                                    site_throats.append(throat_r)

                        idx_s = f"<{n_p[3]},{n_p[4]},{n_p[5]},{n_p[6]}>"
                        vor_index_timeline[idx_s][f] += 1
                        if site_throats:
                            bottleneck_site_samples[sample_i, i_t] = float(
                                np.mean(site_throats))

                    if frame_throats:
                        bottleneck_radius_t[f] = np.mean(frame_throats)

                if len(sample_frames) > 1:
                    bottleneck_radius_t = np.interp(
                        np.arange(numFrames), sample_frames,
                        bottleneck_radius_t[sample_frames])

            bottleneck_site_t = np.zeros((N_tgt, numFrames), dtype=float)
            if HAS_SCIPY_VORONOI and N_tgt >= 4:
                for i_t in range(N_tgt):
                    vals = bottleneck_site_samples[:, i_t]
                    finite = np.isfinite(vals)
                    if not np.any(finite):
                        continue
                    if len(sample_frames) > 1:
                        bottleneck_site_t[i_t] = np.interp(
                            np.arange(numFrames), np.asarray(sample_frames)[finite],
                            vals[finite])
                    else:
                        bottleneck_site_t[i_t, :] = vals[finite][0]

            hop_bottleneck_radii = []
            if hop_events:
                for h in hop_events:
                    frame_idx = (int(round(h[0] / dt_ps)) if dt_ps > 0 else 0)
                    frame_idx = min(max(frame_idx, 0), max(0, numFrames - 1))
                    hop_bottleneck_radii.append(float(bottleneck_radius_t[frame_idx]))
            positive_bottlenecks = [v for v in hop_bottleneck_radii if v > 0]
            mean_bottleneck_at_hops = (
                float(np.mean(positive_bottlenecks)) if positive_bottlenecks else 0.0)

            site_transition_prob = _transition_probability(hop_transition_matrix)
            site_stationary = _stationary_distribution(site_transition_prob)
            site_mfpt_hops = _mean_first_passage_hops(site_transition_prob)

            hop_cluster_sizes = []
            if hop_events:
                sorted_times = np.sort(np.asarray([h[0] for h in hop_events], dtype=float))
                current_size = 1
                for t_prev, t_next in zip(sorted_times[:-1], sorted_times[1:]):
                    if t_next - t_prev <= coincident_window_ps:
                        current_size += 1
                    else:
                        hop_cluster_sizes.append(current_size)
                        current_size = 1
                hop_cluster_sizes.append(current_size)
            hop_cluster_sizes = np.asarray(hop_cluster_sizes, dtype=int)
            multi_hop_cluster_count = int(np.sum(hop_cluster_sizes >= 2))
            max_hop_cluster_size = int(np.max(hop_cluster_sizes)) if hop_cluster_sizes.size else 0
            hop_fraction_in_multi_clusters = (
                float(np.sum(hop_cluster_sizes[hop_cluster_sizes >= 2]) / len(hop_events))
                if hop_events else 0.0)

            unwrap_warning = format_ambiguity_warning(unwrap_diag)
            if unwrap_warning:
                self.progress.emit("⚠️ " + unwrap_warning)

            result = {
                'time_ps': time_ps_arr,
                'hop_events': hop_events,
                'hop_vectors': hop_vectors,
                'residence_times': residence_times,
                'residence_survival_t': residence_survival_t,
                'residence_survival': residence_survival,
                'residence_median': residence_median,
                'residence_q25': residence_q25,
                'residence_q75': residence_q75,
                'residence_weibull_tau': residence_weibull_tau,
                'residence_weibull_beta': residence_weibull_beta,
                'hop_reversals': int(hop_reversals),
                'coincident_hop_pairs': int(coincident_hop_pairs),
                'coincident_window_ps': float(coincident_window_ps),
                'hop_cluster_sizes': hop_cluster_sizes,
                'multi_hop_cluster_count': multi_hop_cluster_count,
                'max_hop_cluster_size': max_hop_cluster_size,
                'hop_fraction_in_multi_clusters': hop_fraction_in_multi_clusters,
                'site_assignment_fraction': site_assignment_fraction,
                'mean_site_confidence': mean_site_confidence,
                'site_labels': [f'Site #{j+1}' for j in range(N_tgt)],
                'site_occupancy': site_occupancy,
                'site_mean_residence': site_mean_residence,
                'site_arrivals': site_arrivals,
                'site_departures': site_departures,
                'site_transition_matrix': hop_transition_matrix,
                'site_transition_prob': site_transition_prob,
                'site_stationary': site_stationary,
                'site_mfpt_hops': site_mfpt_hops,
                'bottleneck_radius_t': bottleneck_radius_t,
                'bottleneck_site_t': bottleneck_site_t,
                'hop_bottleneck_radii': hop_bottleneck_radii,
                'mean_bottleneck_at_hops': mean_bottleneck_at_hops,
                'vor_index_timeline': dict(vor_index_timeline),
                'targetElem': target_elem,
                'N_tgt': N_tgt,
                'unwrap_diagnostics': unwrap_diag,
                'metadata': {
                    'eq_window_frames': int(eq_window),
                    'eq_window_fraction': eq_frac,
                    'r_site': float(r_site),
                    'persist_window': int(persist_window),
                    'dt_fs': float(self.p['dt_fs']),
                    'reference_sites_frac': site_frac,
                    'n_frames': int(numFrames),
                    'site_reference': 'unwrapped fractional mean over first eq_window frames',
                    'minimum_image': 'per-frame lattice, triclinic-safe shortest image',
                    'com_mode': com_mode,
                    'com_reference_frame': 0,
                    'com_framework_atom_count': (
                        len(framework_indices) if "Framework" in com_mode else None),
                    'com_all_atom_count': (N_total if com_mode == 'Fix All Atoms Drift' else None),
                    'voronoi_sublattice': ('target_ions_only'
                                            if (HAS_SCIPY_VORONOI and N_tgt >= 4) else None),
                },
            }
            self.progress.emit("✅ Dynamic hopping & Voronoi analysis completed!")
            self.publish_result(result)
        except ComputeCancelled:
            return
        except Exception as e:
            self.error.emit(f"Analysis failed: {str(e)}")
