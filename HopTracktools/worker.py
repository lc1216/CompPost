import numpy as np
from collections import defaultdict

from comppost_core.pbc import (
    format_ambiguity_warning,
    minimum_image_fractional,
    unwrap_trajectory,
)
from comppost_core.cancellation import ComputeCancelled
from comppost_core.worker import ComputeWorker

try:
    from scipy.spatial import Voronoi
    HAS_SCIPY_VORONOI = True
except ImportError:
    HAS_SCIPY_VORONOI = False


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

            numFrames = len(self.p['idxXYZ'])
            N_tgt = len(target_indices)
            coords_all = np.zeros((numFrames, N_tgt, 3))

            for f in range(numFrames):
                if self.isInterruptionRequested():
                    return
                hLine = self.p['xyz_headers'][self.p['idxXYZ'][f]] - 1
                for i_idx, g_idx in enumerate(target_indices):
                    pts = self.p['raw_xyz'][hLine + 1 + g_idx].split()
                    coords_all[f, i_idx, :] = [float(pts[1]), float(pts[2]), float(pts[3])]

            # 先做相邻帧 PBC 展开，再在展开后的分数坐标里求参考格点。
            # 这样可以避免“对已回卷坐标直接求平均”在跨边界时把格点拉到盒子中央，
            # 并且对变胞轨迹（NPT）保持仿射一致的分数参考位置。
            unwrapped_cart, unwrap_diag = unwrap_trajectory(
                coords_all, self.p['cell_data'], self.p['idxCELL'],
                cancel_check=self.isInterruptionRequested)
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
            for f in range(numFrames):
                if self.isInterruptionRequested():
                    return
                cell, inv_cell = self._cell(f, cell_cache)
                curr_frac = coords_all[f] @ inv_cell              # (N_tgt, 3)
                for i in range(N_tgt):
                    diff_frac = curr_frac[i] - site_frac          # (N_sites, 3)
                    min_frac = minimum_image_fractional(diff_frac, cell)
                    dists = np.linalg.norm(min_frac @ cell, axis=1)
                    min_idx = int(np.argmin(dists))
                    site_assignments[f, i] = min_idx if dists[min_idx] <= r_site else -1

            hop_events = []
            residence_times = []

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
                            jump_d = float(np.linalg.norm(d_frac @ cell))
                            time_ps = f * dt_ps
                            hop_events.append((
                                time_ps, i + 1,
                                f"Site #{curr_site+1}", f"Site #{assigned+1}", jump_d))
                            residence_times.append(res_duration * dt_ps)
                            curr_site = assigned
                            res_duration = 1
                        else:
                            res_duration += 1
                    else:
                        res_duration += 1

            # 2. 动态 Voronoi 拓扑与通道喉道半径求解 (Dynamic Bottleneck Throat Radius)
            self.progress.emit("🌐 Performing dynamic Voronoi tessellation and bottleneck analysis...")
            time_ps_arr = np.arange(numFrames) * dt_ps
            bottleneck_radius_t = np.zeros(numFrames)
            vor_index_timeline = defaultdict(lambda: np.zeros(numFrames))

            step_stride = max(1, numFrames // 100)
            sample_frames = list(range(0, numFrames, step_stride))

            if HAS_SCIPY_VORONOI and N_tgt >= 4:
                for f in sample_frames:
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
                                    frame_throats.append(np.sqrt(area / np.pi))

                        idx_s = f"<{n_p[3]},{n_p[4]},{n_p[5]},{n_p[6]}>"
                        vor_index_timeline[idx_s][f] += 1

                    if frame_throats:
                        bottleneck_radius_t[f] = np.mean(frame_throats)

                if len(sample_frames) > 1:
                    bottleneck_radius_t = np.interp(
                        np.arange(numFrames), sample_frames,
                        bottleneck_radius_t[sample_frames])

            unwrap_warning = format_ambiguity_warning(unwrap_diag)
            if unwrap_warning:
                self.progress.emit("⚠️ " + unwrap_warning)

            result = {
                'time_ps': time_ps_arr,
                'hop_events': hop_events,
                'residence_times': residence_times,
                'bottleneck_radius_t': bottleneck_radius_t,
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
