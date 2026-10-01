import numpy as np
from collections import defaultdict
from PyQt6.QtCore import QThread, pyqtSignal

try:
    from scipy.spatial import Voronoi
    HAS_SCIPY_VORONOI = True
except ImportError:
    HAS_SCIPY_VORONOI = False

class DynamicHopVoronoiWorker(QThread):
    # 自定义完成信号命名为 result，避免遮蔽 QThread 内置的 finished 信号，
    # 否则该线程对象在窗口关闭时无法正确触发 Qt 内部清理。
    result = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, p):
        super().__init__()
        self.p = p

    def run(self):
        try:
            self.progress.emit("🔄 Unwrapping coordinates & aligning lattice framework...")
            hLine1 = self.p['xyz_headers'][0] - 1
            N_total = int(self.p['raw_xyz'][hLine1 - 1].strip())
            target_elem = self.p['targetElem']
            r_site = self.p['r_site']
            persist_window = self.p['persist_window']
            dt_ps = self.p['dt_fs'] / 1000.0

            target_indices = [i for i in range(N_total) if self.p['raw_xyz'][hLine1 + 1 + i].split()[0] == target_elem]
            if not target_indices:
                raise ValueError(f"No atoms found for target ion [{target_elem}].")

            numFrames = len(self.p['idxXYZ'])
            N_tgt = len(target_indices)
            coords_all = np.zeros((numFrames, N_tgt, 3))

            for f in range(numFrames):
                hLine = self.p['xyz_headers'][self.p['idxXYZ'][f]] - 1
                for i_idx, g_idx in enumerate(target_indices):
                    pts = self.p['raw_xyz'][hLine + 1 + g_idx].split()
                    coords_all[f, i_idx, :] = [float(pts[1]), float(pts[2]), float(pts[3])]

            base_L = self.p['cell_data'][self.p['idxCELL'][0]]
            inv_base_L = np.linalg.inv(base_L)

            # 🌟 增强点：使用前 20% 平衡态的时均坐标作为稳态格点参考（减少初温与热震荡假象）
            eq_window = max(1, int(numFrames * 0.2))
            base_coords = np.mean(coords_all[:eq_window], axis=0)

            # 1. 稳态格点分配与跳跃事件识别
            self.progress.emit("📊 Tracking interstitial site hops and residence intervals...")
            site_assignments = np.zeros((numFrames, N_tgt), dtype=int)
            for f in range(numFrames):
                curr_c = coords_all[f]
                for i in range(N_tgt):
                    diff = curr_c[i] - base_coords
                    diff_frac = diff @ inv_base_L
                    diff_frac -= np.round(diff_frac)
                    dist = np.linalg.norm(diff_frac @ base_L, axis=1)
                    min_idx = np.argmin(dist)
                    site_assignments[f, i] = min_idx if dist[min_idx] <= r_site else -1

            hop_events = []
            residence_times = []

            for i in range(N_tgt):
                curr_site = site_assignments[0, i]
                res_duration = 0
                for f in range(1, numFrames):
                    assigned = site_assignments[f, i]
                    if assigned != -1 and assigned != curr_site:
                        future = site_assignments[f: min(f + persist_window, numFrames), i]
                        if np.all(future == assigned):
                            p_from = base_coords[curr_site] if curr_site != -1 else coords_all[f-1, i]
                            p_to = base_coords[assigned]
                            d_vec = (p_to - p_from) @ inv_base_L
                            d_vec -= np.round(d_vec)
                            jump_d = np.linalg.norm(d_vec @ base_L)
                            time_ps = f * dt_ps
                            hop_events.append((time_ps, i + 1, f"Site #{curr_site+1}", f"Site #{assigned+1}", jump_d))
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
                    L = self.p['cell_data'][self.p['idxCELL'][f]]
                    f_coords = coords_all[f]
                    
                    super_pts = []
                    for ix in [-1, 0, 1]:
                        for iy in [-1, 0, 1]:
                            for iz in [-1, 0, 1]:
                                shift = ix * L[0] + iy * L[1] + iz * L[2]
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
                                area = 0.5 * sum(np.linalg.norm(np.cross(poly_pts[m]-v0, poly_pts[m+1]-v0)) for m in range(1, len(poly_pts)-1)) if len(poly_pts) >= 3 else 0.0
                                if area > 0.05:
                                    n_p[len(ridge_verts)] += 1
                                    frame_throats.append(np.sqrt(area / np.pi))

                        idx_s = f"<{n_p[3]},{n_p[4]},{n_p[5]},{n_p[6]}>"
                        vor_index_timeline[idx_s][f] += 1

                    if frame_throats:
                        bottleneck_radius_t[f] = np.mean(frame_throats)

                if len(sample_frames) > 1:
                    bottleneck_radius_t = np.interp(np.arange(numFrames), sample_frames, bottleneck_radius_t[sample_frames])

            result = {
                'time_ps': time_ps_arr,
                'hop_events': hop_events,
                'residence_times': residence_times,
                'bottleneck_radius_t': bottleneck_radius_t,
                'vor_index_timeline': dict(vor_index_timeline),
                'targetElem': target_elem,
                'N_tgt': N_tgt
            }
            self.progress.emit("✅ Dynamic hopping & Voronoi analysis completed!")
            self.result.emit(result)
        except Exception as e:
            self.error.emit(f"Analysis failed: {str(e)}")