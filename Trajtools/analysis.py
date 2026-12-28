"""Trajtools 的纯计算内核（**不依赖 Qt**）。

这些函数原先以 ``@staticmethod`` 形式挂在各个 QWidget tab 上，带来三个问题：
数值测试必须先 import PyQt；tab 之间互相调用对方的私有方法；物理逻辑与 UI
生命周期纠缠在一起。

迁到这里之后，tab 只负责收集参数、启动 worker、渲染结果；单元测试可以直接
``import Trajtools.analysis``，无需图形环境。
"""
import os
from collections import Counter, defaultdict

import numpy as np

from comppost_core.cancellation import check_cancel
from comppost_core.pbc import minimum_image_fractional

# ---------------------------------------------------------------------------
# 可选依赖探测
# ---------------------------------------------------------------------------
try:
    from scipy.spatial import Voronoi, ConvexHull
    HAS_SCIPY_VORONOI = True
except ImportError:                      # pragma: no cover - 环境相关
    Voronoi = None
    ConvexHull = None
    HAS_SCIPY_VORONOI = False

#: 凸包可用性（与 scipy.spatial 可用性一致，保留旧名字）
HAS_HULL = HAS_SCIPY_VORONOI

try:
    # SciPy >= 1.15：sph_harm_y(n, m, theta, phi)，theta=极角, phi=方位角（与物理记号一致）
    from scipy.special import sph_harm_y as _sph_harm_y
    _SPH_MODE = "y"
except ImportError:                      # pragma: no cover - 环境相关
    _sph_harm_y = None
    try:
        # SciPy < 1.15（现已 deprecated）：sph_harm(m, n, theta, phi)
        # 注意其约定为 theta=方位角, phi=极角，与物理记号相反。
        from scipy.special import sph_harm as _sph_harm_legacy
        _SPH_MODE = "legacy"
    except ImportError:
        _sph_harm_legacy = None
        _SPH_MODE = None

HAS_SCIPY = _SPH_MODE is not None


def _spherical_harmonic(m, l, theta, phi):
    """返回 Y_lm(theta, phi)，其中 ``theta`` 为极角(0..π)、``phi`` 为方位角(0..2π)。

    两个 SciPy API 的参数约定**不同**，混用会破坏 q_l 的旋转不变性：

    * ``sph_harm_y(n, m, theta, phi)``  —— theta=polar, phi=azimuthal
    * ``sph_harm(m, n, theta, phi)``    —— theta=**azimuthal**, phi=**polar**（相反！）

    因此旧 API 必须以 ``(m, l, phi, theta)`` 的顺序调用。
    """
    if _SPH_MODE == "y":
        return _sph_harm_y(l, m, theta, phi)
    return _sph_harm_legacy(m, l, phi, theta)


# ---------------------------------------------------------------------------
# 几何工具
# ---------------------------------------------------------------------------
def calculate_polygon_area_3d(pts):
    """计算三维空间任意凸多边形平面的面积"""
    if len(pts) < 3:
        return 0.0
    v0 = pts[0]
    area = 0.0
    for i in range(1, len(pts) - 1):
        v1 = pts[i] - v0
        v2 = pts[i + 1] - v0
        area += 0.5 * np.linalg.norm(np.cross(v1, v2))
    return area


# ---------------------------------------------------------------------------
# Steinhardt 取向序参量
# ---------------------------------------------------------------------------
def compute_local_steinhardt(coords, elements, cell, center_indices,
                             ligand_filter="All", r_max=3.5, l_list=(4, 6),
                             cancel_check=None):
    """针对配位阴离子壳层严格计算 Steinhardt 取向序参量 q_l"""
    inv_cell = np.linalg.inv(cell)
    results = {l: [] for l in l_list}
    cn_list = []

    for c_idx in center_indices:
        check_cancel(cancel_check)
        c_pos = coords[c_idx]
        c_frac = c_pos @ inv_cell

        neigh_vecs = []
        neigh_dists = []

        for j in range(len(elements)):
            if j == c_idx:
                continue
            if ligand_filter != "All" and elements[j] != ligand_filter:
                continue

            delta_f = minimum_image_fractional((coords[j] @ inv_cell) - c_frac, cell)
            cart_vec = delta_f @ cell
            d = np.linalg.norm(cart_vec)
            if 0.1 <= d <= r_max:
                neigh_vecs.append(cart_vec)
                neigh_dists.append(d)

        n_b = len(neigh_vecs)
        cn_list.append(n_b)

        if n_b < 2:
            for l in l_list:
                results[l].append(0.0)
            continue

        neigh_vecs = np.array(neigh_vecs)
        neigh_dists = np.array(neigh_dists)

        theta = np.arccos(np.clip(neigh_vecs[:, 2] / neigh_dists, -1.0, 1.0))
        phi = np.arctan2(neigh_vecs[:, 1], neigh_vecs[:, 0]) % (2 * np.pi)

        for l in l_list:
            q_m_sum = 0.0
            for m in range(-l, l + 1):
                y_lm = _spherical_harmonic(m, l, theta, phi)
                q_lm_bar = np.mean(y_lm)
                q_m_sum += np.abs(q_lm_bar) ** 2
            q_l = np.sqrt((4.0 * np.pi / (2 * l + 1)) * q_m_sum)
            results[l].append(q_l)

    return results, np.array(cn_list)


# ---------------------------------------------------------------------------
# RDF
# ---------------------------------------------------------------------------
def compute_rdf(coords, elements, cell, center_indices, target_mask,
                r_min, r_max, dr, sigma, cancel_check=None):
    """最小镜像法统计对间距，归一化为 g(r) 并给出积分 N(r)。

    返回 None 表示截断范围内没有任何原子对。
    """
    inv_cell = np.linalg.inv(cell)
    vol = np.abs(np.linalg.det(cell))
    n_targets = np.sum(target_mask)
    rho = n_targets / vol if vol > 0 else 1.0

    bins = np.arange(r_min, r_max + dr, dr)
    r_grid = 0.5 * (bins[:-1] + bins[1:])

    all_dists = []
    for c_idx in center_indices:
        check_cancel(cancel_check)
        c_frac = coords[c_idx] @ inv_cell

        sub_mask = target_mask.copy()
        sub_mask[c_idx] = False
        sub_indices = np.where(sub_mask)[0]
        if len(sub_indices) == 0:
            continue

        delta_f = minimum_image_fractional((coords[sub_indices] @ inv_cell) - c_frac, cell)
        dists = np.linalg.norm(delta_f @ cell, axis=1)
        valid = (dists >= r_min) & (dists <= r_max)
        all_dists.extend(dists[valid])

    if not all_dists:
        return None

    counts, _ = np.histogram(all_dists, bins=bins)
    shell_vols = (4.0 / 3.0) * np.pi * (bins[1:] ** 3 - bins[:-1] ** 3)
    ideal_counts = rho * shell_vols * len(center_indices)
    gr = counts / ideal_counts if np.all(ideal_counts > 0) else counts.astype(float)

    if sigma > 0:
        from scipy.ndimage import gaussian_filter1d
        gr = gaussian_filter1d(gr, sigma=sigma / dr)

    nr = np.cumsum(counts) / float(len(center_indices))
    return {"r_grid": r_grid, "gr": gr, "nr": nr}


def mean_coordination_number(coords, cell, center_indices, ligand_indices,
                             r_min, r_max, cancel_check=None):
    """直接统计截断半径内的平均配位数，不构建 RDF 直方图。"""
    coords = np.asarray(coords, dtype=float)
    cell = np.asarray(cell, dtype=float)
    ligand_indices = np.asarray(ligand_indices, dtype=int)
    inv_cell = np.linalg.inv(cell)
    total = 0
    for c_idx in center_indices:
        check_cancel(cancel_check)
        others = ligand_indices[ligand_indices != c_idx]
        if len(others) == 0:
            continue
        delta_f = minimum_image_fractional(
            coords[others] @ inv_cell - coords[c_idx] @ inv_cell, cell)
        dists = np.linalg.norm(delta_f @ cell, axis=1)
        total += int(np.count_nonzero((dists >= r_min) & (dists <= r_max)))
    if len(center_indices) == 0:
        return np.nan
    return total / float(len(center_indices))


# ---------------------------------------------------------------------------
# Voronoi
# ---------------------------------------------------------------------------
def compute_voronoi(coords, elements, cell, atom_labels, center_indices,
                    l_filter, a_min, cancel_check=None, *,
                    compute_volume=True, compute_topology=True,
                    collect_connectivity=True):
    """构建 3x3x3 超胞，求解中心胞原子的 Voronoi 拓扑与连通网络。

    逐帧分析只需要体积或只需要拓扑指数时，可通过关键字开关跳过无用的
    ConvexHull / 面统计；默认值保持静态 Voronoi 标签页的完整输出。
    """
    coords = np.asarray(coords, dtype=float)
    cell = np.asarray(cell, dtype=float)
    N_orig = len(coords)
    shifts = np.array([
        ix * cell[0] + iy * cell[1] + iz * cell[2]
        for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)
    ], dtype=float)
    super_pts = (coords[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    orig_indices = np.tile(np.arange(N_orig), len(shifts))

    vor = Voronoi(super_pts)

    voronoi_results = []
    connectivity_pairs = []
    index_histogram = defaultdict(int)
    vols_list = []
    failed_hulls = 0
    need_facets = compute_topology or collect_connectivity

    # 预先把棱按端点归组。若对每个中心都遍历全部棱，复杂体系会发生
    # O(n_centers * n_ridges) 的全表扫描；这是逐帧/静态 Voronoi 的主要热点。
    ridges_by_point = defaultdict(list)
    if need_facets:
        for ridge_pts, ridge_verts in zip(vor.ridge_points, vor.ridge_vertices):
            if -1 in ridge_verts:
                continue
            p0, p1 = int(ridge_pts[0]), int(ridge_pts[1])
            ridges_by_point[p0].append((p1, ridge_verts))
            ridges_by_point[p1].append((p0, ridge_verts))

    # 中心胞原子的全局索引区间在原点偏移段 (ix=0, iy=0, iz=0)
    center_block_offset = 13 * N_orig  # 3x3x3 中间第 14 个块为原点晶胞

    for c_local_idx in center_indices:
        check_cancel(cancel_check)
        c_global_idx = center_block_offset + c_local_idx
        c_label = atom_labels[c_local_idx]

        region_idx = vor.point_region[c_global_idx]
        vert_indices = vor.regions[region_idx]

        if -1 in vert_indices or len(vert_indices) < 4:
            continue

        cell_verts = vor.vertices[vert_indices]

        vor_vol = 0.0
        if compute_volume:
            try:
                vor_vol = ConvexHull(cell_verts).volume
            except Exception:
                failed_hulls += 1

        n_poly = defaultdict(int)
        valid_facets = 0
        tot_surface_area = 0.0

        if need_facets:
            for other_pt, ridge_verts in ridges_by_point.get(c_global_idx, ()):
                other_orig_idx = orig_indices[other_pt]
                other_elem = elements[other_orig_idx]

                if l_filter != "All Elements" and other_elem != l_filter:
                    continue

                poly_pts = vor.vertices[ridge_verts]
                facet_area = calculate_polygon_area_3d(poly_pts)

                if facet_area >= a_min:
                    if compute_topology:
                        valid_facets += 1
                        tot_surface_area += facet_area
                        n_poly[len(ridge_verts)] += 1
                    if collect_connectivity:
                        inter_dist = np.linalg.norm(
                            super_pts[c_global_idx] - super_pts[other_pt])
                        connectivity_pairs.append((
                            c_label, atom_labels[other_orig_idx],
                            "Face-Sharing (FS)", facet_area, inter_dist,
                        ))

        if compute_topology:
            index_str = f"<{n_poly[3]},{n_poly[4]},{n_poly[5]},{n_poly[6]}>"
            index_histogram[index_str] += 1
        else:
            index_str = ""
        voronoi_results.append(
            (c_label, index_str, vor_vol, valid_facets, tot_surface_area))
        if vor_vol > 0:
            vols_list.append(vor_vol)

    return {
        "voronoi_results": voronoi_results,
        "connectivity_pairs": connectivity_pairs,
        "index_histogram": dict(index_histogram),
        "vols_list": vols_list,
        "failed_hulls": failed_hulls,
    }


# ---------------------------------------------------------------------------
# 配位（键长 / 键角 / ECoN）
# ---------------------------------------------------------------------------
def compute_coordination(coords, elements, cell, atom_labels, center_indices,
                         ligand_filter, r_min, r_max, ideal_target, cancel_check=None):
    """键长、键角、Hoppe ECoN 与 Robinson/Baur 畸变。"""
    inv_cell = np.linalg.inv(cell)
    bond_lengths_data, bond_angles_data = [], []
    last_bond_lengths, last_bond_angles = [], []
    site_correlations = []
    econ_total_list = []

    for c_idx in center_indices:
        check_cancel(cancel_check)
        c_label = atom_labels[c_idx]
        c_frac = coords[c_idx] @ inv_cell
        coordinating_ligands = []
        site_bonds = []

        for j in range(len(elements)):
            if j == c_idx:
                continue
            if ligand_filter != "All Elements" and elements[j] != ligand_filter:
                continue
            delta_f = minimum_image_fractional((coords[j] @ inv_cell) - c_frac, cell)
            cart_vec = delta_f @ cell
            dist = np.linalg.norm(cart_vec)
            if r_min <= dist <= r_max:
                site_bonds.append(dist)
                coordinating_ligands.append((atom_labels[j], cart_vec, dist))

        # Hoppe 有效配位数 ECoN
        if site_bonds:
            arr = np.array(site_bonds)
            d_min = np.min(arr)
            d_av = (np.sum(arr * np.exp(1.0 - (arr / d_min) ** 6)) /
                    np.sum(np.exp(1.0 - (arr / d_min) ** 6)))
            w_i = np.exp(1.0 - (arr / d_av) ** 6)
            econ_total_list.append(np.sum(w_i))

            for k, (l_lbl, c_vec, d_val) in enumerate(coordinating_ligands):
                bond_lengths_data.append((c_label, l_lbl, d_val, w_i[k]))
                last_bond_lengths.append(d_val)

        # 键角计算与畸变分析
        n_l = len(coordinating_ligands)
        if n_l >= 2:
            for i in range(n_l):
                for j in range(i + 1, n_l):
                    v1, v2 = coordinating_ligands[i][1], coordinating_ligands[j][1]
                    cos_t = np.clip(
                        np.dot(v1, v2) / (coordinating_ligands[i][2] * coordinating_ligands[j][2]),
                        -1.0, 1.0)
                    ang = np.degrees(np.arccos(cos_t))
                    dev = np.abs(ang - ideal_target)
                    bond_angles_data.append((
                        c_label,
                        f"{coordinating_ligands[i][0]}-{c_label}-{coordinating_ligands[j][0]}",
                        ang, dev))
                    last_bond_angles.append(ang)

                    avg_d = 0.5 * (coordinating_ligands[i][2] + coordinating_ligands[j][2])
                    site_correlations.append((c_label, avg_d, ang))

    return {
        "bond_lengths_data": bond_lengths_data,
        "bond_angles_data": bond_angles_data,
        "last_bond_lengths": last_bond_lengths,
        "last_bond_angles": last_bond_angles,
        "site_correlations": site_correlations,
        "econ_total_list": econ_total_list,
    }


# ---------------------------------------------------------------------------
# 多面体应变 / 形状
# ---------------------------------------------------------------------------
def compute_strain(coords, elements, cell, atom_labels, center_indices,
                   l_filter, r_min, r_max, cancel_check=None):
    """逐中心原子构建凸包，求体积、表面积与球形度。"""
    inv_cell = np.linalg.inv(cell)
    poly_data = []
    failed_hulls = 0

    for c_idx in center_indices:
        check_cancel(cancel_check)
        c_label = atom_labels[c_idx]
        c_pos = coords[c_idx]
        c_frac = c_pos @ inv_cell

        cluster_pts = []
        for j in range(len(elements)):
            if j == c_idx:
                continue
            if l_filter != "All Elements" and elements[j] != l_filter:
                continue

            delta_f = minimum_image_fractional((coords[j] @ inv_cell) - c_frac, cell)
            cart_vec = delta_f @ cell
            dist = np.linalg.norm(cart_vec)
            if r_min <= dist <= r_max:
                cluster_pts.append(c_pos + cart_vec)

        cn = len(cluster_pts)
        if cn >= 4:
            try:
                hull = ConvexHull(cluster_pts)
                vol = hull.volume
                area = hull.area
                # 球形度 (Sphericity)
                sphericity = ((np.pi ** (1 / 3)) * ((6.0 * vol) ** (2 / 3)) / area
                              if area > 1e-4 else 0.0)
                poly_data.append((c_label, cn, vol, area, sphericity))
            except Exception:
                failed_hulls += 1

    return {"poly_data": poly_data, "failed_hulls": failed_hulls}


# ---------------------------------------------------------------------------
# 连通性
# ---------------------------------------------------------------------------
def compute_connectivity(coords, elements, cell, atom_labels, el1, el2,
                         anion_filter, r_cut, cancel_check=None):
    """按共享阴离子数判定顶点/棱/面连接，并统计 d(M-M)。"""
    inv_cell = np.linalg.inv(cell)
    indices_1 = np.where(elements == el1)[0]
    indices_2 = np.where(elements == el2)[0]

    cage_dict = {}
    target_centers = sorted(list(set(np.concatenate([indices_1, indices_2]))))

    for c_idx in target_centers:
        check_cancel(cancel_check)
        c_frac = coords[c_idx] @ inv_cell
        coordinating_anions = []
        for a_idx, a_el in enumerate(elements):
            if a_idx == c_idx:
                continue
            if a_el != anion_filter:
                continue
            delta_f = minimum_image_fractional((coords[a_idx] @ inv_cell) - c_frac, cell)
            dist = np.linalg.norm(delta_f @ cell)
            if dist <= r_cut:
                coordinating_anions.append(a_idx)
        cage_dict[c_idx] = set(coordinating_anions)

    connectivity_records = []
    counts_type = {"Corner-Sharing (CS)": 0, "Edge-Sharing (ES)": 0, "Face-Sharing (FS)": 0}
    distances_by_type = defaultdict(list)

    for i_pos, idx1 in enumerate(indices_1):
        check_cancel(cancel_check)
        start_j = (i_pos + 1) if el1 == el2 else 0
        for idx2 in indices_2[start_j:]:
            if idx1 == idx2:
                continue

            shared_anions = cage_dict[idx1].intersection(cage_dict[idx2])
            n_shared = len(shared_anions)
            if n_shared == 0:
                continue

            if n_shared == 1:
                conn_type = "Corner-Sharing (CS)"
            elif n_shared == 2:
                conn_type = "Edge-Sharing (ES)"
            else:
                conn_type = "Face-Sharing (FS)"

            counts_type[conn_type] += 1

            delta_f = minimum_image_fractional((coords[idx2] @ inv_cell) - (coords[idx1] @ inv_cell), cell)
            d_cc = np.linalg.norm(delta_f @ cell)
            distances_by_type[conn_type].append(d_cc)

            anion_str = ", ".join([atom_labels[a] for a in sorted(list(shared_anions))])
            connectivity_records.append((
                atom_labels[idx1], atom_labels[idx2], conn_type, n_shared, anion_str, d_cc
            ))

    return {
        "connectivity_records": connectivity_records,
        "counts_type": counts_type,
        "distances_by_type": {k: list(v) for k, v in distances_by_type.items()},
    }


# ---------------------------------------------------------------------------
# 多面体切片导出（纯计算 + 文件写出）
# ---------------------------------------------------------------------------
def extract_polyhedra(coords, elements, cell, atom_labels, c_elem, l_elem_filter,
                      cutoff, vac, center_to_origin, filter_str, out_dir, cancel_check=None):
    """把每个中心原子的配位多面体切片为独立 POSCAR。

    不访问任何 Qt 控件；日志以字符串列表返回，由 GUI 线程负责显示。
    """
    all_center_indices = np.where(elements == c_elem)[0]

    if not filter_str or filter_str == 'all':
        active_indices = all_center_indices
    else:
        sel_idx = set()
        for part in filter_str.replace('，', ',').split(','):
            part = part.strip()
            if '-' in part:
                try:
                    s, e = map(int, part.split('-'))
                    sel_idx.update(range(s - 1, e))
                except (ValueError, TypeError):
                    pass
            elif part.isdigit():
                sel_idx.add(int(part) - 1)
        active_indices = [all_center_indices[i] for i in sorted(list(sel_idx))
                          if i < len(all_center_indices)]

    inv_cell = np.linalg.inv(cell)
    cn_counters = {}
    total_exported = 0
    log_lines = []

    for c_idx in active_indices:
        check_cancel(cancel_check)
        c_label = atom_labels[c_idx]
        c_pos = coords[c_idx]
        c_frac = c_pos @ inv_cell

        cluster_ligand_coords, cluster_ligand_elems = [], []
        for idx, el in enumerate(elements):
            if idx == c_idx:
                continue
            if l_elem_filter != "All Elements" and el != l_elem_filter:
                continue
            delta_f = minimum_image_fractional((coords[idx] @ inv_cell) - c_frac, cell)
            cart_vec = delta_f @ cell
            if np.linalg.norm(cart_vec) <= cutoff:
                cluster_ligand_coords.append(c_pos + cart_vec)
                cluster_ligand_elems.append(el)

        cn = len(cluster_ligand_elems)
        if cn == 0:
            continue
        cn_counters[cn] = cn_counters.get(cn, 0) + 1
        seq_id = cn_counters[cn]

        # 平移与晶胞处理
        shift = -c_pos if center_to_origin else np.zeros(3)

        c_pos_out = c_pos + shift
        ligands_out = [coord + shift for coord in cluster_ligand_coords]

        if vac > 0:
            all_pts = np.vstack([c_pos_out, ligands_out])
            span = np.max(all_pts, axis=0) - np.min(all_pts, axis=0)
            box_l = np.max(span) + vac * 2.0
            export_cell = np.eye(3) * box_l
            # 重新中心化在真空盒正中心
            re_center = np.array([box_l / 2.0, box_l / 2.0, box_l / 2.0]) - np.mean(all_pts, axis=0)
            c_pos_out += re_center
            ligands_out = [coord + re_center for coord in ligands_out]
        else:
            export_cell = cell

        ligand_blocks = defaultdict(list)
        for el, coord in zip(cluster_ligand_elems, ligands_out):
            ligand_blocks[el].append(coord)

        final_species = [c_elem] + list(ligand_blocks.keys())
        final_counts = [1] + [len(ligand_blocks[el]) for el in ligand_blocks.keys()]

        poscar_block = [f"Isolated Cluster | Center: {c_label} | CN: {cn}", "1.0"]
        for row in export_cell:
            poscar_block.append(f"  {row[0]:16.10f} {row[1]:16.10f} {row[2]:16.10f}")
        poscar_block.append("  " + "  ".join(final_species))
        poscar_block.append("  " + "  ".join(map(str, final_counts)))
        poscar_block.append("Cartesian")
        poscar_block.append(f"  {c_pos_out[0]:16.8f}  {c_pos_out[1]:16.8f}  {c_pos_out[2]:16.8f}")
        for el in final_species[1:]:
            for coord in ligand_blocks[el]:
                poscar_block.append(f"  {coord[0]:16.8f}  {coord[1]:16.8f}  {coord[2]:16.8f}")

        filename = f"CN{cn}_{seq_id:02d}_{c_label}.vasp"
        with open(os.path.join(out_dir, filename), 'w', encoding='utf-8') as f_out:
            f_out.write("\n".join(poscar_block))
        log_lines.append(f"[+] Sliced: {filename} -> Center: {c_label} (CN={cn})")
        total_exported += 1

    return {"log_lines": log_lines, "total_exported": total_exported}


# ---------------------------------------------------------------------------
# 逐帧演化
# ---------------------------------------------------------------------------
RDF_METRIC = "RDF: Mean Coordination N(r_cut)"
VOR_VOL_METRIC = "Voronoi: Mean Cell Volume (Å³)"
VOR_FRAC_METRIC = "Voronoi: Dominant-Index Fraction"
BOND_LENGTH_METRIC = "Coordination: Mean Bond Length (Å)"
EXCHANGE_METRIC = "Bond Dynamics: Ligand Exchange per Site"
NETWORK_CLUSTER_METRIC = "Network: Largest Shared-Ligand Cluster Fraction"
VORONOI_METRICS = (VOR_VOL_METRIC, VOR_FRAC_METRIC)
METRICS = [RDF_METRIC, BOND_LENGTH_METRIC, EXCHANGE_METRIC,
           NETWORK_CLUSTER_METRIC, VOR_VOL_METRIC, VOR_FRAC_METRIC]


def compute_order_evolution(trajectory, center_elem, ligand_filter, r_max, cancel_check=None):
    """逐帧计算 q4/q6（对中心原子取平均与标准差）。"""
    elements, _labels = trajectory.symbols_and_labels()
    center_indices = list(np.where(elements == center_elem)[0])
    if not center_indices:
        raise ValueError(f"轨迹中没有 {center_elem!r} 原子")

    q4_frames, q6_frames, cn_frames = [], [], []
    for _i, cell, _els, coords in trajectory.iter_frames():
        check_cancel(cancel_check)
        q, cn_arr = compute_local_steinhardt(
            coords, elements, cell, center_indices,
            ligand_filter=ligand_filter, r_max=r_max, l_list=(4, 6))
        q4_frames.append(np.asarray(q[4], dtype=float))
        q6_frames.append(np.asarray(q[6], dtype=float))
        cn_frames.append(float(np.mean(cn_arr)))

    q4_all = np.vstack(q4_frames)          # (n_frames, n_sites)
    q6_all = np.vstack(q6_frames)

    return {
        "q4_mean": q4_all.mean(axis=1),
        "q4_std": q4_all.std(axis=1),
        "q6_mean": q6_all.mean(axis=1),
        "q6_std": q6_all.std(axis=1),
        "cn_mean": np.asarray(cn_frames),
        "steps": list(trajectory.steps),
        "center": center_elem,
        "ligand": ligand_filter,
        "n_sites": len(center_indices),
    }


def _coordination_shells(coords, cell, center_indices, ligand_indices,
                         r_cut, cancel_check=None):
    """返回每帧各中心原子的配体壳层与平均键长统计。"""
    coords = np.asarray(coords, dtype=float)
    cell = np.asarray(cell, dtype=float)
    inv_cell = np.linalg.inv(cell)
    center_fracs = coords[center_indices] @ inv_cell
    shells = []
    bond_sum, bond_count = 0.0, 0
    for local_i, c_idx in enumerate(center_indices):
        check_cancel(cancel_check)
        others = ligand_indices[ligand_indices != c_idx]
        if len(others) == 0:
            shells.append(frozenset())
            continue
        delta_f = minimum_image_fractional(
            coords[others] @ inv_cell - center_fracs[local_i], cell)
        dists = np.linalg.norm(delta_f @ cell, axis=1)
        mask = (dists >= 0.1) & (dists <= r_cut)
        shells.append(frozenset(int(x) for x in others[mask]))
        bond_sum += float(np.sum(dists[mask]))
        bond_count += int(np.count_nonzero(mask))
    return shells, bond_sum, bond_count


def _largest_shared_ligand_cluster_fraction(shells):
    """中心多面体共享配体图的连通团簇：最大团簇节点数 / 中心节点数。"""
    n_centers = len(shells)
    if n_centers == 0:
        return np.nan
    if n_centers == 1:
        return 1.0

    ligand_to_centers = defaultdict(list)
    for c_idx, shell in enumerate(shells):
        for ligand_idx in shell:
            ligand_to_centers[ligand_idx].append(c_idx)

    parent = list(range(n_centers))
    sizes = [1] * n_centers

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for centers in ligand_to_centers.values():
        if len(centers) < 2:
            continue
        root = find(centers[0])
        for other in centers[1:]:
            other_root = find(other)
            if other_root == root:
                continue
            parent[other_root] = root
            sizes[root] += sizes[other_root]
    return max(sizes) / float(n_centers)


def compute_frame_series(trajectory, metric, center_elem, ligand, r_cut,
                         cancel_check=None, frame_stride=1):
    """逐帧计算所选 RDF / Voronoi / 键长 / 配体交换指标。"""
    elements, labels = trajectory.symbols_and_labels()
    center_indices = list(np.where(elements == center_elem)[0])
    if not center_indices:
        raise ValueError(f"轨迹中没有 {center_elem!r} 原子")

    target_mask = (np.ones(len(elements), dtype=bool) if ligand == "All"
                   else (elements == ligand))
    ligand_indices = np.where(target_mask)[0]

    values = []
    prev_shells = None
    try:
        frame_stride = int(frame_stride)
    except (TypeError, ValueError) as exc:
        raise ValueError("frame_stride 必须为正整数") from exc
    if frame_stride < 1:
        raise ValueError("frame_stride 必须为正整数")

    steps = trajectory.steps
    frame_indices = np.arange(0, len(steps), frame_stride, dtype=int)
    sampled_index_set = set(int(i) for i in frame_indices)
    if hasattr(trajectory, "cell_of") and hasattr(trajectory, "coords_of"):
        # 只解析被采样的帧，跳过的帧连坐标行都不读取。
        frame_iter = (
            (int(i), trajectory.cell_of(int(i)), trajectory.coords_of(int(i)))
            for i in frame_indices
        )
    else:
        # 兼容测试或其他轻量轨迹适配器：它们只实现了 iter_frames。
        frame_iter = (
            (i, cell, coords)
            for i, cell, _els, coords in trajectory.iter_frames()
            if i in sampled_index_set
        )
    sampled_steps = []
    for i, cell, coords in frame_iter:
        check_cancel(cancel_check)
        sampled_steps.append(steps[i])
        cell = np.asarray(cell, dtype=float)
        coords = np.asarray(coords, dtype=float)
        if metric == RDF_METRIC:
            values.append(mean_coordination_number(
                coords, cell, center_indices, ligand_indices,
                r_min=0.1, r_max=r_cut, cancel_check=cancel_check))
        elif metric in VORONOI_METRICS:
            payload = compute_voronoi(
                coords, elements, cell, labels, center_indices, "All Elements", 0.01,
                cancel_check=cancel_check,
                compute_volume=(metric == VOR_VOL_METRIC),
                compute_topology=(metric == VOR_FRAC_METRIC),
                collect_connectivity=False)
            results = payload["voronoi_results"] if payload else []
            if not results:
                values.append(np.nan)
            elif metric == VOR_VOL_METRIC:
                values.append(float(np.mean([r[2] for r in results])))
            else:
                idx_strings = [r[1] for r in results]
                counts = Counter(idx_strings)
                values.append(max(counts.values()) / len(idx_strings))
        elif metric in (BOND_LENGTH_METRIC, EXCHANGE_METRIC, NETWORK_CLUSTER_METRIC):
            frame_shells, bond_sum, bond_count = _coordination_shells(
                coords, cell, center_indices, ligand_indices, r_cut,
                cancel_check=cancel_check)
            if metric == BOND_LENGTH_METRIC:
                values.append(bond_sum / bond_count if bond_count else np.nan)
            elif metric == EXCHANGE_METRIC:
                if prev_shells is None:
                    values.append(0.0)
                else:
                    changes = sum(
                        len(curr ^ prev)
                        for curr, prev in zip(frame_shells, prev_shells))
                    # 采样步长为 N 时，变化是两个采样帧之间的累计值；
                    # 除以 N 使其仍表示“每个原始存储帧间隔”的平均交换数。
                    values.append(changes / max(1, len(center_indices) * frame_stride))
                prev_shells = frame_shells
            else:
                values.append(
                    _largest_shared_ligand_cluster_fraction(frame_shells))
        else:
            raise ValueError(f"未知指标 {metric!r}")

    return {
        "y": np.asarray(values, dtype=float),
        "metric": metric,
        "center": center_elem,
        "ligand": "All" if metric in VORONOI_METRICS else ligand,
        "n_sites": len(center_indices),
        "frame_indices": frame_indices,
        "steps": sampled_steps,
        "frame_stride": frame_stride,
        "n_frames_total": len(steps),
    }
