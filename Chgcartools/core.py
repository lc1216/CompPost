import os
import numpy as np
from scipy.interpolate import RegularGridInterpolator

class ChgcarParser:
    """VASP CHGCAR / LOCPOT 格式核心计算引擎"""

    @staticmethod
    def parse_chgcar_file(filepath):
        from pymatgen.io.vasp import Chgcar
        chg = Chgcar.from_file(filepath)
        struct = chg.structure
        total_data = chg.data.get("total", None)
        diff_data = chg.data.get("diff", None)
        
        filename = os.path.basename(filepath).upper()
        is_locpot = "LOCPOT" in filename
        return struct, total_data, diff_data, is_locpot

    @staticmethod
    def calculate_planar_average(density_3d, lattice_matrix, axis=2, is_locpot=False):
        """沿晶轴法向计算严谨的一维平面平均与累积积分"""
        vol = np.abs(np.linalg.det(lattice_matrix))
        other_axes = [i for i in range(3) if i != axis]
        v1, v2 = lattice_matrix[other_axes[0]], lattice_matrix[other_axes[1]]
        
        cross_area = np.linalg.norm(np.cross(v1, v2))
        h_proj = vol / cross_area
        
        ngrid = density_3d.shape[axis]
        dist_axis = np.linspace(0, h_proj, ngrid, endpoint=False)
        sum_axes = tuple(other_axes)
        
        raw_planar_avg = np.mean(density_3d, axis=sum_axes)

        if is_locpot:
            profile = raw_planar_avg
            cumulative = np.zeros_like(profile)
        else:
            profile = raw_planar_avg / h_proj
            dz = h_proj / ngrid
            cumulative = np.cumsum(profile) * dz

        return dist_axis, profile, cumulative, h_proj, cross_area

    @staticmethod
    def macroscopic_average(profile, dist_axis, window_width):
        """双重滑动宏观平均卷积滤波 (严谨保证输出维度恒等于输入长度)"""
        if len(dist_axis) < 2 or window_width <= 0:
            return profile
        dz = dist_axis[1] - dist_axis[0]
        n_points = int(np.round(window_width / dz))
        if n_points < 2:
            return profile
        
        # 归一化矩形卷积核
        kernel = np.ones(n_points) / n_points
        
        # 计算左右填充量
        pad_left = n_points // 2
        pad_right = n_points - 1 - pad_left
        
        # 严格进行周期性边界填充
        padded = np.pad(profile, (pad_left, pad_right), mode='wrap')
        
        # 采用 'valid' 模式卷积，卷积结果长度恒等于 len(profile)
        macro = np.convolve(padded, kernel, mode='valid')
        
        return macro

    @staticmethod
    def compute_charge_difference(grid_ab, grid_a, grid_b):
        """计算三端差分电荷: delta_rho = rho_AB - rho_A - rho_B"""
        if grid_ab.shape != grid_a.shape or grid_ab.shape != grid_b.shape:
            raise ValueError(f"Grid dimensions mismatch: AB{grid_ab.shape}, A{grid_a.shape}, B{grid_b.shape}")
        return grid_ab - grid_a - grid_b

    @staticmethod
    def slice_arbitrary_plane(density_3d, lattice_matrix, hkl=(1, 1, 1), frac_pos=0.5, n_pts=250):
        """
        严谨计算切平面与单胞 12 条棱的物理截交多边形，并在单胞内进行三维三线性插值
        返回: (X_cart, Y_cart, masked_slice, poly_2d, u_name, v_name)
        """
        from matplotlib.path import Path
        
        h, k, l = hkl
        if h == 0 and k == 0 and l == 0:
            hkl = (0, 0, 1); h, k, l = 0, 0, 1

        # 倒格子法向量 n
        recip_lattice = 2 * np.pi * np.linalg.inv(lattice_matrix).T
        normal_vec = h * recip_lattice[0] + k * recip_lattice[1] + l * recip_lattice[2]
        n_unit = normal_vec / np.linalg.norm(normal_vec)

        # 8 个单胞顶点的笛卡尔绝对坐标
        corners_frac = np.array([
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
            [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]
        ], dtype=float)
        corners_cart = corners_frac @ lattice_matrix

        # 12 条棱的线段定义 (起止点索引)
        edges = [
            (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
            (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)
        ]

        proj_vals = corners_cart @ n_unit
        d_min, d_max = np.min(proj_vals), np.max(proj_vals)
        d_plane = d_min + frac_pos * (d_max - d_min)

        # 求切面与 12 条棱的交点
        intersect_pts = []
        for i1, i2 in edges:
            p1, p2 = corners_cart[i1], corners_cart[i2]
            val1 = np.dot(p1, n_unit) - d_plane
            val2 = np.dot(p2, n_unit) - d_plane
            if abs(val1) < 1e-6:
                intersect_pts.append(p1)
            elif abs(val2) < 1e-6:
                intersect_pts.append(p2)
            elif val1 * val2 < 0:
                t = val1 / (val1 - val2)
                pt = p1 + t * (p2 - p1)
                intersect_pts.append(pt)

        # 去重
        unique_pts = []
        for pt in intersect_pts:
            if not any(np.linalg.norm(pt - u) < 1e-4 for u in unique_pts):
                unique_pts.append(pt)

        # 若交点不足以构成多边形（如切在最外侧顶点或外部）
        if len(unique_pts) < 3:
            return None, None, None, None, "", ""

        unique_pts = np.array(unique_pts)
        center_cart = np.mean(unique_pts, axis=0)

        # 构建切平面内的正交局部基底 (u_vec, v_vec)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n_unit[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_vec = np.cross(n_unit, ref)
        u_vec /= np.linalg.norm(u_vec)
        v_vec = np.cross(n_unit, u_vec)

        # 将三维交点投影至 (u, v) 局部坐标系
        pts_rel = unique_pts - center_cart
        u_coords = pts_rel @ u_vec
        v_coords = pts_rel @ v_vec

        # 按极角排序以构建闭合截面多边形
        angles = np.arctan2(v_coords, u_coords)
        order = np.argsort(angles)
        u_sorted = u_coords[order]
        v_sorted = v_coords[order]
        poly_2d = np.column_stack([u_sorted, v_sorted])

        # 获取切面多边形的紧致外接边界框
        u_min, u_max = np.min(u_sorted), np.max(u_sorted)
        v_min, v_max = np.min(v_sorted), np.max(v_sorted)
        margin_u = (u_max - u_min) * 0.08
        margin_v = (v_max - v_min) * 0.08

        u_lin = np.linspace(u_min - margin_u, u_max + margin_u, n_pts)
        v_lin = np.linspace(v_min - margin_v, v_max + margin_v, n_pts)
        U, V = np.meshgrid(u_lin, v_lin, indexing='ij')

        # 笛卡尔采样网格
        sample_cart = (
            center_cart[None, None, :] + 
            U[:, :, None] * u_vec[None, None, :] + 
            V[:, :, None] * v_vec[None, None, :]
        )

        inv_cell = np.linalg.inv(lattice_matrix)
        sample_frac = (sample_cart @ inv_cell) % 1.0

        # 三线性插值
        nx, ny, nz = density_3d.shape
        grid_ext = np.pad(density_3d, ((0, 1), (0, 1), (0, 1)), mode='wrap')
        xs = np.linspace(0, 1, nx + 1)
        ys = np.linspace(0, 1, ny + 1)
        zs = np.linspace(0, 1, nz + 1)

        interp = RegularGridInterpolator((xs, ys, zs), grid_ext, bounds_error=False, fill_value=0.0)
        slice_vals = interp(sample_frac)

        # 利用多边形路径遮罩，单胞截面外部设为 NaN（空白透明）
        path = Path(poly_2d)
        flat_pts = np.column_stack([U.ravel(), V.ravel()])
        mask = path.contains_points(flat_pts).reshape(U.shape)
        
        masked_slice = np.where(mask, slice_vals, np.nan)

        return U, V, masked_slice, poly_2d, "u (In-plane Å)", "v (In-plane Å)"