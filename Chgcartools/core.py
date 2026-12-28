import os
import numpy as np
from scipy.interpolate import RegularGridInterpolator

class ChgcarParser:
    """VASP CHGCAR / LOCPOT 格式核心计算引擎与界面物理分析器"""

    @staticmethod
    def detect_locpot(filepath):
        """Detect LOCPOT from filename or a VASP title-line marker.

        CHGCAR and LOCPOT share the same file layout, so this is a deliberately
        conservative heuristic: filename containing ``LOCPOT``, or a title line
        containing ``LOCPOT`` / ``ELECTROSTATIC POTENTIAL``.
        """
        filename = os.path.basename(filepath).upper()
        if "LOCPOT" in filename:
            return True
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as fh:
                title = fh.readline().strip().upper()
        except OSError:
            return False
        return ("LOCPOT" in title
                or "ELECTROSTATIC POTENTIAL" in title
                or "ELECTROSTATIC_POTENTIAL" in title)

    @staticmethod
    def parse_chgcar_file(filepath):
        from pymatgen.io.vasp import Chgcar
        chg = Chgcar.from_file(filepath)
        struct = chg.structure
        total_data = chg.data.get("total", None)
        diff_data = chg.data.get("diff", None)

        is_locpot = ChgcarParser.detect_locpot(filepath)
        return struct, total_data, diff_data, is_locpot

    @staticmethod
    def parse_bader_acf(acf_path):
        """
        解析包含 ELEMENT, X, Y, Z, CHARGE, ZVAL, ZVAL-CHARGE 列的 Bader 输出文件 (.out / .dat / .txt)
        返回: (elements, coords_cart, net_charges)
        """
        if not os.path.exists(acf_path):
            return None
        elements = []
        coords = []
        net_charges = []
        
        with open(acf_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = [l.strip() for l in f if l.strip()]

        target_col_idx = 6  # 默认第 7 列 (ZVAL-CHARGE)

        for line in lines:
            parts = line.split()
            if not parts:
                continue

            # 检测表头确定 ZVAL-CHARGE 列索引
            if "ELEMENT" in parts and "ZVAL-CHARGE" in parts:
                try:
                    target_col_idx = parts.index("ZVAL-CHARGE")
                except ValueError:
                    target_col_idx = 6
                continue

            # 跨过虚线分割线
            if line.startswith('---') or line.startswith('___'):
                continue

            # 解析数据行
            if len(parts) >= max(5, target_col_idx + 1):
                try:
                    elem = parts[0]
                    # 判断第一列是否为元素符号
                    if elem[0].isalpha():
                        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                        val_charge = float(parts[target_col_idx])
                        elements.append(elem)
                        coords.append([x, y, z])
                        net_charges.append(val_charge)
                except (ValueError, IndexError):
                    continue

        if not net_charges:
            return None

        return elements, np.array(coords), np.array(net_charges)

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
            # 沿晶轴法向的一维线电荷密度: λ(z) = ρ̄_xy(z) · A，其中 A = |a1 × a2| 为横截面积。
            # 注意必须乘以横截面积 cross_area（单位 e/Å），而不能除以 h_proj：
            # 否则累积积分 ∫λ dz 会等于平均体电荷密度(ρ̄)而非总电子数，量纲错误。
            profile = raw_planar_avg * cross_area
            dz = h_proj / ngrid
            cumulative = np.cumsum(profile) * dz

        return dist_axis, profile, cumulative, h_proj, cross_area

    @staticmethod
    def macroscopic_average(profile, dist_axis, window_width):
        """双重滑动宏观平均卷积滤波"""
        if len(dist_axis) < 2 or window_width <= 0:
            return profile
        dz = dist_axis[1] - dist_axis[0]
        n_points = int(np.round(window_width / dz))
        if n_points < 2:
            return profile
        
        kernel = np.ones(n_points) / n_points
        pad_left = n_points // 2
        pad_right = n_points - 1 - pad_left
        padded = np.pad(profile, (pad_left, pad_right), mode='wrap')
        macro = np.convolve(padded, kernel, mode='valid')
        return macro

    @staticmethod
    def calculate_interface_dipole(macro_profile, dist_axis, cross_area):
        """根据滑动宏观平均静电势估计界面电势阶跃 ΔV 与面偶极矩 μ"""
        n_pts = len(macro_profile)
        if n_pts < 20:
            return 0.0, 0.0, 0.0, 0.0
        
        q1 = int(n_pts * 0.15); q2 = int(n_pts * 0.35)
        q3 = int(n_pts * 0.65); q4 = int(n_pts * 0.85)
        
        v_left = np.mean(macro_profile[q1:q2])
        v_right = np.mean(macro_profile[q3:q4])
        delta_v = v_right - v_left
        dipole_density_debye = 0.02654 * delta_v
        
        return delta_v, v_left, v_right, dipole_density_debye

    @staticmethod
    def compute_charge_difference(grid_ab, grid_a, grid_b):
        """计算三端差分电荷: delta_rho = rho_AB - rho_A - rho_B"""
        if grid_ab.shape != grid_a.shape or grid_ab.shape != grid_b.shape:
            raise ValueError(f"Grid dimensions mismatch: AB{grid_ab.shape}, A{grid_a.shape}, B{grid_b.shape}")
        return grid_ab - grid_a - grid_b

    @staticmethod
    def validate_difference_structures(struct_ab, struct_a, struct_b,
                                      atol=1e-4, rtol=1e-5):
        """Validate that AB, A and B share lattice and atom ordering.

        Grid subtraction is only meaningful when the three calculations use
        identical cells and identical atom ordering.  Three CHGCARs can have
        the same grid shape yet different lattices (or different atom orders);
        subtracting them would then produce a meaningless density difference.
        """
        names = ("AB", "A", "B")
        structs = (struct_ab, struct_a, struct_b)
        lattice_matrices = []
        symbol_lists = []
        for name, struct in zip(names, structs):
            lattice = getattr(struct, "lattice", None)
            matrix = getattr(lattice, "matrix", None)
            if matrix is None:
                raise ValueError(f"{name} structure has no lattice matrix; cannot validate difference grid.")
            matrix = np.asarray(matrix, dtype=float)
            if matrix.shape != (3, 3):
                raise ValueError(f"{name} lattice matrix has invalid shape {matrix.shape}.")
            lattice_matrices.append(matrix)

            symbols = []
            for site in struct:
                specie = getattr(site, "specie", None)
                if specie is None:
                    specie = getattr(site, "species", None)
                if isinstance(specie, (list, tuple)):
                    symbols.append(str(specie[0]))
                else:
                    symbols.append(getattr(specie, "symbol", str(specie)))
            symbol_lists.append(symbols)

        for idx in (1, 2):
            if not np.allclose(lattice_matrices[0], lattice_matrices[idx],
                               rtol=rtol, atol=atol):
                raise ValueError(
                    f"{names[0]} and {names[idx]} structures have different lattice matrices. "
                    "Charge-density subtraction requires the same cell for AB, A and B.")
        if len(symbol_lists[0]) != len(symbol_lists[1]) or len(symbol_lists[0]) != len(symbol_lists[2]):
            raise ValueError(
                "AB, A and B structures have different atom counts; "
                "their grids cannot be subtracted element-wise.")
        for idx in (1, 2):
            if symbol_lists[0] != symbol_lists[idx]:
                raise ValueError(
                    f"{names[0]} and {names[idx]} structures have different atom ordering. "
                    "Use identical atom order for the three structures before subtracting grids.")
        return True

    @staticmethod
    def charge_difference_diagnostics(grid_ab, grid_a, grid_b, diff_grid=None):
        """Return integral diagnostics for a charge-density difference."""
        grid_ab = np.asarray(grid_ab, dtype=float)
        grid_a = np.asarray(grid_a, dtype=float)
        grid_b = np.asarray(grid_b, dtype=float)
        if diff_grid is None:
            diff_grid = grid_ab - grid_a - grid_b
        diff_grid = np.asarray(diff_grid, dtype=float)
        sum_ab = float(np.sum(grid_ab))
        sum_a = float(np.sum(grid_a))
        sum_b = float(np.sum(grid_b))
        sum_diff = float(np.sum(diff_grid))
        denom = abs(sum_ab) if abs(sum_ab) > 1e-15 else 1.0
        rel = sum_diff / denom
        return {
            'sum_ab': sum_ab,
            'sum_a': sum_a,
            'sum_b': sum_b,
            'sum_diff': sum_diff,
            'diff_over_ab': rel,
            'is_neutral': bool(abs(rel) < 1e-3),
        }

    @staticmethod
    def slice_arbitrary_plane(density_3d, lattice_matrix, hkl=(1, 1, 1), frac_pos=0.5, n_pts=250):
        """严谨计算切平面与单胞 12 条棱的物理截交多边形，并在单胞内进行三维三线性插值"""
        from matplotlib.path import Path
        
        h, k, l = hkl
        if h == 0 and k == 0 and l == 0:
            hkl = (0, 0, 1); h, k, l = 0, 0, 1

        recip_lattice = 2 * np.pi * np.linalg.inv(lattice_matrix).T
        normal_vec = h * recip_lattice[0] + k * recip_lattice[1] + l * recip_lattice[2]
        n_unit = normal_vec / np.linalg.norm(normal_vec)

        corners_frac = np.array([
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
            [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]
        ], dtype=float)
        corners_cart = corners_frac @ lattice_matrix

        edges = [
            (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
            (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)
        ]

        proj_vals = corners_cart @ n_unit
        d_min, d_max = np.min(proj_vals), np.max(proj_vals)
        d_plane = d_min + frac_pos * (d_max - d_min)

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

        unique_pts = []
        for pt in intersect_pts:
            if not any(np.linalg.norm(pt - u) < 1e-4 for u in unique_pts):
                unique_pts.append(pt)

        # 保证无论如何都返回长度恒为 8 的元组，防止解包崩溃
        if len(unique_pts) < 3:
            return None, None, None, None, None, (None, None), d_plane, n_unit

        unique_pts = np.array(unique_pts)
        center_cart = np.mean(unique_pts, axis=0)

        ref = np.array([1.0, 0.0, 0.0]) if abs(n_unit[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_vec = np.cross(n_unit, ref)
        u_vec /= np.linalg.norm(u_vec)
        v_vec = np.cross(n_unit, u_vec)

        pts_rel = unique_pts - center_cart
        u_coords = pts_rel @ u_vec
        v_coords = pts_rel @ v_vec

        angles = np.arctan2(v_coords, u_coords)
        order = np.argsort(angles)
        u_sorted = u_coords[order]
        v_sorted = v_coords[order]
        poly_2d = np.column_stack([u_sorted, v_sorted])

        u_min, u_max = np.min(u_sorted), np.max(u_sorted)
        v_min, v_max = np.min(v_sorted), np.max(v_sorted)
        margin_u = (u_max - u_min) * 0.08
        margin_v = (v_max - v_min) * 0.08

        u_lin = np.linspace(u_min - margin_u, u_max + margin_u, n_pts)
        v_lin = np.linspace(v_min - margin_v, v_max + margin_v, n_pts)
        U, V = np.meshgrid(u_lin, v_lin, indexing='ij')

        sample_cart = (
            center_cart[None, None, :] + 
            U[:, :, None] * u_vec[None, None, :] + 
            V[:, :, None] * v_vec[None, None, :]
        )

        inv_cell = np.linalg.inv(lattice_matrix)
        sample_frac = (sample_cart @ inv_cell) % 1.0

        nx, ny, nz = density_3d.shape
        grid_ext = np.pad(density_3d, ((0, 1), (0, 1), (0, 1)), mode='wrap')
        xs = np.linspace(0, 1, nx + 1)
        ys = np.linspace(0, 1, ny + 1)
        zs = np.linspace(0, 1, nz + 1)

        interp = RegularGridInterpolator((xs, ys, zs), grid_ext, bounds_error=False, fill_value=0.0)
        slice_vals = interp(sample_frac)

        path = Path(poly_2d)
        flat_pts = np.column_stack([U.ravel(), V.ravel()])
        mask = path.contains_points(flat_pts).reshape(U.shape)
        masked_slice = np.where(mask, slice_vals, np.nan)

        return U, V, masked_slice, poly_2d, center_cart, (u_vec, v_vec), d_plane, n_unit
