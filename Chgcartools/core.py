import numpy as np

class ChgcarParser:
    """VASP CHGCAR / LOCPOT 格式解析与沿轴截面积分引擎"""

    @staticmethod
    def parse_chgcar(filepath):
        """
        流式/分块解析 CHGCAR 文件
        返回: structure, total_grid (3D), diff_grid (3D, 若包含自旋)
        """
        from pymatgen.io.vasp import Chgcar
        chg = Chgcar.from_file(filepath)
        struct = chg.structure
        total_data = chg.data.get("total", None)
        diff_data = chg.data.get("diff", None)
        return struct, total_data, diff_data

    @staticmethod
    def calculate_planar_average(density_3d, lattice_matrix, axis=2, mode="density"):
        """
        沿指定晶格轴计算一维平均电荷密度曲线
        :param density_3d: 三维数据矩阵 (Nx, Ny, Nz)
        :param lattice_matrix: 晶格矩阵 (3, 3)
        :param axis: 0 为 a 轴, 1 为 b 轴, 2 为 c 轴
        :param mode: "density" (e/Å) 或 "raw" (直接平均)
        :return: (dist_axis, profile, cumulative_electrons)
        """
        # 晶胞体积 (Å³)
        volume = np.abs(np.linalg.det(lattice_matrix))
        # 所选轴的实际物理长度 (Å)
        axis_length = np.linalg.norm(lattice_matrix[axis])
        
        ngrid = density_3d.shape[axis]
        dist_axis = np.linspace(0, axis_length, ngrid, endpoint=False)

        # 确定积分配平面的另外两个轴
        sum_axes = tuple([i for i in (0, 1, 2) if i != axis])
        
        # CHGCAR 中存储的数值为 rho * Volume
        # 截面平均: 对另外两个轴求均值
        raw_planar_avg = np.mean(density_3d, axis=sum_axes)

        if mode == "density":
            # 转换为单位线密度: rho_linear(z) (单位: e/Å)
            profile = raw_planar_avg / axis_length
        else:
            profile = raw_planar_avg

        # 沿轴累积积分电子数
        dz = axis_length / ngrid
        cumulative_electrons = np.cumsum(profile) * dz

        return dist_axis, profile, cumulative_electrons