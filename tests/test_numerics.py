"""数值内核回归测试。

oracle 均独立于实现（解析解 / 守恒律 / 解析 Steinhardt 值），因此能抓住
"结果照常输出、但物理量是错的" 这类最危险的缺陷。
"""
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# 缺陷 1：PBC 展开丢失（PolyStraintools/worker.py）
#   旧实现用 prev_raw_frac 作累加基准，粒子跨边界后展开历史被丢弃。
# ---------------------------------------------------------------------------
def test_unwrap_preserves_continuity_across_periodic_boundary():
    from PolyStraintools.worker import unwrap_trajectory_cartesian

    cell = np.eye(3) * 10.0
    # 原子沿 +x 每帧前进 4 A；第 4 帧越过 10 A 边界后回卷为 3 A
    raw_x = [1.0, 5.0, 9.0, 3.0, 7.0]
    raw = np.array([[[x, 0.0, 0.0]] for x in raw_x], dtype=float)

    unwrapped = unwrap_trajectory_cartesian(raw, [cell], [0] * len(raw_x))
    xs = unwrapped[:, 0, 0]

    assert np.allclose(xs, [1.0, 5.0, 9.0, 13.0, 17.0]), f"unwrap 丢失连续性: {xs}"
    assert np.isclose(xs[-1] - xs[0], 16.0)


def test_unwrap_handles_per_frame_cell_changes():
    from PolyStraintools.worker import unwrap_trajectory_cartesian

    l1 = np.eye(3) * 10.0
    l2 = np.eye(3) * 12.0
    raw = np.array([[[1.0, 0.0, 0.0]], [[5.0, 0.0, 0.0]], [[9.0, 0.0, 0.0]]])

    out = unwrap_trajectory_cartesian(raw, [l1, l2], [0, 0, 1])
    xs = out[:, 0, 0]

    assert np.isclose(xs[1] - xs[0], 4.0), xs
    assert np.isclose(xs[2] - xs[1], 4.0), xs


# ---------------------------------------------------------------------------
# 缺陷 2：sph_harm 极角/方位角写反（Trajtools/tab_steinhardt.py）
#   完美八面体的 q4、q6 有解析值；参数写反时结果会显著偏离。
# ---------------------------------------------------------------------------
def test_steinhardt_q4_q6_for_perfect_octahedron():
    from Trajtools.tab_steinhardt import compute_local_steinhardt

    d = 1.0
    neighbors = np.array(
        [[d, 0, 0], [-d, 0, 0], [0, d, 0], [0, -d, 0], [0, 0, d], [0, 0, -d]],
        dtype=float,
    )
    coords = np.vstack([[0.0, 0.0, 0.0], neighbors])
    elements = np.array(["Ti"] + ["O"] * 6)
    cell = np.eye(3) * 50.0

    q, cn = compute_local_steinhardt(
        coords, elements, cell, [0], ligand_filter="O", r_max=2.0, l_list=(4, 6)
    )

    q4, q6 = q[4][0], q[6][0]
    assert cn[0] == 6
    # 完美八面体解析值：q4 = sqrt(7/12), q6 = sqrt(1/8)
    assert np.isclose(q4, np.sqrt(7.0 / 12.0), atol=1e-6), f"q4={q4}"
    assert np.isclose(q6, np.sqrt(1.0 / 8.0), atol=1e-6), f"q6={q6}"


def test_steinhardt_is_orientation_invariant():
    """整体刚性旋转不应改变 q_l（球谐旋转不变性）。"""
    from Trajtools.tab_steinhardt import compute_local_steinhardt

    d = 1.0
    neighbors = np.array(
        [[d, 0, 0], [-d, 0, 0], [0, d, 0], [0, -d, 0], [0, 0, d], [0, 0, -d]],
        dtype=float,
    )
    coords = np.vstack([[0.0, 0.0, 0.0], neighbors])
    elements = np.array(["Ti"] + ["O"] * 6)
    cell = np.eye(3) * 50.0

    def q_of(rot):
        c = coords @ rot.T
        q, _ = compute_local_steinhardt(
            c, elements, cell, [0], ligand_filter="O", r_max=2.0, l_list=(4, 6)
        )
        return q[4][0], q[6][0]

    theta = np.deg2rad(37.0)
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    q4a, q6a = q_of(np.eye(3))
    q4b, q6b = q_of(rot)

    assert np.isclose(q4a, q4b, atol=1e-6), (q4a, q4b)
    assert np.isclose(q6a, q6b, atol=1e-6), (q6a, q6b)


# ---------------------------------------------------------------------------
# 缺陷 3：线电荷密度量纲错误（Chgcartools/core.py）
#   旧实现 profile = rho/h_proj，导致累积积分等于平均体密度而非总电子数。
# ---------------------------------------------------------------------------
def test_planar_average_total_electrons_is_conserved():
    from Chgcartools.core import ChgcarParser

    lattice = np.diag([2.0, 3.0, 4.0])   # V = 24 A^3
    rho0 = 0.5                            # 均匀体电荷密度 e/A^3
    density = np.full((10, 12, 14), rho0)

    dist, profile, cumulative, h_proj, area = ChgcarParser.calculate_planar_average(
        density, lattice, axis=2
    )

    volume = abs(np.linalg.det(lattice))
    assert np.isclose(area, 6.0), f"cross_area={area}"          # |a1 x a2| = 2*3
    assert np.isclose(h_proj, volume / area), h_proj
    # 线密度 = rho0 * 横截面积 (e/A)
    assert np.allclose(profile, rho0 * area), profile[:3]
    # 累积积分终点 = 总电子数 = rho0 * V
    assert np.isclose(cumulative[-1], rho0 * volume, rtol=1e-12), cumulative[-1]


def test_planar_average_locpot_has_no_cumulative():
    from Chgcartools.core import ChgcarParser

    lattice = np.diag([2.0, 3.0, 4.0])
    potential = np.full((8, 8, 8), -5.0)

    dist, profile, cumulative, h_proj, area = ChgcarParser.calculate_planar_average(
        potential, lattice, axis=2, is_locpot=True
    )
    assert np.allclose(profile, -5.0)
    assert np.allclose(cumulative, 0.0)


# ---------------------------------------------------------------------------
# 缺陷 4 的数值侧面：能带矩（PDOStools/core.py）
# ---------------------------------------------------------------------------
def test_band_moments_recover_gaussian_center_and_width():
    from PDOStools.core import calc_band_moments

    e = np.linspace(-10.0, 10.0, 4001)
    mu, sigma = -1.5, 1.2
    dos = np.exp(-0.5 * ((e - mu) / sigma) ** 2)

    center, width = calc_band_moments(e, dos, -10.0, 10.0)
    assert np.isclose(center, mu, atol=5e-3), f"center={center}"
    assert np.isclose(width, sigma, atol=5e-3), f"width={width}"


def test_band_moments_degenerate_input_returns_nan():
    from PDOStools.core import calc_band_moments

    e = np.linspace(-1.0, 1.0, 3)
    dos = np.zeros(3)
    center, width = calc_band_moments(e, dos, -1.0, 1.0)
    assert np.isnan(center) and np.isnan(width)


def test_detect_band_gap_finds_vbm_and_cbm():
    from PDOStools.core import detect_band_gap

    e = np.linspace(-5.0, 5.0, 2001)
    dos = np.zeros_like(e)
    dos[(e >= -3.0) & (e <= -1.0)] = 1.0   # 价带
    dos[(e >= 1.0) & (e <= 3.0)] = 1.0     # 导带

    gap, vbm, cbm, state = detect_band_gap(e, dos)
    assert np.isclose(vbm, -1.0, atol=0.02), f"vbm={vbm}"
    assert np.isclose(cbm, 1.0, atol=0.02), f"cbm={cbm}"
    assert np.isclose(gap, 2.0, atol=0.04), f"gap={gap}"
    assert "Insulator" in state or "Semiconductor" in state, state


def test_detect_band_gap_metallic():
    from PDOStools.core import detect_band_gap

    e = np.linspace(-2.0, 2.0, 401)
    dos = np.ones_like(e)
    gap, vbm, cbm, state = detect_band_gap(e, dos)
    assert gap == 0.0
    assert "Metal" in state, state


# ---------------------------------------------------------------------------
# BVEL 网格自适应（BVELtools/core.py）
# ---------------------------------------------------------------------------
def test_adaptive_mesh_scales_with_cell_length():
    from BVELtools.core import BVELParser

    nx, ny, nz = BVELParser.calculate_adaptive_mesh([9.0, 12.0, 15.0], resolution=0.1)
    assert (nx, ny, nz) == (90, 120, 150)


def test_adaptive_mesh_has_floor_of_20():
    from BVELtools.core import BVELParser

    nx, ny, nz = BVELParser.calculate_adaptive_mesh([1.0, 1.0, 1.0], resolution=0.1)
    assert (nx, ny, nz) == (20, 20, 20)


# ---------------------------------------------------------------------------
# Phase 2：Trajtools tab 的纯计算内核（线程化后必须保持同样的数值行为）
# ---------------------------------------------------------------------------
def test_rdf_compute_integrates_to_neighbour_count():
    import itertools

    from Trajtools.tab_rdf import Tab1_RDF

    # 2x2x2 简单立方，间距 3 A，晶胞 6 A
    coords = np.array(
        [[i * 3.0, j * 3.0, k * 3.0] for i, j, k in itertools.product((0, 1), repeat=3)]
    )
    elements = np.array(["Li"] * len(coords))
    cell = np.eye(3) * 6.0
    target_mask = np.ones(len(elements), dtype=bool)

    payload = Tab1_RDF._compute_rdf(
        coords, elements, cell, [0], target_mask,
        r_min=0.1, r_max=5.9, dr=0.05, sigma=0.0,
    )

    assert payload is not None
    r, gr, nr = payload["r_grid"], payload["gr"], payload["nr"]
    assert len(r) == len(gr) == len(nr)
    # 累积配位数单调不减
    assert np.all(np.diff(nr) >= -1e-12)
    # 中心原子在 5.9 A 内看到 7 个近邻
    assert np.isclose(nr[-1], 7.0, atol=0.05), nr[-1]
    # g(r) 必须有限且非负
    assert np.all(np.isfinite(gr)) and np.all(gr >= 0)


def test_voronoi_compute_returns_wigner_seitz_volume():
    import itertools

    from Trajtools.tab_voronoi import Tab5_Voronoi

    # 3x3x3 简单立方，晶格常数 2.5 A
    coords = np.array(
        [[i * 2.5, j * 2.5, k * 2.5] for i, j, k in itertools.product((0, 1, 2), repeat=3)]
    )
    elements = np.array(["O"] * len(coords))
    cell = np.eye(3) * 7.5
    labels = [f"O{i+1}" for i in range(len(coords))]

    payload = Tab5_Voronoi._compute_voronoi(
        coords, elements, cell, labels, [0], "All Elements", 0.01
    )

    assert payload is not None
    assert len(payload["voronoi_results"]) == 1
    label, idx_str, vol, facets, area = payload["voronoi_results"][0]
    # 简单立方的 Wigner-Seitz 胞是边长 a 的立方体
    assert np.isclose(vol, 2.5 ** 3, rtol=0.05), vol
    assert facets > 0
    assert area > 0


def test_extract_polyhedra_builds_isolated_poscar(monkeypatch):
    """验证切片产物的文件名与 POSCAR 内容（拦截写文件，避免触碰沙箱受限的临时目录）。"""
    import builtins

    from Trajtools.tab_extract import Tab3_Extract

    written = {}

    class _FakeFile:
        def __init__(self, path):
            self.path = path
            self.buf = []

        def write(self, s):
            self.buf.append(s)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            written[self.path] = "".join(self.buf)
            return False

    real_open = builtins.open

    def fake_open(path, mode="r", *args, **kwargs):
        if "w" in mode and str(path).endswith(".vasp"):
            return _FakeFile(str(path))
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)

    coords = np.array([
        [0.0, 0.0, 0.0],   # Ti1
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 2.0],
        [1.0, 1.0, 1.0],
    ])
    elements = np.array(["Ti", "O", "O", "O", "O"])
    labels = ["Ti1", "O1", "O2", "O3", "O4"]
    cell = np.eye(3) * 20.0

    payload = Tab3_Extract._extract_polyhedra(
        coords, elements, cell, labels,
        "Ti", "O", 2.5, 5.0, True, "all", "OUT",
    )

    assert payload["total_exported"] == 1, payload
    assert len(written) == 1, written
    (path, text), = written.items()
    assert path.replace("\\", "/").endswith("CN4_01_Ti1.vasp"), path
    assert "CN: 4" in text
    assert "Cartesian" in text
    assert "Ti" in text and "O" in text


def test_coord_compute_octahedron_angles_and_econ():
    from Trajtools.tab_coord import Tab2_Coord

    d = 2.0
    coords = np.array([
        [0.0, 0.0, 0.0],
        [d, 0, 0], [-d, 0, 0], [0, d, 0], [0, -d, 0], [0, 0, d], [0, 0, -d],
    ], dtype=float)
    elements = np.array(["Ti"] + ["O"] * 6)
    labels = ["Ti1"] + [f"O{i+1}" for i in range(6)]
    cell = np.eye(3) * 30.0

    payload = Tab2_Coord._compute_coordination(
        coords, elements, cell, labels, [0], "O", 0.1, 3.0, 90.0
    )

    # 6 条等长键 -> 6 行键长记录；C(6,2) = 15 个键角
    assert len(payload["bond_lengths_data"]) == 6
    assert len(payload["bond_angles_data"]) == 15

    # 键角是以中心原子为顶点的配体夹角：
    # 八面体 3 对反位配体为 180°，其余 12 对为 90°。
    angles = np.sort(np.asarray(payload["last_bond_angles"]))
    assert np.allclose(angles[:12], 90.0, atol=1e-6), angles
    assert np.allclose(angles[12:], 180.0, atol=1e-6), angles
    # 等长键下 Hoppe ECoN 应恰好等于配位数
    assert np.isclose(payload["econ_total_list"][0], 6.0, atol=1e-6)


def test_strain_compute_octahedron_volume_and_area():
    from Trajtools.tab_strain import Tab4_Strain

    d = 2.0
    coords = np.array([
        [0.0, 0.0, 0.0],
        [d, 0, 0], [-d, 0, 0], [0, d, 0], [0, -d, 0], [0, 0, d], [0, 0, -d],
    ], dtype=float)
    elements = np.array(["Ti"] + ["O"] * 6)
    labels = ["Ti1"] + [f"O{i+1}" for i in range(6)]
    cell = np.eye(3) * 30.0

    payload = Tab4_Strain._compute_strain(coords, elements, cell, labels, [0], "O", 0.1, 3.0)

    assert len(payload["poly_data"]) == 1
    lbl, cn, vol, area, sph = payload["poly_data"][0]
    assert cn == 6
    # 正八面体：V = (4/3)d³，A = 4√3 d²
    assert np.isclose(vol, (4.0 / 3.0) * d ** 3, rtol=1e-6), vol
    assert np.isclose(area, 4.0 * np.sqrt(3.0) * d ** 2, rtol=1e-6), area
    assert 0.8 < sph < 0.9, sph


def test_connectivity_classifies_corner_sharing():
    from Trajtools.tab_connectivity import Tab_Connectivity

    coords = np.array([
        [0.0, 0.0, 0.0],   # Ti1
        [4.0, 0.0, 0.0],   # Ti2
        [2.0, 0.0, 0.0],   # 共享 O（到两个 Ti 均 2.0 A）
        [0.0, 0.0, 2.0],   # Ti1 独占
        [4.0, 0.0, 2.0],   # Ti2 独占
    ])
    elements = np.array(["Ti", "Ti", "O", "O", "O"])
    labels = ["Ti1", "Ti2", "O1", "O2", "O3"]
    cell = np.eye(3) * 20.0

    payload = Tab_Connectivity._compute_connectivity(
        coords, elements, cell, labels, "Ti", "Ti", "O", 2.5
    )

    recs = payload["connectivity_records"]
    assert len(recs) == 1, recs
    c1, c2, ctype, n_shared, astr, d = recs[0]
    assert ctype == "Corner-Sharing (CS)"
    assert n_shared == 1
    assert np.isclose(d, 4.0, atol=1e-9), d
    assert payload["counts_type"]["Corner-Sharing (CS)"] == 1


def test_connectivity_classifies_edge_sharing():
    from Trajtools.tab_connectivity import Tab_Connectivity

    coords = np.array([
        [0.0, 0.0, 0.0],   # Ti1
        [0.0, 0.0, 4.0],   # Ti2
        [1.0, 0.0, 2.0],   # 共享 O
        [-1.0, 0.0, 2.0],  # 共享 O
        [0.0, 2.0, 0.0],   # Ti1 独占
        [0.0, 2.0, 4.0],   # Ti2 独占
    ])
    elements = np.array(["Ti", "Ti", "O", "O", "O", "O"])
    labels = ["Ti1", "Ti2", "O1", "O2", "O3", "O4"]
    cell = np.eye(3) * 20.0

    payload = Tab_Connectivity._compute_connectivity(
        coords, elements, cell, labels, "Ti", "Ti", "O", 2.5
    )

    assert payload["counts_type"]["Edge-Sharing (ES)"] == 1, payload["counts_type"]
    assert payload["counts_type"]["Corner-Sharing (CS)"] == 0
    assert len(payload["connectivity_records"]) == 1


def test_rdf_compute_returns_none_when_no_pairs():
    from Trajtools.tab_rdf import Tab1_RDF

    coords = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    elements = np.array(["Li", "Li"])
    cell = np.eye(3) * 20.0
    target_mask = np.ones(2, dtype=bool)

    payload = Tab1_RDF._compute_rdf(
        coords, elements, cell, [0], target_mask,
        r_min=0.1, r_max=1.0, dr=0.05, sigma=0.0,
    )
    assert payload is None
