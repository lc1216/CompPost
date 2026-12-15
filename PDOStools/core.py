import os
import re
import numpy as np

from comppost_core.cancellation import check_cancel
from scipy.integrate import trapezoid, cumulative_trapezoid

THEMES = {
    '1. Nature (NPG)': ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F', '#8491B4', '#91D1C2'],
    '2. Science (AAAS)': ['#3B4992', '#EE0000', '#008B45', '#631879', '#008280', '#000000', '#5F5556'],
    '3. MATLAB Default': ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F'],
    '4. Origin Classic': ['#000000', '#FF0000', '#0000FF', '#008000', '#FF00FF', '#00FFFF', '#000080', '#800080'],
    '5. ggplot2 Style': ['#F8766D', '#7CAE00', '#00BFC4', '#C77CFF'],
    '6. Viridis': ['#440154', '#31688E', '#35B779', '#FDE725'],
    '7. Okabe-Ito (Colorblind)': ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7'],
    '8. Morandi Style': ['#73858A', '#B5948F', '#82998D', '#D1BAA6', '#A8B5C4', '#996666']
}

ORBITAL_GROUPS = {
    'p': ['py', 'pz', 'px'],
    'd': ['dxy', 'dyz', 'dz2', 'dxz', 'dx2-y2'],
    'f': ['fy3x2', 'fxyz', 'fyz2', 'fz3', 'fxz2', 'fzx2', 'fx3']
}

def calc_band_moments(e, d, min_e, max_e):
    """计算指定能量窗口下的能带一阶矩（能带中心 Center）与二阶矩（能带宽度 Width）"""
    mask = (e >= min_e) & (e <= max_e)
    e_sub, d_sub = e[mask], d[mask]
    if len(e_sub) < 2:
        return np.nan, np.nan
    area = trapezoid(d_sub, e_sub)
    if abs(area) < 1e-8:
        return np.nan, np.nan
    center = trapezoid(e_sub * d_sub, e_sub) / area
    var = trapezoid(((e_sub - center) ** 2) * d_sub, e_sub) / area
    width = np.sqrt(max(0.0, var))
    return center, width

def detect_band_gap(e_axis, total_dos, threshold=1e-3):
    """
    自动识别费米能级附近的价带顶 (VBM)、导带底 (CBM) 并计算带隙 Eg
    """
    idx_fermi = np.argmin(np.abs(e_axis))
    
    # 费米能级处若总态密度大于阈值，说明是金属/导体
    if total_dos[idx_fermi] > threshold:
        return 0.0, 0.0, 0.0, "Metallic / Conductor"

    # 向下搜索 VBM (E <= 0)
    vbm = 0.0
    for i in range(idx_fermi, -1, -1):
        if total_dos[i] > threshold:
            vbm = e_axis[i]
            break

    # 向上搜索 CBM (E >= 0)
    cbm = 0.0
    for i in range(idx_fermi, len(e_axis)):
        if total_dos[i] > threshold:
            cbm = e_axis[i]
            break

    gap = max(0.0, cbm - vbm)
    state_str = "Insulator / Semiconductor" if gap > 0.05 else "Semi-metallic / Narrow Gap"
    return gap, vbm, cbm, state_str


def parse_cohpcar_lobster(file_path, cancel_check=None):
    """Parse LOBSTER COHPCAR/COOPCAR with structural validation.

    Returns a dict containing the energy axis, interaction labels and COHP /
    ICOHP curves.  Spin polarization is inferred from the numeric column
    count (falling back to the header only when the count is ambiguous).
    """
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    line_idx = 0
    marker_found = False
    while line_idx < len(lines):
        line = lines[line_idx].strip()
        if 'No. of interaction' in line or 'Number of interactions' in line:
            marker_found = True
            break
        line_idx += 1
    if not marker_found:
        raise ValueError("COHPCAR header not found ('No. of interactions' missing).")

    match = re.search(r'\d+', lines[line_idx])
    if not match:
        raise ValueError('Could not read the interaction count from the COHPCAR header.')
    num_interactions = int(match.group(0))
    if num_interactions < 1:
        raise ValueError(f'Invalid interaction count in COHPCAR header: {num_interactions}')

    bonds = []
    line_idx += 1
    for _ in range(num_interactions):
        check_cancel(cancel_check)
        if line_idx >= len(lines):
            raise ValueError('COHPCAR ended while reading the interaction list.')
        b_line = lines[line_idx].strip()
        parts = b_line.split()
        if len(parts) < 2:
            raise ValueError(f'Malformed COHPCAR interaction line: {b_line!r}')
        bonds.append(f'Bond_{parts[0]}: {parts[1]}')
        line_idx += 1

    # 找到数值数据块（跳过空行、注释行和可能的列名行）
    data_start = None
    for j in range(line_idx, len(lines)):
        stripped = lines[j].strip()
        if not stripped or stripped.startswith('#'):
            continue
        try:
            float(stripped.split()[0])
        except (ValueError, IndexError):
            continue
        data_start = j
        break
    if data_start is None:
        raise ValueError('COHPCAR contains no numeric data block.')

    try:
        raw_mat = np.atleast_2d(np.genfromtxt(lines[data_start:], comments='#', dtype=float))
    except Exception as exc:
        raise ValueError(f'Failed to parse COHPCAR numeric data: {exc}') from exc
    if raw_mat.ndim != 2 or raw_mat.shape[0] < 2 or raw_mat.shape[1] < 3:
        raise ValueError(f'Unexpected COHPCAR data shape: {raw_mat.shape}')
    if not np.all(np.isfinite(raw_mat)):
        raise ValueError('COHPCAR numeric data contains non-finite values.')

    avg_name = 'Average (Total Bonds)'
    all_bonds = [avg_name] + bonds
    n_sets = len(all_bonds)
    ncols = raw_mat.shape[1]
    expected_non_spin = 1 + 2 * n_sets
    expected_spin = 1 + 4 * n_sets
    if ncols == expected_spin:
        is_spin = True
    elif ncols == expected_non_spin:
        is_spin = False
    else:
        # 列数不标准时再尝试从文件头判断，并验证最小列数
        is_spin = any('spin' in l.lower() and '2' in l for l in lines[:10])
        required = expected_spin if is_spin else expected_non_spin
        if ncols < required:
            raise ValueError(
                f'Unexpected COHPCAR column count {ncols}; expected {expected_non_spin} '
                f'(non-spin) or {expected_spin} (spin) for {n_sets} interactions.')

    energies = raw_mat[:, 0]
    cohp_data = {'energies': energies, 'bonds': [avg_name] + bonds,
                 'is_spin': is_spin, 'data': {}}
    col_idx = 1
    for b in all_bonds:
        if is_spin:
            cohp_data['data'][b] = {
                'cohp_up': raw_mat[:, col_idx],
                'cohp_dw': raw_mat[:, col_idx + 1],
                'icohp_up': raw_mat[:, col_idx + 2],
                'icohp_dw': raw_mat[:, col_idx + 3],
            }
            col_idx += 4
        else:
            cohp_data['data'][b] = {
                'cohp_tot': raw_mat[:, col_idx],
                'icohp_tot': raw_mat[:, col_idx + 1],
            }
            col_idx += 2
    return cohp_data


def _parse_pdos_header(lines):
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if 'energy' in stripped.lower():
            tokens = stripped.lstrip('#').strip().split()
            if len(tokens) >= 2:
                return tokens, i + 1
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('#') and len(stripped.replace('#', '').split()) >= 2:
            return stripped.replace('#', '').strip().split(), i + 1
    raise ValueError("PDOS file has no recognizable header line (expected 'Energy ...').")


def _read_pdos_file(path):
    with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
        lines = fh.readlines()
    headers, start = _parse_pdos_header(lines)
    try:
        raw = np.genfromtxt(lines[start:], comments='#', dtype=float)
    except Exception as exc:
        raise ValueError(f'Failed to parse numeric data in {os.path.basename(path)}: {exc}') from exc
    if raw.size == 0:
        raise ValueError(f'PDOS file {os.path.basename(path)} has no numeric data.')
    raw = np.atleast_2d(raw)
    if raw.shape[0] < 2 or raw.shape[1] != len(headers):
        raise ValueError(
            f'{os.path.basename(path)}: data shape {raw.shape} does not match '
            f'header ({len(headers)} columns).')
    if not np.all(np.isfinite(raw)):
        raise ValueError(f'{os.path.basename(path)} contains non-finite values.')

    energies = raw[:, 0]
    values = raw[:, 1:]
    uniq, inv = np.unique(energies, return_inverse=True)
    if len(uniq) < 2:
        raise ValueError(f'PDOS file {os.path.basename(path)} has fewer than two unique energies.')
    if len(uniq) != len(energies):
        counts = np.bincount(inv, minlength=len(uniq)).astype(float)
        averaged = np.zeros((len(uniq), values.shape[1]))
        for j in range(values.shape[1]):
            averaged[:, j] = np.bincount(inv, weights=values[:, j], minlength=len(uniq)) / counts
        values = averaged
    mapped = {name: values[:, j] for j, name in enumerate(headers[1:])}
    if 'tot' not in mapped:
        mapped['tot'] = np.sum(values, axis=1)
    return uniq, mapped


def scan_and_parse_dat_folder(folder_path, cancel_check=None):
    """Scan and parse PDOS .dat files (paired UP/DW or single-channel)."""
    files = sorted(os.listdir(folder_path))
    spin_pattern = re.compile(r'^PDOS_([A-Za-z0-9]+)_(UP|DW)\.dat$', re.IGNORECASE)
    single_pattern = re.compile(r'^PDOS_([A-Za-z0-9]+)\.dat$', re.IGNORECASE)
    entries = {}
    for f in files:
        match = spin_pattern.match(f)
        if match:
            element, spin = match.group(1), match.group(2).upper()
            entries.setdefault(element, {'UP': None, 'DW': None, 'SINGLE': None})[spin] = os.path.join(folder_path, f)
            continue
        match = single_pattern.match(f)
        if match:
            element = match.group(1)
            entries.setdefault(element, {'UP': None, 'DW': None, 'SINGLE': None})['SINGLE'] = os.path.join(folder_path, f)

    resolved = {}
    for element, paths in entries.items():
        up, dw, single = paths['UP'], paths['DW'], paths['SINGLE']
        if up is None and dw is None and single is not None:
            up = single
        if up is not None or dw is not None:
            resolved[element] = {'UP': up, 'DW': dw}
    if not resolved:
        raise ValueError(
            'Could not find PDOS_[Element]_UP.dat / _DW.dat (or PDOS_[Element].dat) files!')

    names = sorted(resolved.keys())
    channel_data = {}
    sub_set = set()
    for element in names:
        check_cancel(cancel_check)
        up_path, dw_path = resolved[element]['UP'], resolved[element]['DW']
        up = _read_pdos_file(up_path) if up_path else None
        dw = _read_pdos_file(dw_path) if dw_path else None
        channel_data[element] = (up, dw)
        for entry in (up, dw):
            if entry is not None:
                sub_set.update(k for k in entry[1] if k != 'tot')
    if not sub_set:
        raise ValueError('PDOS files contain no orbital columns besides total DOS.')

    orb_order = {
        's': 0, 'py': 1, 'pz': 2, 'px': 3,
        'dxy': 4, 'dyz': 5, 'dz2': 6, 'dxz': 7, 'dx2-y2': 8,
    }
    sub_orbitals = sorted(sub_set, key=lambda x: orb_order.get(x, 99))
    keys = ['tot'] + sub_orbitals

    all_energies = []
    for up, dw in channel_data.values():
        for entry in (up, dw):
            if entry is not None:
                all_energies.append(entry[0])
    min_e = min(float(e.min()) for e in all_energies)
    max_e = max(float(e.max()) for e in all_energies)
    max_pts = max(len(e) for e in all_energies)
    pts = max(5000, max_pts)
    e_common = np.linspace(min_e, max_e, pts)

    def zeros(keyset):
        return {k: np.zeros(pts) for k in keyset}

    global_up, global_dw = zeros(keys), zeros(keys)
    orbitals = []
    for element in names:
        check_cancel(cancel_check)
        up, dw = channel_data[element]
        e_up = up[0] if up is not None else (dw[0] if dw is not None else np.array([]))
        e_dn = dw[0] if dw is not None else (up[0] if up is not None else np.array([]))
        orb = {
            'E_up': e_up, 'E_dn': e_dn,
            'up_mapped': up[1] if up is not None else {},
            'dw_mapped': dw[1] if dw is not None else {},
            'UP_interp': zeros(keys), 'DW_interp': zeros(keys),
        }
        for prefix, entry, target in (('UP', up, orb['UP_interp']), ('DW', dw, orb['DW_interp'])):
            if entry is None:
                continue
            check_cancel(cancel_check)
            energy, mapped = entry
            for sub in keys:
                if sub in mapped:
                    target[sub] = np.interp(e_common, energy, mapped[sub], left=0, right=0)
        for sub in keys:
            global_up[sub] += orb['UP_interp'][sub]
            global_dw[sub] += orb['DW_interp'][sub]
        orbitals.append(orb)

    plot_data = {
        'Names': names,
        'Orbitals': orbitals,
        'SubOrbitals': sub_orbitals,
        'E_common': e_common,
        'GlobalTotal': {'UP_interp': global_up, 'DW_interp': global_dw},
        'is_spin_polarized': all(
            resolved[el]['UP'] is not None and resolved[el]['DW'] is not None for el in names),
    }
    for node in [plot_data['GlobalTotal']] + plot_data['Orbitals']:
        for group, subs in ORBITAL_GROUPS.items():
            for spin_key in ('UP_interp', 'DW_interp'):
                target = node[spin_key]
                sub_arrays = [target[sub] for sub in subs if sub in target]
                if group in target and np.any(target[group]):
                    # 文件本身提供了分组列（如 "d"），保留它，避免被投影列覆盖
                    continue
                if sub_arrays:
                    target[group] = np.sum(sub_arrays, axis=0)
                else:
                    target[group] = np.zeros(pts)
    return plot_data
