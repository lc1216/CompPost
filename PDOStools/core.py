import os
import re
import numpy as np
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
    """
    计算指定能量窗口下的能带一阶矩（能带中心 Center）与二阶矩（能带宽度 Width/Dispersion）
    """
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

def scan_and_parse_dat_folder(folder_path):
    """扫描并解析 CP2K / 常用 DFT 生成的 PDOS_*.dat 文件集合"""
    files = os.listdir(folder_path)
    element_pairs = {}
    pattern = re.compile(r"PDOS_([A-Za-z0-9]+)_(UP|DW)\.dat$", re.IGNORECASE)
    
    for f in files:
        match = pattern.match(f)
        if match:
            element, spin = match.group(1), match.group(2).upper()
            if element not in element_pairs:
                element_pairs[element] = {'UP': None, 'DW': None}
            element_pairs[element][spin] = os.path.join(folder_path, f)
            
    valid_elements = {k: v for k, v in element_pairs.items() if v['UP'] and v['DW']}
    if not valid_elements:
        raise ValueError("Could not find matching pairs of PDOS_[Element]_UP.dat and PDOS_[Element]_DW.dat files!")
        
    plot_data = {'Names': list(valid_elements.keys()), 'Orbitals': [], 'SubOrbitals': []}
    min_e, max_e, max_pts = np.inf, -np.inf, 0
    
    first_el = plot_data['Names'][0]
    with open(valid_elements[first_el]['UP'], 'r') as f_head:
        for line in f_head:
            if line.strip().startswith('#') or 'Energy' in line:
                headers = line.replace('#', '').strip().split()
                if len(headers) > 2:
                    plot_data['SubOrbitals'] = headers[1:-1]
                break
    if not plot_data['SubOrbitals']:
        plot_data['SubOrbitals'] = ['s', 'p', 'd', 'tot']
        
    orb_order = {'s': 0, 'py': 1, 'pz': 2, 'px': 3, 'dxy': 4, 'dyz': 5, 'dz2': 6, 'dxz': 7, 'dx2-y2': 8}
    plot_data['SubOrbitals'] = sorted(list(plot_data['SubOrbitals']), key=lambda x: orb_order.get(x, 99))
    
    for element in plot_data['Names']:
        up_path = valid_elements[element]['UP']
        dw_path = valid_elements[element]['DW']
        
        with open(up_path, 'r') as f_head:
            file_headers = []
            for line in f_head:
                if line.strip().startswith('#') or 'Energy' in line:
                    file_headers = line.replace('#', '').strip().split()
                    break
        
        data_up = np.genfromtxt(up_path, comments='#')
        data_dw = np.genfromtxt(dw_path, comments='#')
        
        e_up, e_dw = data_up[:, 0], data_dw[:, 0]
        u_e_up, idx_up = np.unique(e_up, return_index=True)
        u_e_dn, idx_dn = np.unique(e_dw, return_index=True)
        
        up_mapped, dw_mapped = {}, {}
        for col_idx, h_name in enumerate(file_headers):
            if col_idx == 0: continue
            up_mapped[h_name] = data_up[idx_up, col_idx]
            dw_mapped[h_name] = np.abs(data_dw[idx_dn, col_idx])
            
        plot_data['Orbitals'].append({
            'E_up': u_e_up, 'E_dn': u_e_dn,
            'up_mapped': up_mapped, 'dw_mapped': dw_mapped
        })
        min_e = min(min_e, u_e_up.min(), u_e_dn.min())
        max_e = max(max_e, u_e_up.max(), u_e_dn.max())
        max_pts = max(max_pts, len(u_e_up), len(u_e_dn))
        
    pts = max(5000, max_pts)
    e_common = np.linspace(min_e, max_e, pts)
    plot_data['E_common'] = e_common
    
    plot_data['GlobalTotal'] = {
        'UP_interp': {'tot': np.zeros(pts)},
        'DW_interp': {'tot': np.zeros(pts)}
    }
    for sub in plot_data['SubOrbitals']:
        plot_data['GlobalTotal']['UP_interp'][sub] = np.zeros(pts)
        plot_data['GlobalTotal']['DW_interp'][sub] = np.zeros(pts)
        
    for orb in plot_data['Orbitals']:
        orb['UP_interp'] = {}
        orb['DW_interp'] = {}
        
        val_up_tot = np.interp(e_common, orb['E_up'], orb['up_mapped'].get('tot', 0.0), left=0, right=0)
        val_dw_tot = np.interp(e_common, orb['E_dn'], orb['dw_mapped'].get('tot', 0.0), left=0, right=0)
        
        orb['UP_interp']['tot'] = val_up_tot
        orb['DW_interp']['tot'] = val_dw_tot
        plot_data['GlobalTotal']['UP_interp']['tot'] += val_up_tot
        plot_data['GlobalTotal']['DW_interp']['tot'] += val_dw_tot
        
        for sub in plot_data['SubOrbitals']:
            val_up = np.interp(e_common, orb['E_up'], orb['up_mapped'].get(sub, 0.0), left=0, right=0)
            val_dw = np.interp(e_common, orb['E_dn'], orb['dw_mapped'].get(sub, 0.0), left=0, right=0)
            orb['UP_interp'][sub] = val_up
            orb['DW_interp'][sub] = val_dw
            plot_data['GlobalTotal']['UP_interp'][sub] += val_up
            plot_data['GlobalTotal']['DW_interp'][sub] += val_dw

    for node in [plot_data['GlobalTotal']] + plot_data['Orbitals']:
        if 's' in node['UP_interp']:
            node['UP_interp']['s'] = node['UP_interp']['s']
            node['DW_interp']['s'] = node['DW_interp']['s']
            
        for group, subs in ORBITAL_GROUPS.items():
            node['UP_interp'][group] = np.zeros(pts)
            node['DW_interp'][group] = np.zeros(pts)
            for s in subs:
                if s in node['UP_interp']:
                    node['UP_interp'][group] += node['UP_interp'][s]
                    node['DW_interp'][group] += node['DW_interp'][s]
            
    return plot_data