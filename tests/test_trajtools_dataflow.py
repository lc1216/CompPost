"""Trajtools: loaded XYZ/CELL data must reach the advanced analysis dialog."""
import numpy as np

import Trajtools.view as traj_view
from Trajtools.analysis import (
    BOND_LENGTH_METRIC,
    EXCHANGE_METRIC,
    NETWORK_CLUSTER_METRIC,
)
from Trajtools.trajectory import build_trajectory
from Trajtools.utils import TrajParser
from Trajtools.view import NeighborStatsDialog, TrajExtractWidget


def _make_data(xyz_steps=(10, 20, 30), cell_steps=(20, 30)):
    xyz_lines = []
    for frame, step in enumerate(xyz_steps):
        xyz_lines.extend([
            "2",
            f"i = {step}",
            f"Ti {1.0 + frame:.6f} 1.0 1.0",
            f"O {2.0 + frame:.6f} 1.0 1.0",
        ])
    headers, parsed_xyz_steps = TrajParser.parseXYZSteps(xyz_lines)

    cell_lines = []
    cell_data = []
    for i, step in enumerate(cell_steps):
        lengths = (10.0 + i, 11.0 + i, 12.0 + i)
        cell_lines.append(
            f"{step} 0.0 {lengths[0]} 0 0 0 {lengths[1]} 0 0 0 {lengths[2]}")
        cell_data.append(np.diag(lengths))
    parsed_cell_steps, parsed_cell_data = TrajParser.parseCELLSteps(cell_lines)
    assert parsed_cell_steps == list(cell_steps)
    assert np.allclose(parsed_cell_data, cell_data)

    return {
        'M2_RawXYZ': xyz_lines,
        'M2_XYZHeaders': headers,
        'M2_XYZSteps': parsed_xyz_steps,
        'M2_CELLSteps': parsed_cell_steps,
        'M2_CELLData': parsed_cell_data,
    }


def _make_widget(data):
    widget = TrajExtractWidget()
    widget.data.update(data)
    widget.cb_xyz.clear()
    widget.cb_xyz.addItems([str(s) for s in data['M2_XYZSteps']])
    widget.cb_cell.clear()
    widget.cb_cell.addItems([str(s) for s in data['M2_CELLSteps']])
    return widget


def test_resolve_aligned_frame_uses_matching_step_and_cell(qapp):
    data = _make_data()
    widget = _make_widget(data)
    widget.cb_xyz.setCurrentIndex(1)  # XYZ step 20; CELL frames are steps 20 and 30

    frame = widget._resolve_aligned_frame()
    assert frame is not None
    assert frame['step'] == 20
    assert frame['xyz_idx'] == 1
    assert frame['cell_idx'] == 0

    parsed = TrajParser.parsePOSCARFull(frame['poscar'])
    assert np.allclose(parsed['lattice'], data['M2_CELLData'][0])
    assert list(parsed['symbols']) == ['Ti', 'O']
    # The selected XYZ frame (frame 1), not the first frame, was extracted.
    assert 'i = 20' in frame['poscar'][0]
    assert np.allclose(parsed['coords'][0], [2.0, 1.0, 1.0])

    widget.close()
    widget.deleteLater()


def test_resolve_aligned_frame_falls_back_to_first_common_step(qapp):
    data = _make_data()
    widget = _make_widget(data)
    widget.cb_xyz.setCurrentIndex(0)  # XYZ step 10 has no CELL frame

    frame = widget._resolve_aligned_frame()
    assert frame is not None
    assert frame['step'] == 20
    assert frame['xyz_idx'] == 1
    assert frame['cell_idx'] == 0
    assert 'i = 20' in frame['poscar'][0]

    widget.close()
    widget.deleteLater()


def test_reloading_invalidates_old_extracted_poscar(qapp):
    data = _make_data()
    widget = _make_widget(data)
    widget.data['M2_ExportPOSCAR'] = ['old']
    widget.txt_poscar.setPlainText('old')

    widget._clear_extracted_structure()
    assert 'M2_ExportPOSCAR' not in widget.data
    assert widget.txt_poscar.toPlainText() == ''

    widget.close()
    widget.deleteLater()


def test_open_stats_forwards_loaded_xyz_cell_without_manual_extract(qapp, monkeypatch):
    data = _make_data()
    widget = _make_widget(data)
    widget.cb_xyz.setCurrentIndex(1)
    captured = {}

    class _FakeDialog:
        def __init__(self, parent, poscar_lines=None, source_name="Main Preview Cache"):
            captured['parent'] = parent
            captured['poscar_lines'] = poscar_lines
            captured['source_name'] = source_name
            captured['trajectory'] = None
            captured['exec_called'] = False

        def set_trajectory(self, trajectory):
            captured['trajectory'] = trajectory

        def exec(self):
            captured['exec_called'] = True
            return 0

    monkeypatch.setattr(traj_view, 'NeighborStatsDialog', _FakeDialog)
    widget.open_stats()

    assert captured['exec_called']
    assert captured['poscar_lines'] is not None
    assert captured['source_name'] == 'Loaded XYZ + CELL trajectory (frame step 20)'
    parsed = TrajParser.parsePOSCARFull(captured['poscar_lines'])
    assert np.allclose(parsed['lattice'], data['M2_CELLData'][0])
    assert 'i = 20' in captured['poscar_lines'][0]
    traj = captured['trajectory']
    assert traj is not None
    assert traj.steps == [20, 30]
    assert traj.n_frames == 2

    widget.close()
    widget.deleteLater()


def test_dialog_set_trajectory_populates_static_and_evolution_tabs(qapp):
    data = _make_data()
    traj = build_trajectory(
        data['M2_RawXYZ'], data['M2_XYZHeaders'], data['M2_XYZSteps'],
        data['M2_CELLSteps'], data['M2_CELLData'])
    assert traj is not None

    dlg = NeighborStatsDialog(None)
    # No POSCAR and no manual extraction: the trajectory must initialize the suite.
    dlg.set_trajectory(traj)
    try:
        assert dlg.cell is not None
        assert dlg.coords.shape == (2, 3)
        assert 'Loaded XYZ + CELL trajectory' in dlg.lbl_status.text()
        assert 'frame step 20' in dlg.lbl_status.text()

        waiting_text = '- Waiting for data -'
        combos = (
            dlg.tab_rdf.cb_center, dlg.tab_rdf.cb_ligand,
            dlg.tab_coord.cb_coord_spec, dlg.tab_coord.cb_coord_ligand,
            dlg.tab_strain.cb_center, dlg.tab_strain.cb_ligand,
            dlg.tab_voronoi.cb_center, dlg.tab_voronoi.cb_ligand,
            dlg.tab_connectivity.cb_center1, dlg.tab_connectivity.cb_anion,
            dlg.tab_extract.cb_ext_center, dlg.tab_extract.cb_ext_ligand,
        )
        for combo in combos:
            assert combo.count() > 0
            assert combo.findText(waiting_text) == -1

        assert dlg.tab_rdf.btn_calc1.isEnabled()
        assert dlg.tab_coord.btn_calc_coord.isEnabled()
        assert dlg.tab_strain.btn_calc.isEnabled()
        assert dlg.tab_voronoi.btn_calc.isEnabled()
        assert dlg.tab_steinhardt.btn_calc.isEnabled()
        assert dlg.tab_connectivity.btn_calc.isEnabled()

        assert dlg.tab_evolution.trajectory is traj
        assert dlg.tab_frame_evolution.trajectory is traj
        assert dlg.tab_evolution.btn_calc.isEnabled()
        assert dlg.tab_frame_evolution.btn_calc.isEnabled()
        assert dlg.tab_frame_evolution.lbl_metrics.text().startswith(
            'Trajectory: 2 aligned frames.')
        for metric in (BOND_LENGTH_METRIC, EXCHANGE_METRIC, NETWORK_CLUSTER_METRIC):
            assert dlg.tab_frame_evolution.cb_metric.findText(metric) != -1
    finally:
        dlg.close()
        dlg.deleteLater()
