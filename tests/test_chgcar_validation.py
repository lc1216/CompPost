"""CHGCAR difference validation: structure consistency and integral diagnostics."""
import numpy as np
import pytest

from Chgcartools.core import ChgcarParser


class _Lattice:
    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, dtype=float)


class _Specie:
    def __init__(self, symbol):
        self.symbol = symbol


class _Site:
    def __init__(self, symbol):
        self.specie = _Specie(symbol)


class _Structure:
    def __init__(self, matrix, symbols):
        self.lattice = _Lattice(matrix)
        self.sites = [_Site(s) for s in symbols]

    def __iter__(self):
        return iter(self.sites)

    def __len__(self):
        return len(self.sites)


def test_validate_difference_structures_accepts_consistent_inputs():
    cell = np.eye(3) * 10.0
    ab = _Structure(cell, ["Ti", "O", "O"])
    a = _Structure(cell, ["Ti", "O", "O"])
    b = _Structure(cell, ["Ti", "O", "O"])
    assert ChgcarParser.validate_difference_structures(ab, a, b) is True


def test_validate_difference_structures_rejects_lattice_mismatch():
    cell = np.eye(3) * 10.0
    other = cell.copy()
    other[0, 0] = 10.5
    ab = _Structure(cell, ["Ti", "O"])
    a = _Structure(other, ["Ti", "O"])
    b = _Structure(cell, ["Ti", "O"])
    with pytest.raises(ValueError, match="lattice"):
        ChgcarParser.validate_difference_structures(ab, a, b)


def test_validate_difference_structures_rejects_atom_order_and_count():
    cell = np.eye(3) * 10.0
    ab = _Structure(cell, ["Ti", "O"])
    reordered = _Structure(cell, ["O", "Ti"])
    with pytest.raises(ValueError, match="atom ordering"):
        ChgcarParser.validate_difference_structures(ab, reordered, ab)

    shorter = _Structure(cell, ["Ti"])
    with pytest.raises(ValueError, match="atom counts"):
        ChgcarParser.validate_difference_structures(ab, shorter, ab)


def test_charge_difference_diagnostics():
    shape = (2, 2, 2)
    ab = np.full(shape, 4.0)
    a = np.full(shape, 1.0)
    b = np.full(shape, 2.0)
    diff = ChgcarParser.compute_charge_difference(ab, a, b)
    diag = ChgcarParser.charge_difference_diagnostics(ab, a, b, diff)

    assert np.isclose(diag["sum_diff"], np.sum(diff))
    assert np.isclose(diag["sum_ab"], np.sum(ab))
    assert np.isclose(diag["diff_over_ab"], 0.25)
    assert diag["is_neutral"] is False

    # 中性组合：AB 总电荷等于 A + B
    b_neutral = np.full(shape, 3.0)
    diff_neutral = ChgcarParser.compute_charge_difference(ab, a, b_neutral)
    diag_neutral = ChgcarParser.charge_difference_diagnostics(ab, a, b_neutral, diff_neutral)
    assert np.isclose(diag_neutral["sum_diff"], 0.0)
    assert diag_neutral["is_neutral"] is True


def test_detect_locpot_from_filename_and_title(tmp_path):
    titled = tmp_path / "CHGCAR_potential.vasp"
    titled.write_text("Electrostatic potential\n", encoding="utf-8")
    assert ChgcarParser.detect_locpot(str(titled)) is True

    named = tmp_path / "LOCPOT"
    named.write_text("some title\n", encoding="utf-8")
    assert ChgcarParser.detect_locpot(str(named)) is True

    charge = tmp_path / "CHGCAR"
    charge.write_text("charge density\n", encoding="utf-8")
    assert ChgcarParser.detect_locpot(str(charge)) is False
