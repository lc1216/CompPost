"""BVEL parser validation tests."""
import pytest

from BVELtools.core import BVELParser, DEFAULT_VALENCES


def test_normalize_valence():
    assert BVELParser.normalize_valence("+2") == "+2"
    assert BVELParser.normalize_valence("2") == "+2"
    assert BVELParser.normalize_valence("-1") == "-1"
    for bad in ("", "abc", "+", "2+", "++1"):
        with pytest.raises(ValueError):
            BVELParser.normalize_valence(bad)


def test_parse_text_lines_fallback():
    lines = [
        "Cell 10.0 11.0 12.0 90 90 90",
        "Atom 1 Fe+3 0 0 0",
        "Atom 2 O-2 0 0 0",
    ]
    valences, cell, angles, found = BVELParser._parse_text_lines(lines)
    assert found is True
    assert cell == [10.0, 11.0, 12.0]
    assert angles == [90.0, 90.0, 90.0]
    assert valences == {"Fe": "+3", "O": "-2"}


def test_parse_text_lines_reports_missing_cell_and_uses_safe_valence():
    valences, cell, angles, found = BVELParser._parse_text_lines(["Atom 1 Fe 0 0 0"])
    assert found is False
    assert valences == {"Fe": DEFAULT_VALENCES["Fe"]}

    valences2, _, _, _ = BVELParser._parse_text_lines(["Atom 1 Fe3+ 0 0 0"])
    assert valences2 == {"Fe": DEFAULT_VALENCES["Fe"]}


def test_parse_structure_details_fallback_for_cfl(tmp_path):
    path = tmp_path / "structure.cfl"
    path.write_text(
        "Cell 10.0 11.0 12.0 90 90 90\n"
        "Atom 1 Fe+3 0 0 0\n"
        "Atom 2 O-2 0 0 0\n",
        encoding="utf-8",
    )
    details = BVELParser.parse_structure_details(str(path))
    assert details["cell_found"] is True
    assert details["cell_lengths"] == [10.0, 11.0, 12.0]
    assert details["valences"]["Fe"] == "+3"


def test_calculate_adaptive_mesh():
    assert BVELParser.calculate_adaptive_mesh([10.0, 11.0, 12.0], resolution=0.1) == (100, 110, 120)
    # 最小网格数 20
    assert BVELParser.calculate_adaptive_mesh([0.5, 0.5, 0.5], resolution=0.1) == (20, 20, 20)
