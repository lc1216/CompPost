"""PDOS / COHP parser tests with synthetic text files."""
import numpy as np
import pytest

from PDOStools.core import parse_cohpcar_lobster, scan_and_parse_dat_folder


def _write_pdos(path, energies, columns):
    headers = ["Energy"] + list(columns) + ["tot"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("# " + " ".join(headers) + "\n")
        for i, e in enumerate(energies):
            vals = [columns[name][i] for name in columns]
            tot = sum(vals)
            f.write(" ".join(str(x) for x in [e] + vals + [tot]) + "\n")


def test_scan_paired_pdos_unions_orbitals(tmp_path):
    energies = [-2.0, -1.0, 0.0, 1.0, 2.0]
    _write_pdos(tmp_path / "PDOS_Fe_UP.dat", energies,
                {"s": np.ones(5), "d": np.ones(5) * 2})
    _write_pdos(tmp_path / "PDOS_Fe_DW.dat", energies,
                {"s": np.zeros(5), "d": np.ones(5)})
    _write_pdos(tmp_path / "PDOS_Na_UP.dat", energies, {"s": np.ones(5)})
    _write_pdos(tmp_path / "PDOS_Na_DW.dat", energies, {"s": np.ones(5) * 0.5})

    data = scan_and_parse_dat_folder(str(tmp_path))

    assert data["Names"] == ["Fe", "Na"]
    assert set(data["SubOrbitals"]) == {"s", "d"}
    assert data["is_spin_polarized"] is True
    fe = data["Orbitals"][0]
    # Fe d: UP = 2, DW = 1 -> total group = 3 on every energy point
    assert np.allclose(fe["UP_interp"]["d"], 2.0)
    assert np.allclose(fe["DW_interp"]["d"], 1.0)
    assert np.allclose(fe["UP_interp"]["tot"], 3.0)
    assert np.allclose(fe["DW_interp"]["tot"], 1.0)
    # Na has no d orbitals -> zeros
    na = data["Orbitals"][1]
    assert np.allclose(na["UP_interp"]["d"], 0.0)


def test_scan_single_channel_pdos(tmp_path):
    energies = [-1.0, 0.0, 1.0]
    _write_pdos(tmp_path / "PDOS_Na.dat", energies, {"s": np.ones(3)})

    data = scan_and_parse_dat_folder(str(tmp_path))

    assert data["Names"] == ["Na"]
    assert data["is_spin_polarized"] is False
    orb = data["Orbitals"][0]
    assert np.allclose(orb["UP_interp"]["s"], 1.0)
    assert np.allclose(orb["DW_interp"]["s"], 0.0)
    assert np.allclose(orb["UP_interp"]["tot"], 1.0)


def test_scan_rejects_folder_without_files(tmp_path):
    with pytest.raises(ValueError):
        scan_and_parse_dat_folder(str(tmp_path))


def test_scan_rejects_bad_data_shape(tmp_path):
    with open(tmp_path / "PDOS_X_UP.dat", "w", encoding="utf-8") as f:
        f.write("# Energy s tot\n-1 1\n0 2\n")
    with pytest.raises(ValueError, match="does not match header"):
        scan_and_parse_dat_folder(str(tmp_path))


def _cohp_text(ncols_tail):
    rows = [
        "-2 " + " ".join(["1"] * ncols_tail),
        "-1 " + " ".join(["2"] * ncols_tail),
    ]
    return (
        "COHPCAR.lobster\n"
        "No. of interactions: 1\n"
        "1 Ti1 2 O1\n"
        "Energy COHP ICOHP\n"
        + "\n".join(rows) + "\n"
    )


def test_parse_cohpcar_non_spin(tmp_path):
    path = tmp_path / "COHPCAR.lobster"
    path.write_text(_cohp_text(4), encoding="utf-8")  # energy + avg(2) + bond(2)

    data = parse_cohpcar_lobster(str(path))

    assert data["is_spin"] is False
    assert data["bonds"] == ["Average (Total Bonds)", "Bond_1: Ti1"]
    assert np.allclose(data["energies"], [-2, -1])
    assert np.allclose(data["data"]["Average (Total Bonds)"]["cohp_tot"], [1, 2])


def test_parse_cohpcar_spin(tmp_path):
    path = tmp_path / "COHPCAR.lobster"
    path.write_text(_cohp_text(8), encoding="utf-8")  # energy + 2*4 spin columns

    data = parse_cohpcar_lobster(str(path))

    assert data["is_spin"] is True
    assert "cohp_up" in data["data"]["Bond_1: Ti1"]


def test_pdos_folder_worker_returns_data(qapp, tmp_path):
    from PDOStools.worker import PDOSFolderWorker

    energies = [-1.0, 0.0, 1.0]
    _write_pdos(tmp_path / "PDOS_Fe_UP.dat", energies, {"s": np.ones(3)})
    _write_pdos(tmp_path / "PDOS_Fe_DW.dat", energies, {"s": np.zeros(3)})

    w = PDOSFolderWorker(str(tmp_path))
    results, errors = [], []
    w.result.connect(results.append)
    w.error.connect(errors.append)
    w.run()

    assert errors == []
    assert results[0]["Names"] == ["Fe"]


def test_parse_cohpcar_rejects_bad_files(tmp_path):
    no_header = tmp_path / "no_header.lobster"
    no_header.write_text("garbage\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        parse_cohpcar_lobster(str(no_header))

    wrong_cols = tmp_path / "wrong_cols.lobster"
    wrong_cols.write_text(_cohp_text(3), encoding="utf-8")
    with pytest.raises(ValueError, match="column count"):
        parse_cohpcar_lobster(str(wrong_cols))
