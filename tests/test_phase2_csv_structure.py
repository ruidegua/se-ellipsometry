"""Phase 2 tests -- core.structure + io.csv_io + optics.db_warnings."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from se_ellipsometry.core.dispersion import Lorentz
from se_ellipsometry.core.ema import make_mixed_layer
from se_ellipsometry.core.layer import (
    DispersionModel,
    Layer,
    layer_air,
    layer_model,
    layer_substrate,
)
from se_ellipsometry.core.structure import (
    Range,
    Structure,
    energy_to_wavelength,
    wavelength_to_energy,
)
from se_ellipsometry.io.csv_io import export_dat, read_se_csv, write_se_csv
from se_ellipsometry.io.refractiveindex_db import HAS_RII
from se_ellipsometry.optics.db_warnings import check_db_ranges

# ---------------------------------------------------------------------------
# energy_to_wavelength / wavelength_to_energy
# ---------------------------------------------------------------------------


def test_energy_to_wavelength():
    wl_min, wl_max = energy_to_wavelength(1.0, 5.0)
    assert abs(wl_min - 248.0) < 1e-6
    assert abs(wl_max - 1240.0) < 1e-6


def test_wavelength_to_energy():
    e_min, e_max = wavelength_to_energy(248.0, 1240.0)
    assert abs(e_min - 1.0) < 1e-6
    assert abs(e_max - 5.0) < 1e-6


def test_energy_to_wavelength_roundtrip():
    e_min, e_max = 1.5, 4.0
    wl_min, wl_max = energy_to_wavelength(e_min, e_max)
    e_min2, e_max2 = wavelength_to_energy(wl_min, wl_max)
    assert abs(e_min - e_min2) < 1e-6
    assert abs(e_max - e_max2) < 1e-6


def test_energy_to_wavelength_invalid_inputs():
    with pytest.raises(ValueError, match="must be > 0"):
        energy_to_wavelength(0, 5)
    with pytest.raises(ValueError, match="must be > 0"):
        energy_to_wavelength(1, -5)
    with pytest.raises(ValueError, match="< e_max"):
        energy_to_wavelength(5, 1)


def test_wavelength_to_energy_invalid_inputs():
    with pytest.raises(ValueError, match="must be > 0"):
        wavelength_to_energy(0, 800)
    with pytest.raises(ValueError, match="< wl_max"):
        wavelength_to_energy(800, 400)


# ---------------------------------------------------------------------------
# Range
# ---------------------------------------------------------------------------


def test_range_defaults():
    r = Range()
    assert r.wl_min_nm == 248.0
    assert r.wl_max_nm == 1240.0
    assert abs(r.e_min_eV - 1.0) < 1e-3
    assert abs(r.e_max_eV - 5.0) < 1e-3


def test_range_sync_from_energy():
    r = Range()
    r.sync_from_energy(2.0, 4.0)
    # E_min=2 -> wl_max=620, E_max=4 -> wl_min=310
    assert abs(r.wl_max_nm - 620.0) < 1e-3
    assert abs(r.wl_min_nm - 310.0) < 1e-3


def test_range_sync_from_wl():
    r = Range()
    r.sync_from_wl(300.0, 600.0)
    assert abs(r.e_max_eV - 1240.0 / 300.0) < 1e-3
    assert abs(r.e_min_eV - 1240.0 / 600.0) < 1e-3


def test_range_sync_ignores_invalid():
    """Invalid (non-positive or inverted) input is silently ignored."""
    r = Range()
    before_min = r.wl_min_nm
    r.sync_from_energy(0, 5)  # e_min <= 0
    assert r.wl_min_nm == before_min  # unchanged
    r.sync_from_wl(800, 400)  # wl_min >= wl_max
    assert r.wl_min_nm == before_min


def test_range_grid():
    r = Range()
    wl = r.wl_grid(10)
    assert len(wl) == 10
    assert abs(wl[0] - r.wl_min_nm) < 1e-6
    assert abs(wl[-1] - r.wl_max_nm) < 1e-6
    e = r.energy_grid(10)
    assert len(e) == 10
    assert e[0] < e[-1]  # energy increases opposite of wavelength


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------


def _make_sub():
    sub = layer_substrate(source="model")
    dm = DispersionModel("Cauchy")
    dm.param_dict["A"].value = 3.5
    dm.param_dict["B"].value = 0.0
    dm.param_dict["C"].value = 0.0
    sub.dispersion_models = [dm]
    return sub


def _make_middle(name="film"):
    return layer_model(Lorentz(Am=2.0, Br=0.5, En=3.0), thickness_ang=200.0, name=name)


def test_structure_requires_substrate_and_ambient():
    sub = _make_sub()
    air = layer_air()
    with pytest.raises(ValueError, match="substrate"):
        Structure([air])
    with pytest.raises(ValueError, match="ambient"):
        Structure([sub])
    # Multiple substrates
    sub2 = _make_sub()
    with pytest.raises(ValueError, match="substrate"):
        Structure([sub, sub2, air])
    # Multiple ambients
    air2 = layer_air()
    with pytest.raises(ValueError, match="ambient"):
        Structure([sub, air, air2])


def test_structure_substrate_ambient_accessors():
    sub = _make_sub()
    air = layer_air()
    mid = _make_middle()
    s = Structure([sub, mid, air])
    assert s.substrate is sub
    assert s.ambient is air
    assert s.middle_layers == [mid]


def test_structure_add_layer_default_inserts_before_ambient():
    sub = _make_sub()
    air = layer_air()
    s = Structure([sub, air])
    mid = _make_middle(name="film")
    s.add_layer(mid)
    assert s.middle_layers == [mid]
    assert s.layers[-1] is air  # ambient still last


def test_structure_add_layer_with_index():
    sub = _make_sub()
    air = layer_air()
    s = Structure([sub, air])
    mid1 = _make_middle(name="film1")
    mid2 = _make_middle(name="film2")
    s.add_layer(mid1, index=1)  # after substrate
    s.add_layer(mid2, index=2)  # before ambient
    assert s.layers[0] is sub
    assert s.layers[1] is mid1
    assert s.layers[2] is mid2
    assert s.layers[3] is air


def test_structure_remove_layer():
    sub = _make_sub()
    air = layer_air()
    mid = _make_middle()
    s = Structure([sub, mid, air])
    removed = s.remove_layer(1)
    assert removed is mid
    assert s.middle_layers == []


def test_structure_cannot_remove_substrate_or_ambient():
    sub = _make_sub()
    air = layer_air()
    s = Structure([sub, air])
    # substrate is at index 0
    with pytest.raises(ValueError, match="substrate"):
        s.remove_layer(0)
    # ambient is at index 1
    with pytest.raises(ValueError, match="ambient"):
        s.remove_layer(1)


def test_structure_build_for_refellips_order():
    sub = _make_sub()
    air = layer_air()
    mid = _make_middle()
    s = Structure([sub, mid, air])
    struct = s.build_for_refellips()
    # refellips.StructureSE supports __getitem__ / __len__ for slab access
    assert len(struct) == 3
    # refellips convention: top of structure = first slab
    # Our layers were [sub, mid, air]; reversed = [air, mid, sub]
    names = [struct[i].name for i in range(len(struct))]
    assert names[0] == "air"
    assert names[-1] == "sub"


def test_structure_build_for_refellips_with_mixed():
    """Mixed layer in middle builds correctly via core.ema."""
    sub = _make_sub()
    air = layer_air()
    # Build a mixed layer
    a = Layer(name="ri_A", source="model", is_subcomponent=True)
    dm = DispersionModel("Cauchy")
    dm.param_dict["A"].value = 1.5
    dm.param_dict["B"].value = 0.0
    dm.param_dict["C"].value = 0.0
    a.dispersion_models = [dm]
    b = Layer(name="ri_B", source="model", is_subcomponent=True)
    dm = DispersionModel("Cauchy")
    dm.param_dict["A"].value = 2.5
    dm.param_dict["B"].value = 0.0
    dm.param_dict["C"].value = 0.0
    b.dispersion_models = [dm]
    mixed = make_mixed_layer(a, b, vf_B=0.3, thickness_ang=500.0, name="mix")
    s = Structure([sub, mixed, air])
    struct = s.build_for_refellips()
    slabs = struct.slabs()
    assert len(slabs) == 3


def test_structure_varying_parameters_collects_across_layers():
    sub = _make_sub()
    air = layer_air()
    mid = _make_middle()
    s = Structure([sub, mid, air])
    vp = s.varying_parameters()
    # substrate (no thickness but has Cauchy dispersion): 3 params
    # middle: thickness + 4 Lorentz params = 5
    # ambient: 0
    assert len(vp) == 8


# ---------------------------------------------------------------------------
# CSV I/O
# ---------------------------------------------------------------------------


def test_write_and_read_4_column_roundtrip(tmp_path: Path):
    wl = np.linspace(400, 800, 21)
    aoi = np.full_like(wl, 70.0)
    psi = np.linspace(10, 30, 21)
    delta = np.linspace(100, 200, 21)
    p = tmp_path / "data.csv"
    write_se_csv(p, wl, aoi, psi, delta)
    df = read_se_csv(p)
    assert list(df.columns) == ["wavelength_nm", "aoi_deg", "psi_deg", "delta_deg"]
    assert len(df) == 21
    np.testing.assert_allclose(df["wavelength_nm"], wl)
    np.testing.assert_allclose(df["psi_deg"], psi)


def test_write_and_read_5_column_roundtrip(tmp_path: Path):
    wl = np.linspace(400, 800, 21)
    aoi = np.full_like(wl, 70.0)
    psi = np.linspace(10, 30, 21)
    delta = np.linspace(100, 200, 21)
    e = 1240.0 / wl
    p = tmp_path / "data.csv"
    write_se_csv(p, wl, aoi, psi, delta, energy_eV=e)
    df = read_se_csv(p)
    assert "energy_eV" in df.columns
    assert "wavelength_nm" in df.columns
    assert len(df) == 21
    # Tolerance: write_se_csv uses %.6f (6 decimals); the round-trip can
    # differ by ~1e-6 of the value.
    np.testing.assert_allclose(df["energy_eV"], e, atol=1e-5)


def test_read_se_csv_handles_comments_and_blank_lines(tmp_path: Path):
    p = tmp_path / "data.csv"
    p.write_text(
        "# header line 1\n"
        "# header line 2\n"
        "\n"
        "400.0 70.0 12.3 234.5\n"
        "500.0 70.0 14.5 200.1\n"
        "# inline comment\n"
        "600.0 70.0 15.0 180.0\n",
        encoding="utf-8",
    )
    df = read_se_csv(p)
    assert len(df) == 3
    assert df["wavelength_nm"].iloc[0] == 400.0


def test_read_se_csv_handles_csv_and_space_separated(tmp_path: Path):
    p = tmp_path / "data.csv"
    p.write_text(
        "wavelength_nm, aoi_deg, psi_deg, delta_deg\n"
        "400.0, 70.0, 12.3, 234.5\n"
        "500.0 70.0 14.5 200.1\n",
        encoding="utf-8",
    )
    df = read_se_csv(p)
    assert len(df) == 2


def test_read_se_csv_empty_raises(tmp_path: Path):
    p = tmp_path / "empty.csv"
    p.write_text("# only comments\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid data"):
        read_se_csv(p)


def test_read_se_csv_too_few_columns_raises(tmp_path: Path):
    p = tmp_path / "bad.csv"
    p.write_text("400.0 70.0 12.3\n", encoding="utf-8")
    with pytest.raises(ValueError, match=">= 4 columns"):
        read_se_csv(p)


def test_write_se_csv_header_comments(tmp_path: Path):
    p = tmp_path / "cm.csv"
    wl = np.array([500.0])
    write_se_csv(p, wl, np.array([70.0]), np.array([15.0]), np.array([180.0]),
                 header_comments=["stack: air|SiO2|Si", "AOI: 70"])
    text = p.read_text(encoding="utf-8")
    assert "# stack: air|SiO2|Si" in text
    assert "# AOI: 70" in text


def test_export_dat_writes_4_columns_no_header(tmp_path: Path):
    p = tmp_path / "data.dat"
    wl = np.array([400.0, 500.0, 600.0])
    export_dat(p, wl, np.array([70.0, 70.0, 70.0]), np.array([10, 15, 20]), np.array([100, 150, 200]))
    lines = p.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 3
    parts = lines[0].split()
    assert len(parts) == 4
    assert abs(float(parts[0]) - 400.0) < 1e-6


def test_read_se_csv_5col_autodetect_works(tmp_path: Path):
    """Auto-detection: 5-column file with col0 in eV range is parsed correctly."""
    p = tmp_path / "five.csv"
    p.write_text(
        "# Energy(eV), Wavelength(nm), AOI(deg), Psi(deg), Delta(deg)\n"
        "2.0, 620.0, 70.0, 15.0, 180.0\n"
        "3.0, 413.3, 70.0, 16.0, 170.0\n",
        encoding="utf-8",
    )
    df = read_se_csv(p)
    assert "energy_eV" in df.columns
    assert abs(df["energy_eV"].iloc[0] - 2.0) < 1e-3


# ---------------------------------------------------------------------------
# db_warnings
# ---------------------------------------------------------------------------


def _fake_db_layer(name, shelf="main", book="Si", page="Aspnes"):
    return SimpleNamespace(
        name=name, source="db",
        db_shelf=shelf, db_book=book, db_page=page,
    )


@pytest.mark.skipif(not HAS_RII, reason="refractiveindex package not installed")
def test_check_db_ranges_in_range():
    layer = _fake_db_layer("sub")
    wl = np.linspace(400, 800, 50)
    msgs = check_db_ranges([layer], wl)
    assert msgs == []


@pytest.mark.skipif(not HAS_RII, reason="refractiveindex package not installed")
def test_check_db_ranges_out_of_range():
    layer = _fake_db_layer("sub")
    msgs = check_db_ranges([layer], np.array([5000.0]))
    assert len(msgs) == 1
    assert "out of DB" in msgs[0]


def test_check_db_ranges_skips_non_db():
    csv_layer = SimpleNamespace(source="csv", csv_path="x.csv")
    model_layer = SimpleNamespace(source="model")
    msgs = check_db_ranges([csv_layer, model_layer], np.array([500.0]))
    assert msgs == []


def test_check_db_ranges_on_warn_callback():
    layer = SimpleNamespace(
        name="x", source="db",
        db_shelf="main", db_book="DOES_NOT_EXIST", db_page="Nope",
    )
    captured = []
    check_db_ranges([layer], np.array([500.0]), on_warn=captured.append)
    assert len(captured) >= 1  # either bad page or pre-check error


def test_check_db_ranges_empty_wl():
    layer = _fake_db_layer("x")
    msgs = check_db_ranges([layer], np.array([]))
    assert msgs == []
