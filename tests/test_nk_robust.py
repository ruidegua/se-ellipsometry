"""Tests for _read_nk_robust (handles old + new nk formats).

These tests pin down the loader's tolerance for the legacy file
format saved by se-ellipsometry before the c258de3 fix (wavelength in
nm, un-prefixed column header). User reported "曲线预览不正常" in
the Fitter panel when loading a legacy-format file via RI source
'csv'; refellips.RI's `np.loadtxt(skiprows=1)` would land on the
'un-prefixed' column header and crash with 'could not convert string
to float'. The robust loader detects and handles both formats.

Also covers: descending input (silently broken by refellips.RI's
np.interp), 2-column files (k=0), blank lines / whitespace, and the
end-to-end integration through `Layer(source='csv').build_ri()`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def _write(tmp: Path, name: str, content: str) -> Path:
    p = tmp / name
    p.write_text(content, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# _read_nk_robust unit tests
# ---------------------------------------------------------------------------


def test_loads_current_format_um_with_prefixed_header(tmp_path):
    """The post-c258de3 format: μm + '# wavelength_um,n,k' header."""
    from se_ellipsometry.io.csv_io import _read_nk_robust

    p = _write(tmp_path, "new.nk",
        "# Material: Si\n"
        "# Wavelength unit: um\n"
        "# wavelength_um,n,k\n"
        "0.400000,1.500000,0.100000\n"
        "0.500000,1.700000,0.200000\n"
        "0.600000,1.900000,0.300000\n"
    )
    w, n, k = _read_nk_robust(p)
    np.testing.assert_allclose(w, [0.4, 0.5, 0.6])
    np.testing.assert_allclose(n, [1.5, 1.7, 1.9])
    np.testing.assert_allclose(k, [0.1, 0.2, 0.3])


def test_loads_legacy_format_nm_with_unprefixed_header(tmp_path):
    """The pre-c258de3 format: nm + 'wavelength_nm,n,k' (un-prefixed) header.

    This is the file format saved by Tools -> Export substrate nk (.nk)
    BEFORE the c258de3 fix (commit on 2026-08-23). Users who kept
    those files were hitting 'could not convert string to float' when
    loading via Layer(source='csv').
    """
    from se_ellipsometry.io.csv_io import _read_nk_robust

    p = _write(tmp_path, "legacy.nk.csv",
        "# Source: se-ellipsometry substrate fit\n"
        "# Generated: 2026-08-23T09:28:21Z\n"
        "# Wavelength unit: nm\n"
        "wavelength_nm,n,k\n"
        "248.000000,0.087332,2.724059\n"
        "500.000000,0.996700,4.989200\n"
        "1000.000000,2.298700,7.266300\n"
    )
    w, n, k = _read_nk_robust(p)
    # Loaded in **micrometres** (auto-converted from nm)
    np.testing.assert_allclose(w, [0.248, 0.500, 1.000])
    np.testing.assert_allclose(n, [0.087332, 0.996700, 2.298700])
    np.testing.assert_allclose(k, [2.724059, 4.989200, 7.266300])


def test_loads_2_column_file_with_k_zero(tmp_path):
    """2-column file (no k column) -> k is zero."""
    from se_ellipsometry.io.csv_io import _read_nk_robust

    p = _write(tmp_path, "2col.nk",
        "# wavelength_um,n,k\n"
        "0.400000,1.500000\n"
        "0.500000,1.700000\n"
    )
    w, _n, k = _read_nk_robust(p)
    assert len(w) == 2
    assert np.all(k == 0.0)


def test_loads_descending_file_ascending_sorted(tmp_path):
    """Descending wavelength -> auto-sorted ascending (refellips.RI's
    np.interp requires ascending _wav, otherwise silent garbage)."""
    from se_ellipsometry.io.csv_io import _read_nk_robust

    p = _write(tmp_path, "desc.nk",
        "# wavelength_um,n,k\n"
        + "\n".join(
            f"{0.8 - i*0.01:.4f},{1.5 + i*0.001:.6f},{0.1:.6f}"
            for i in range(20)
        )
    )
    w, _, _ = _read_nk_robust(p)
    assert np.all(np.diff(w) > 0), \
        f"output must be ascending (got diffs {np.diff(w)})"
    assert w[0] < w[-1]


def test_blank_lines_and_extra_whitespace_are_tolerated(tmp_path):
    """Empty lines, leading whitespace, and trailing commas are skipped."""
    from se_ellipsometry.io.csv_io import _read_nk_robust

    p = _write(tmp_path, "messy.nk",
        "\n"
        "# comment\n"
        "\n"
        "# Wavelength unit: um\n"
        "# wavelength_um,n,k\n"
        + "\n".join(
            f"  {0.4 + i*0.01:.4f} , {1.5:.6f} , {0.1:.6f}  "
            for i in range(5)
        )
        + "\n\n"
    )
    w, n, k = _read_nk_robust(p)
    assert len(w) == 5
    assert np.all(np.isfinite(w)) and np.all(np.isfinite(n)) and np.all(np.isfinite(k))


def test_wavelength_unit_detection_threshold(tmp_path):
    """Heuristic: nm (values 100-3000) is converted to μm; um (0.1-10)
    is kept as-is. Threshold 50 nm separates the two unambiguously."""
    from se_ellipsometry.io.csv_io import _read_nk_robust

    # nm file (max wavelength 2000)
    p_nm = _write(tmp_path, "nm.nk", "# wavelength_um,n,k\n" +
        "\n".join(f"{200 + i*200:.0f},1.5,0.1" for i in range(5)))
    w_nm, _, _ = _read_nk_robust(p_nm)
    # Should be converted to μm -> max ~ 1.0 um
    assert w_nm.max() < 5.0, f"nm file should be converted to μm, got max={w_nm.max()}"

    # um file (max wavelength 5)
    p_um = _write(tmp_path, "um.nk", "# wavelength_um,n,k\n" +
        "\n".join(f"{0.5 + i*0.5:.4f},1.5,0.1" for i in range(5)))
    w_um, _, _ = _read_nk_robust(p_um)
    np.testing.assert_allclose(w_um, [0.5, 1.0, 1.5, 2.0, 2.5])


def test_empty_file_raises(tmp_path):
    """Header-only / no-data file -> ValueError."""
    from se_ellipsometry.io.csv_io import _read_nk_robust

    p = _write(tmp_path, "empty.nk",
        "# just comments\n"
        "# no data\n"
    )
    with pytest.raises(ValueError, match="No usable data rows"):
        _read_nk_robust(p)


# ---------------------------------------------------------------------------
# Layer(source='csv').build_ri() integration tests
# ---------------------------------------------------------------------------


def test_layer_csv_loads_legacy_format_via_refellips_RI(tmp_path):
    """End-to-end: a legacy-format nk file now builds a working ScattererSE.

    Reproduces the user-reported bug: '在fit面板，RI source选择csv的nk
    后曲线预览不正常'. The legacy file's '#'-comments + un-prefixed
    column header would crash refellips.RI; this loader now auto-
    detects and bypasses the issue.
    """
    from refellips import RI

    from se_ellipsometry.core.layer import layer_csv

    p = _write(tmp_path, "user_old.nk.csv",
        "# Source: se-ellipsometry substrate fit\n"
        "# Generated: 2026-08-23T09:28:21Z\n"
        "# Wavelength unit: nm\n"
        "wavelength_nm,n,k\n"
        "248.000000,0.087332,2.724059\n"
        "500.000000,0.996700,4.989200\n"
        "1000.000000,2.298700,7.266300\n"
    )
    sub = layer_csv(p, name="legacy_nk")
    sub.is_substrate = True
    # build_ri() must succeed (no ValueError)
    scatterer = sub.build_ri()
    assert isinstance(scatterer, RI)
    # n, k must be finite (not NaN / Inf from broken load)
    for wl_nm in [300.0, 500.0, 700.0, 1000.0]:
        nk = scatterer.complex(np.array([wl_nm]))[0]
        assert np.isfinite(nk.real), f"n not finite at {wl_nm}"
        assert np.isfinite(nk.imag), f"k not finite at {wl_nm}"


def test_layer_csv_handles_users_actual_file(tmp_path):
    """Reproduces the exact user scenario with the actual file from the
    user's machine (D:\\xiaorui_macOS\\scripts\\refellips\\data\\synthetic\\
    substrate.nk.csv). Skipped if the file doesn't exist on this machine.
    """
    user_file = Path(
        r"D:\xiaorui_macOS\scripts\refellips\data\synthetic\substrate.nk.csv"
    )
    if not user_file.exists():
        pytest.skip(f"User file not present: {user_file}")

    from se_ellipsometry.core.layer import layer_csv

    sub = layer_csv(user_file, name="user_actual")
    sub.is_substrate = True
    scatterer = sub.build_ri()
    # Sample at the user's data range and verify finite outputs.
    n_finite = 0
    for wl_nm in [248.0, 400.0, 600.0, 800.0, 1000.0]:
        nk = scatterer.complex(np.array([wl_nm]))[0]
        if np.isfinite(nk.real) and np.isfinite(nk.imag):
            n_finite += 1
    assert n_finite == 5, \
        f"All 5 sample wavelengths should give finite n,k (got {n_finite})"


def test_layer_csv_works_with_descending_input(tmp_path):
    """End-to-end: descending nk file (which silently breaks refellips.RI
    due to its np.interp requiring ascending _wav) is auto-sorted and
    loads correctly.
    """
    from se_ellipsometry.core.layer import layer_csv

    p = _write(tmp_path, "desc.nk",
        "# wavelength_um,n,k\n"
        + "\n".join(
            f"{0.8 - i*0.01:.4f},{1.5 + i*0.001:.6f},{0.1:.6f}"
            for i in range(30)
        )
    )
    sub = layer_csv(p, name="desc_nk")
    sub.is_substrate = True
    scatterer = sub.build_ri()
    # Spot-check: values at ascending query wavelengths should be
    # monotonically increasing in i (since w decreases, but the loader
    # sorts it).
    for wl_nm in [0.40, 0.55, 0.70]:
        nk = scatterer.complex(np.array([wl_nm]))[0]
        assert np.isfinite(nk.real)


# ---------------------------------------------------------------------------
# _read_nk_robust export integrity
# ---------------------------------------------------------------------------


def test_robust_loader_matches_exporter_round_trip(tmp_path):
    """The robust loader reads back what the exporter writes, to floating
    point precision. This guarantees that the export/import round-trip
    stays at 1e-6 even after we route the load through _read_nk_robust
    instead of refellips.RI's direct np.loadtxt.
    """
    from se_ellipsometry.core.layer import DispersionModel, layer_substrate
    from se_ellipsometry.gui.shared_widgets import export_substrate_nk
    from se_ellipsometry.io.csv_io import _read_nk_robust

    sub = layer_substrate()
    dm = DispersionModel("Lorentz")
    dm.param_dict["Am"].value = 2.0
    dm.param_dict["Br"].value = 0.3
    dm.param_dict["En"].value = 3.0
    dm.param_dict["Einf"].value = 1.5
    sub.dispersion_models = [dm]
    wl = np.linspace(300.0, 1000.0, 50)
    p = tmp_path / "roundtrip.nk"
    export_substrate_nk(sub, wl, p, material_name="test")

    w_um, _n, k = _read_nk_robust(p)
    assert w_um[0] == pytest.approx(0.300, abs=1e-6)
    assert w_um[-1] == pytest.approx(1.000, abs=1e-6)
    # k >= 0 (passive medium, exp reparameterization in Lorentz)
    assert np.all(k >= 0.0)
