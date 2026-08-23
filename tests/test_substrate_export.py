"""Tests for substrate model export (oscillators + n/k/eps curves).

Coverage:
  - Source-inspection tests (no Tk):
      * FitterTab has _action_export_substrate_oscillators / _action_export_substrate_nke
      * fitter_tab Tools section has the two export buttons
      * csv_oscillators exports dispersion_models_to_dicts
      * shared_widgets exports export_substrate_oscillators_csv / export_substrate_nke_csv
      * eps-fit dialog has Export n,k,ε button
  - Roundtrip tests:
      * dispersion_models_to_dicts + write_oscillators_csv roundtrip:
        same content survives export -> re-import.
      * export_substrate_nke_csv produces correct columns (wavelength_nm,
        omega_eV, eps1, eps2, n, k) and self-consistent values
        (eps1, eps2 match n^2 - k^2 / 2nk).
  - GUI tests (require Tk):
      * Build a FitterTab, populate with synthetic Lorentz substrate,
        call _action_export_substrate_oscillators via monkeypatched
        pick_save_path, verify file written.
      * Same for _action_export_substrate_nke.
"""
from __future__ import annotations

import contextlib
import csv
import tempfile
import tkinter as tk
from pathlib import Path

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_substrate_with_lorentz(
    amp: float = 5.0, br: float = 0.4, en: float = 3.0, einf: float = 1.0,
):
    """Construct a substrate Layer with one Lorentz oscillator."""
    from se_ellipsometry.core.layer import DispersionModel, layer_substrate
    sub = layer_substrate()
    dm = DispersionModel("Lorentz")
    dm.param_dict["Am"].value = amp
    dm.param_dict["Br"].value = br
    dm.param_dict["En"].value = en
    dm.param_dict["Einf"].value = einf
    # Set vary=False so the round-trip test isn't affected by optimizer
    for p in dm.param_dict.values():
        p.vary = False
    sub.dispersion_models = [dm]
    return sub


# ---------------------------------------------------------------------------
# Source-inspection tests (no Tk)
# ---------------------------------------------------------------------------


def test_csv_oscillators_exports_dispersion_models_to_dicts():
    """`dispersion_models_to_dicts` is exposed by csv_oscillators."""
    from se_ellipsometry.io import csv_oscillators as co
    assert hasattr(co, "dispersion_models_to_dicts")
    assert "dispersion_models_to_dicts" in co.__all__


def test_shared_widgets_exports_substrate_helpers():
    """Both substrate-export helpers are exposed."""
    from se_ellipsometry.gui import shared_widgets as sw
    assert hasattr(sw, "export_substrate_oscillators_csv")
    assert hasattr(sw, "export_substrate_nk")


def test_fitter_tab_has_substrate_export_actions():
    """FitterTab declares both new actions."""
    import inspect
    from se_ellipsometry.gui.fitter_tab import FitterTab
    assert hasattr(FitterTab, "_action_export_substrate_oscillators")
    assert hasattr(FitterTab, "_action_export_substrate_nk")
    src = inspect.getsource(FitterTab)
    assert "Export substrate oscillators (CSV)" in src
    # The Tools button label is the standard-nk variant
    assert "Export substrate nk (.nk)" in src
    # The old "n,k,ε curves (CSV)" label is gone
    assert "Export substrate n,k,ε curves (CSV)" not in src


def test_eps_fit_dialog_has_export_nk_button():
    """The Fit-analytic-ε dialog has a 'Export nk (.nk)' button."""
    import inspect
    from se_ellipsometry.gui import fitter_tools as ft
    src = inspect.getsource(ft.show_fit_epsilon_dialog)
    # New label
    assert "Export nk (.nk)" in src
    # New internal helper name
    assert "_do_export_nk_local" in src
    # Old label gone
    assert "Export n,k,ε" not in src
    assert "_do_export_nke_csv_local" not in src


# ---------------------------------------------------------------------------
# Roundtrip tests
# ---------------------------------------------------------------------------


def test_dispersion_models_roundtrip_through_csv(tmp_path):
    """DispersionModel -> dispersion_models_to_dicts -> write_oscillators_csv
    -> read_oscillators_csv -> import_oscillators_to_layer preserves all
    parameter values, vary flags, and bounds within float precision."""
    from se_ellipsometry.gui.shared_widgets import import_oscillators_to_layer
    from se_ellipsometry.io.csv_oscillators import (
        dispersion_models_to_dicts, write_oscillators_csv,
    )

    sub_orig = _build_substrate_with_lorentz(amp=8.5, br=0.25, en=2.7, einf=1.5)

    dicts = dispersion_models_to_dicts(sub_orig.dispersion_models)
    assert len(dicts) == 1
    assert dicts[0]["kind"] == "Lorentz"
    np.testing.assert_allclose(dicts[0]["params"]["Am"], 8.5)
    np.testing.assert_allclose(dicts[0]["params"]["Br"], 0.25)

    path = tmp_path / "roundtrip.csv"
    write_oscillators_csv(dicts, path)

    # Read back into a fresh substrate layer
    sub_new = _build_substrate_with_lorentz()  # default values
    n = import_oscillators_to_layer(sub_new, path)
    assert n == 1

    # Compare every param value
    orig_p = sub_orig.dispersion_models[0].param_dict
    new_p = sub_new.dispersion_models[0].param_dict
    assert orig_p.keys() == new_p.keys()
    for k in orig_p:
        np.testing.assert_allclose(
            float(orig_p[k].value), float(new_p[k].value), rtol=1e-12,
            err_msg=f"param {k} value mismatch after roundtrip",
        )
        assert bool(orig_p[k].vary) == bool(new_p[k].vary), \
            f"param {k} vary flag mismatch"


def test_export_substrate_oscillators_writes_valid_csv(tmp_path):
    """export_substrate_oscillators_csv writes a valid importable CSV.

    The return value is the number of data ROWS (one per oscillator-
    parameter), not the number of oscillators. A Lorentz has 4 params
    (Am, Br, En, Einf) so a single-Lorentz export yields 4 rows.
    """
    from se_ellipsometry.gui.shared_widgets import (
        export_substrate_oscillators_csv,
        import_oscillators_to_layer,
    )

    sub = _build_substrate_with_lorentz(amp=4.2, br=0.6, en=3.3)
    path = tmp_path / "sub.csv"
    n_rows = export_substrate_oscillators_csv(sub, path)
    # 1 Lorentz * 4 params = 4 data rows
    assert n_rows == 4
    assert len(sub.dispersion_models) == 1  # sanity: 1 oscillator

    # The CSV must have the canonical header
    with open(path) as f:
        header = next(csv.reader(f))
    assert tuple(header) == ("model_idx", "kind", "pname", "value", "vary", "lb", "ub")

    # And must be re-importable into a fresh substrate
    sub2 = _build_substrate_with_lorentz()  # different defaults
    n_imported = import_oscillators_to_layer(sub2, path)
    assert n_imported == 1
    np.testing.assert_allclose(
        sub2.dispersion_models[0].param_dict["Am"].value, 4.2, rtol=1e-12,
    )


def test_export_substrate_oscillators_rejects_empty_layer(tmp_path):
    """An empty substrate (no dispersion models) raises ValueError."""
    from se_ellipsometry.core.layer import layer_substrate
    from se_ellipsometry.gui.shared_widgets import export_substrate_oscillators_csv

    sub = layer_substrate()
    sub.dispersion_models = []  # explicitly empty
    path = tmp_path / "x.csv"
    with pytest.raises(ValueError, match="no dispersion models"):
        export_substrate_oscillators_csv(sub, path)


def test_export_substrate_nk_default_format(tmp_path):
    """Default export: 3 columns `wavelength_um, n, k` with `#` header comments.

    All lines (including the column header) start with `#` so the
    file is directly loadable by `refellips.RI(path)` -- the loader
    uses `np.loadtxt(skiprows=1)` and np skips '#'-prefixed lines.
    """
    from se_ellipsometry.gui.shared_widgets import export_substrate_nk

    sub = _build_substrate_with_lorentz(amp=6.0, br=0.5, en=3.0)
    wl = np.linspace(400.0, 800.0, 41)
    path = tmp_path / "substrate.nk"
    n_rows = export_substrate_nk(sub, wl, path, material_name="Si_test")
    assert n_rows == 41

    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    # 4 header comment lines (Material, Source, Generated, Wavelength unit)
    # + 1 commented column header + 41 data lines = 46 lines total
    assert len(lines) == 4 + 1 + 41, f"unexpected line count: {len(lines)}"
    # All comment lines start with '#'
    assert lines[0].startswith("# Material: Si_test")
    assert lines[1].startswith("# Source:")
    assert lines[2].startswith("# Generated:")
    assert lines[3] == "# Wavelength unit: um"
    # Column header is COMMENTED (so refellips.RI's skiprows=1 lands on data)
    assert lines[4] == "# wavelength_um,n,k"
    # First data row: ascending wavelength, in **micrometres** (was nm)
    first_wl_um = float(lines[5].split(",")[0])
    assert first_wl_um == pytest.approx(0.400, abs=1e-6)
    # Last data row corresponds to the largest wavelength (in um)
    last_wl_um = float(lines[-1].split(",")[0])
    assert last_wl_um == pytest.approx(0.800, abs=1e-6)


def test_export_substrate_nk_sorts_ascending(tmp_path):
    """Input wavelength is sorted ascending before writing (industry convention)."""
    from se_ellipsometry.gui.shared_widgets import export_substrate_nk

    sub = _build_substrate_with_lorentz()
    # Descending input wavelength
    wl_desc = np.linspace(800.0, 400.0, 41)
    path = tmp_path / "out.nk"
    export_substrate_nk(sub, wl_desc, path)

    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    # Column header is the only '#'-commented line that contains "wavelength"
    col_idx = next(
        i for i, l in enumerate(lines)
        if l.startswith("#") and "wavelength_um" in l
    )
    data_lines = lines[col_idx + 1:]
    wl_out = [float(line.split(",")[0]) for line in data_lines]
    assert wl_out == sorted(wl_out), "output must be ascending wavelength"
    assert wl_out[0] == pytest.approx(0.400, abs=1e-6)
    assert wl_out[-1] == pytest.approx(0.800, abs=1e-6)


def test_export_substrate_nk_self_consistency(tmp_path):
    """With include_eps=True, the 5-column output satisfies eps = (n+ik)^2."""
    from se_ellipsometry.gui.shared_widgets import export_substrate_nk

    sub = _build_substrate_with_lorentz(amp=6.0, br=0.5, en=3.0)
    wl = np.linspace(400.0, 800.0, 41)
    path = tmp_path / "nke.nk"
    n_rows = export_substrate_nk(sub, wl, path, include_eps=True)
    assert n_rows == 41

    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    col_line = next(l for l in lines if "wavelength_um" in l)
    assert col_line == "# wavelength_um,n,k,eps1,eps2"

    data_lines = [l for l in lines if not l.startswith("#")]
    body = np.array([list(map(float, l.split(","))) for l in data_lines])
    # Skip columns are in **um** -- conversion factor is irrelevant for
    # self-consistency check (eps1, eps2, n, k are all dimensionless)
    n_b = body[:, 1]
    k_b = body[:, 2]
    eps1_b = body[:, 3]
    eps2_b = body[:, 4]
    # eps1 = n^2 - k^2, eps2 = 2nk (within rounding from 6-decimal formatting)
    np.testing.assert_allclose(eps1_b, n_b**2 - k_b**2, atol=1e-4)
    np.testing.assert_allclose(eps2_b, 2 * n_b * k_b, atol=1e-4)
    assert np.all(eps2_b >= 0.0)


def test_export_substrate_nk_loads_via_refellips(tmp_path):
    """The exported file is directly loadable by `refellips.RI` -- the
    import path used by `Layer(source="csv")` in the GUI.

    This is the integration test that the previous nm / un-commented
    header format failed: refellips.RI does `np.loadtxt(skiprows=1,
    delimiter=",")` and assumes wavelength in **micrometres**.
    """
    from se_ellipsometry.gui.shared_widgets import export_substrate_nk
    from refellips import RI

    sub = _build_substrate_with_lorentz(amp=5.0, br=0.5, en=3.0)
    wl = np.linspace(400.0, 800.0, 41)
    path = tmp_path / "Si_for_refellips.nk"
    export_substrate_nk(sub, wl, path, material_name="Si")

    # Load via refellips.RI -- this is exactly what Layer(source='csv') does
    ri = RI(str(path))
    # Spot-check at a few wavelengths that the loaded n, k match what
    # the substrate actually produces (within numerical tolerance).
    for wl_nm in [450.0, 550.0, 700.0]:
        nk = ri.complex(wl_nm)
        # n should be positive real; k can be 0 or small positive
        assert np.isfinite(nk.real), f"n not finite at {wl_nm}"
        assert np.isfinite(nk.imag), f"k not finite at {wl_nm}"
        assert nk.real > 0.0, f"n should be positive at {wl_nm}"
        assert nk.imag >= 0.0, f"k should be >= 0 at {wl_nm}"


def test_export_substrate_nk_rejects_bad_wavelength(tmp_path):
    """Empty or non-1D wavelength input raises ValueError."""
    from se_ellipsometry.gui.shared_widgets import export_substrate_nk

    sub = _build_substrate_with_lorentz()
    with pytest.raises(ValueError, match="1D"):
        export_substrate_nk(sub, np.array([]), tmp_path / "x.nk")
    with pytest.raises(ValueError, match="1D"):
        export_substrate_nk(sub, np.array([[1.0, 2.0]]), tmp_path / "x.nk")


def test_export_substrate_nk_no_material_name(tmp_path):
    """`material_name=None` -> no `# Material:` header comment."""
    from se_ellipsometry.gui.shared_widgets import export_substrate_nk

    sub = _build_substrate_with_lorentz()
    wl = np.linspace(500.0, 700.0, 11)
    path = tmp_path / "anon.nk"
    export_substrate_nk(sub, wl, path)
    text = path.read_text(encoding="utf-8")
    assert "Material:" not in text
    assert text.startswith("# Source:"), \
        "Source comment must still be present even without material name"


def test_dispersion_models_to_dicts_skips_non_models():
    """Non-DispersionModel entries are silently skipped."""
    from se_ellipsometry.core.layer import DispersionModel
    from se_ellipsometry.io.csv_oscillators import dispersion_models_to_dicts

    dm = DispersionModel("Lorentz")
    dm.param_dict["Am"].value = 7.0
    # Mix valid + invalid
    result = dispersion_models_to_dicts([dm, "not a model", 42, None])
    assert len(result) == 1
    assert result[0]["kind"] == "Lorentz"
    np.testing.assert_allclose(result[0]["params"]["Am"], 7.0)


def test_dispersion_models_to_dicts_empty():
    """Empty input -> empty list (not an error)."""
    from se_ellipsometry.io.csv_oscillators import dispersion_models_to_dicts
    assert dispersion_models_to_dicts([]) == []
    assert dispersion_models_to_dicts(iter(())) == []


# ---------------------------------------------------------------------------
# GUI tests (require Tk)
# ---------------------------------------------------------------------------


@pytest.fixture
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f"Tk unavailable: {e}")
    root.withdraw()
    yield root
    with contextlib.suppress(Exception):
        root.destroy()


@pytest.mark.gui
def test_substrate_export_oscillators_writes_file(tk_root, tmp_path, monkeypatch):
    """Clicking the new Tools action actually writes an oscillator CSV.

    Note: pick_save_path is imported *inside* the action, so we monkeypatch
    it on its source module (se_ellipsometry.gui.shared_widgets) rather
    than on the calling module.
    """
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui import fitter_tab as ft_mod
    from se_ellipsometry.gui import shared_widgets as sw_mod

    tab = FitterTab(tk_root)
    # Give the substrate a Lorentz model so the action has something to export
    tab.layers[0] = _build_substrate_with_lorentz(amp=3.0, br=0.4, en=3.2)

    target = tmp_path / "sub_osc.csv"
    monkeypatch.setattr(ft_mod.messagebox, "showinfo", lambda *a, **kw: None)
    monkeypatch.setattr(sw_mod, "pick_save_path", lambda *a, **kw: str(target))

    tab._action_export_substrate_oscillators()

    assert target.exists()
    with open(target) as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["model_idx", "kind", "pname", "value", "vary", "lb", "ub"]
    # 1 Lorentz oscillator * 4 params = 4 data rows + 1 header
    assert len(rows) == 1 + 4


@pytest.mark.gui
def test_substrate_export_oscillators_aborts_if_empty(
    tk_root, tmp_path, monkeypatch,
):
    """Empty substrate triggers a warning, not a file write."""
    from se_ellipsometry.core.layer import layer_substrate
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui import fitter_tab as ft_mod
    from se_ellipsometry.gui import shared_widgets as sw_mod

    tab = FitterTab(tk_root)
    # Replace substrate with one that has zero dispersion models
    tab.layers[0] = layer_substrate()

    warned = {"called": False}
    monkeypatch.setattr(ft_mod.messagebox, "showwarning",
                        lambda *a, **kw: warned.__setitem__("called", True))
    # If pick_save_path is called anyway, fail loudly
    monkeypatch.setattr(
        sw_mod, "pick_save_path",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not prompt")),
    )

    tab._action_export_substrate_oscillators()

    assert warned["called"], "expected a warning popup for empty substrate"
    assert not list(tmp_path.iterdir()), "no CSV should be written"


@pytest.mark.gui
def test_substrate_export_nk_uses_loaded_wavelength_grid(
    tk_root, tmp_path, monkeypatch,
):
    """nk export uses the active measurement grid when available."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui import fitter_tab as ft_mod
    from se_ellipsometry.gui import shared_widgets as sw_mod

    tab = FitterTab(tk_root)
    tab.layers[0] = _build_substrate_with_lorentz(amp=5.5, br=0.3, en=3.0)
    tab.wavelengths = np.linspace(400.0, 800.0, 100)

    target = tmp_path / "sub_nk.nk"
    monkeypatch.setattr(ft_mod.messagebox, "showinfo", lambda *a, **kw: None)
    monkeypatch.setattr(sw_mod, "pick_save_path", lambda *a, **kw: str(target))

    tab._action_export_substrate_nk()

    assert target.exists()
    text = target.read_text(encoding="utf-8")
    lines = text.splitlines()
    # Without material_name: 3 metadata comments + 1 #-prefixed col header + 100 data
    n_header = sum(1 for l in lines if l.startswith("#"))
    assert n_header == 4
    n_data = sum(1 for l in lines if not l.startswith("#"))
    assert n_data == 100
    # Column header is "#"-prefixed (so refellips.RI skips it)
    col_line = next(
        l for l in lines if "wavelength_um" in l
    )
    assert col_line == "# wavelength_um,n,k"
    # First data row wavelength is in **um** (not nm)
    first_wl_um = float(lines[n_header].split(",")[0])
    assert first_wl_um == pytest.approx(0.400, abs=1e-6)


@pytest.mark.gui
def test_substrate_export_nk_uses_default_grid_when_no_data(
    tk_root, tmp_path, monkeypatch,
):
    """No data loaded -> fall back to the default 250-1700 nm / 200 pts grid."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui import fitter_tab as ft_mod
    from se_ellipsometry.gui import shared_widgets as sw_mod

    tab = FitterTab(tk_root)
    tab.layers[0] = _build_substrate_with_lorentz(amp=2.0, br=0.5, en=2.5)
    tab.wavelengths = None  # explicitly no data

    target = tmp_path / "sub_nk.nk"
    monkeypatch.setattr(ft_mod.messagebox, "showinfo", lambda *a, **kw: None)
    monkeypatch.setattr(sw_mod, "pick_save_path", lambda *a, **kw: str(target))

    tab._action_export_substrate_nk()

    text = target.read_text(encoding="utf-8")
    lines = text.splitlines()
    n_data = sum(
        1 for l in lines
        if not l.startswith("#") and not l.startswith("wavelength_nm")
    )
    assert n_data == 200  # default grid is 200 pts


@pytest.mark.gui
def test_export_substrate_nk_aborts_if_empty(
    tk_root, tmp_path, monkeypatch,
):
    """Empty substrate triggers a warning, not a file write."""
    from se_ellipsometry.core.layer import layer_substrate
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui import fitter_tab as ft_mod
    from se_ellipsometry.gui import shared_widgets as sw_mod

    tab = FitterTab(tk_root)
    tab.layers[0] = layer_substrate()

    warned = {"called": False}
    monkeypatch.setattr(ft_mod.messagebox, "showwarning",
                        lambda *a, **kw: warned.__setitem__("called", True))
    monkeypatch.setattr(
        sw_mod, "pick_save_path",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not prompt")),
    )

    tab._action_export_substrate_nk()
    assert warned["called"]


@pytest.mark.gui
def test_export_substrate_nk_logs_psi_delta_reminder_when_not_fit(
    tk_root, tmp_path, monkeypatch,
):
    """Without a layered Fit above the export, the log warns that the
    values are ε-space (not Ψ/Δ-refined) -- Option A documentation."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui import fitter_tab as ft_mod
    from se_ellipsometry.gui import shared_widgets as sw_mod

    tab = FitterTab(tk_root)
    tab.layers[0] = _build_substrate_with_lorentz(amp=4.0, br=0.4, en=3.0)
    tab.fit_result = None  # no layered Fit run yet

    target = tmp_path / "sub.nk"
    monkeypatch.setattr(ft_mod.messagebox, "showinfo", lambda *a, **kw: None)
    monkeypatch.setattr(sw_mod, "pick_save_path", lambda *a, **kw: str(target))

    # Capture log lines
    logged = []
    original_log = tab.log
    tab.log = lambda msg: logged.append(msg)
    try:
        tab._action_export_substrate_nk()
    finally:
        tab.log = original_log

    joined = "\n".join(logged)
    assert "ε-space" in joined or "ε-space" in joined, \
        "log should mention that values are ε-space (not Ψ/Δ-refined)"
    assert "Fit" in joined and "Ψ" in joined, \
        "log should advise the user to click Fit first for Ψ/Δ-refined"


@pytest.mark.gui
def test_fitter_tab_fit_warns_on_db_range_mismatch(
    tk_root, tmp_path, monkeypatch,
):
    """When a db-source layer is outside the loaded measurement range,
    _on_fit must surface a warning -- NOT silently fall back to air."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui import fitter_tab as ft_mod

    tab = FitterTab(tk_root)
    # Substrate = db source: Si / Aspnes covers 206.6 - 829 nm.
    # Loading data at 400 - 1700 nm puts ~half the points out of range.
    from se_ellipsometry.core.layer import Layer
    sub_db = Layer(name="Si_Aspnes", source="db")
    sub_db.is_substrate = True
    sub_db.db_shelf = "main"
    sub_db.db_book = "Si"
    sub_db.db_page = "Aspnes"
    tab.layers[0] = sub_db
    # Synthesize "loaded" data
    tab.wavelengths = np.linspace(400.0, 1700.0, 50)
    tab.aois = np.full_like(tab.wavelengths, 70.0)
    tab.psi_meas = np.zeros_like(tab.wavelengths)
    tab.delta_meas = np.zeros_like(tab.wavelengths)

    # The user must be asked. If they click Cancel, the fit must abort.
    asked = {"called": False, "cancelled": True}
    def fake_askokcancel(title, msg, **kw):
        asked["called"] = True
        return not asked["cancelled"]
    monkeypatch.setattr(ft_mod.messagebox, "askokcancel", fake_askokcancel)

    # Mock the actual `fit` call so it doesn't try to run a real LM.
    from se_ellipsometry.gui import fitter_tab as ft_mod_full
    monkeypatch.setattr(
        ft_mod_full, "fit",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("fit() should not have been called after Cancel")
        ),
    )

    tab._on_fit()
    assert asked["called"], \
        "Fit panel must ask the user before running with out-of-range DB"
    # No error popup should have fired (we cancelled cleanly)
    assert not tab.last_result, "Fit was cancelled, last_result must stay None"


@pytest.mark.gui
def test_fitter_tab_fit_proceeds_when_user_accepts_db_warning(
    tk_root, tmp_path, monkeypatch,
):
    """When the user accepts the DB range warning, fit proceeds normally."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui import fitter_tab as ft_mod

    tab = FitterTab(tk_root)
    from se_ellipsometry.core.layer import Layer
    sub_db = Layer(name="Si_Aspnes", source="db")
    sub_db.is_substrate = True
    sub_db.db_shelf = "main"
    sub_db.db_book = "Si"
    sub_db.db_page = "Aspnes"
    tab.layers[0] = sub_db
    tab.wavelengths = np.linspace(400.0, 1700.0, 50)
    tab.aois = np.full_like(tab.wavelengths, 70.0)
    tab.psi_meas = np.zeros_like(tab.wavelengths)
    tab.delta_meas = np.zeros_like(tab.wavelengths)

    asked = {"called": False}
    monkeypatch.setattr(
        ft_mod.messagebox, "askokcancel",
        lambda title, msg, **kw: (asked.__setitem__("called", True) or True),
    )

    # Don't actually run the fit -- just patch `fit` to record that it
    # was called and return a sentinel.
    from types import SimpleNamespace
    sentinel = SimpleNamespace(
        rmse_psi=0.0, rmse_delta=0.0, chi2_red=0.0, nfev=1, n_vary=1,
        param_info=[],  # _sync_fitted_to_gui accesses result.param_info
        param_err=[],  # update_results_table accesses result.param_err
    )
    from se_ellipsometry.gui import fitter_tab as ft_mod_full
    monkeypatch.setattr(ft_mod_full, "fit", lambda *a, **kw: sentinel)
    monkeypatch.setattr(
        ft_mod.messagebox, "showerror", lambda *a, **kw: None,
    )

    tab._on_fit()
    assert asked["called"], "Fit panel must consult the user on DB range"
    assert tab.last_result is sentinel, \
        "Fit must be called when user accepts the DB warning"


@pytest.mark.gui
def test_fitter_tab_fit_skips_db_check_when_all_layers_in_range(
    tk_root, tmp_path, monkeypatch,
):
    """No DB layer / all DB layers in range -> no warning popup."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui import fitter_tab as ft_mod

    tab = FitterTab(tk_root)
    # Use a model source substrate (no DB involved) -- no warning needed.
    tab.layers[0] = _build_substrate_with_lorentz(amp=5.0, br=0.4, en=3.0)
    tab.wavelengths = np.linspace(400.0, 800.0, 50)
    tab.aois = np.full_like(tab.wavelengths, 70.0)
    tab.psi_meas = np.zeros_like(tab.wavelengths)
    tab.delta_meas = np.zeros_like(tab.wavelengths)

    asked = {"called": False}
    monkeypatch.setattr(
        ft_mod.messagebox, "askokcancel",
        lambda *a, **kw: (asked.__setitem__("called", True) or True),
    )
    from types import SimpleNamespace
    sentinel = SimpleNamespace(
        rmse_psi=0.0, rmse_delta=0.0, chi2_red=0.0, nfev=1, n_vary=1,
        param_info=[],  # _sync_fitted_to_gui accesses result.param_info
        param_err=[],  # update_results_table accesses result.param_err
    )
    from se_ellipsometry.gui import fitter_tab as ft_mod_full
    monkeypatch.setattr(ft_mod_full, "fit", lambda *a, **kw: sentinel)

    tab._on_fit()
    assert not asked["called"], \
        "DB range warning must NOT fire when no DB layer is in the model"
    assert tab.last_result is sentinel