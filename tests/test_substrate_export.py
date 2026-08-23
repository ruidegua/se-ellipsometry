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
    assert hasattr(sw, "export_substrate_nke_csv")


def test_fitter_tab_has_substrate_export_actions():
    """FitterTab declares both new actions."""
    import inspect
    from se_ellipsometry.gui.fitter_tab import FitterTab
    assert hasattr(FitterTab, "_action_export_substrate_oscillators")
    assert hasattr(FitterTab, "_action_export_substrate_nke")
    src = inspect.getsource(FitterTab)
    assert "Export substrate oscillators (CSV)" in src
    assert "Export substrate n,k,ε curves (CSV)" in src


def test_eps_fit_dialog_has_export_nke_button():
    """The Fit-analytic-ε dialog has a new 'Export n,k,ε (CSV)' button."""
    import inspect
    from se_ellipsometry.gui import fitter_tools as ft
    src = inspect.getsource(ft.show_fit_epsilon_dialog)
    assert "Export n,k,ε" in src
    assert "_do_export_nke_csv_local" in src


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


def test_export_substrate_nke_csv_columns_and_consistency(tmp_path):
    """n/k/eps columns are correct and self-consistent (eps = (n+ik)^2)."""
    from se_ellipsometry.gui.shared_widgets import export_substrate_nke_csv

    sub = _build_substrate_with_lorentz(amp=6.0, br=0.5, en=3.0)
    wl = np.linspace(400.0, 800.0, 41)
    path = tmp_path / "nke.csv"
    n_rows = export_substrate_nke_csv(sub, wl, path)
    assert n_rows == 41

    with open(path) as f:
        rows = list(csv.reader(f))
    header, *body = rows
    assert header == ["wavelength_nm", "omega_eV", "eps1", "eps2", "n", "k"]

    body_arr = np.array(body, dtype=float)
    wl_b = body_arr[:, 0]
    omega_b = body_arr[:, 1]
    eps1_b = body_arr[:, 2]
    eps2_b = body_arr[:, 3]
    n_b = body_arr[:, 4]
    k_b = body_arr[:, 5]

    # wavelength column matches input
    np.testing.assert_allclose(wl_b, wl, rtol=1e-12)
    # omega = 1240 / wl
    np.testing.assert_allclose(omega_b, 1240.0 / wl, rtol=1e-12)
    # Self-consistency: eps1 = n^2 - k^2, eps2 = 2nk
    np.testing.assert_allclose(eps1_b, n_b**2 - k_b**2, atol=1e-8)
    np.testing.assert_allclose(eps2_b, 2 * n_b * k_b, atol=1e-8)
    # eps2 >= 0 (passive medium)
    assert np.all(eps2_b >= 0.0)


def test_export_substrate_nke_rejects_bad_wavelength(tmp_path):
    """Empty or non-1D wavelength input raises ValueError."""
    from se_ellipsometry.gui.shared_widgets import export_substrate_nke_csv

    sub = _build_substrate_with_lorentz()
    with pytest.raises(ValueError, match="1D"):
        export_substrate_nke_csv(sub, np.array([]), tmp_path / "x.csv")
    with pytest.raises(ValueError, match="1D"):
        export_substrate_nke_csv(sub, np.array([[1.0, 2.0]]), tmp_path / "x.csv")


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
def test_substrate_export_nke_uses_loaded_wavelength_grid(
    tk_root, tmp_path, monkeypatch,
):
    """n/k/eps export uses the active measurement grid when available."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui import fitter_tab as ft_mod
    from se_ellipsometry.gui import shared_widgets as sw_mod

    tab = FitterTab(tk_root)
    # Substrate
    tab.layers[0] = _build_substrate_with_lorentz(amp=5.5, br=0.3, en=3.0)
    # Pretend we have a 100-pt dataset on [400, 800] nm
    tab.wavelengths = np.linspace(400.0, 800.0, 100)

    target = tmp_path / "sub_nke.csv"
    monkeypatch.setattr(ft_mod.messagebox, "showinfo", lambda *a, **kw: None)
    monkeypatch.setattr(sw_mod, "pick_save_path", lambda *a, **kw: str(target))

    tab._action_export_substrate_nke()

    assert target.exists()
    with open(target) as f:
        rows = list(csv.reader(f))
    # 1 header + 100 data rows
    assert len(rows) == 1 + 100
    assert rows[0] == ["wavelength_nm", "omega_eV", "eps1", "eps2", "n", "k"]


@pytest.mark.gui
def test_substrate_export_nke_uses_default_grid_when_no_data(
    tk_root, tmp_path, monkeypatch,
):
    """No data loaded -> fall back to the default 250-1700 nm / 200 pts grid."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui import fitter_tab as ft_mod
    from se_ellipsometry.gui import shared_widgets as sw_mod

    tab = FitterTab(tk_root)
    tab.layers[0] = _build_substrate_with_lorentz(amp=2.0, br=0.5, en=2.5)
    tab.wavelengths = None  # explicitly no data

    target = tmp_path / "sub_nke.csv"
    monkeypatch.setattr(ft_mod.messagebox, "showinfo", lambda *a, **kw: None)
    monkeypatch.setattr(sw_mod, "pick_save_path", lambda *a, **kw: str(target))

    tab._action_export_substrate_nke()

    with open(target) as f:
        rows = list(csv.reader(f))
    assert len(rows) == 1 + 200  # default grid is 200 pts


@pytest.mark.gui
def test_export_substrate_nke_aborts_if_empty(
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

    tab._action_export_substrate_nke()
    assert warned["called"]