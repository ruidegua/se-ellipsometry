"""Tests for the Sub-range (wavelength trim) feature in FitterTab.

Coverage:
  - Source-inspection tests:
      * FitterTab has the trim-row attributes (wl_min_var, wl_max_var, etc.)
      * FitterTab has _action_apply_trim and _action_reset_trim methods
      * The trim-row is built in __init__ (not added later)
      * load_data() snapshots the original arrays into _orig_*
  - GUI tests (with Tk):
      * Build a FitterTab, populate with synthetic 1000-point CSV,
        confirm Apply keeps the requested wavelength window,
        confirm Reset restores all points.
      * Apply a trim and confirm tab.wavelengths etc. are sliced.
      * Reset is disabled until a trim is active.
"""
from __future__ import annotations

import contextlib
import tkinter as tk
from pathlib import Path

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Fixtures + helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def tk_root():
    """A Tk root that withdraws itself. Skipped if Tk unavailable."""
    try:
        root = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f"Tk unavailable: {e}")
    root.withdraw()
    yield root
    with contextlib.suppress(Exception):
        root.destroy()


def _make_synthetic_csv(
    tmp_dir: Path,
    n: int = 1000,
    wl_min: float = 240.0,
    wl_max: float = 1700.0,
) -> Path:
    """Write a synthetic Lorentz CSV with n ascending wavelengths."""
    from se_ellipsometry.io.csv_io import write_se_csv
    from se_ellipsometry.optics.se_bspline import forward_psi_delta_from_eps

    wl_nm = np.linspace(wl_min, wl_max, n)
    omega_eV = 1240.0 / wl_nm  # descending (real-world shape)
    eps_inf, Am, Br, En = 1.5, 8.0, 0.5, 3.0
    eps = eps_inf + Am * Br * omega_eV / (
        En ** 2 - omega_eV ** 2 - 1j * Br * omega_eV
    )
    psi, delta = forward_psi_delta_from_eps(eps.real, eps.imag, 70.0)
    rng = np.random.default_rng(42)
    psi += rng.normal(0, 0.02, psi.shape)
    delta += rng.normal(0, 0.05, delta.shape)
    path = tmp_dir / "subrange_synth.csv"
    write_se_csv(
        path,
        wavelength_nm=wl_nm,
        aoi_deg=np.full_like(wl_nm, 70.0),
        psi_deg=psi,
        delta_deg=delta,
    )
    return path


def _populate_tab_with_csv(tab, csv_path) -> None:
    from se_ellipsometry.io.csv_io import read_se_csv
    df = read_se_csv(csv_path)
    tab.wavelengths = df["wavelength_nm"].to_numpy()
    tab.aois = df["aoi_deg"].to_numpy()
    tab.psi_meas = df["psi_deg"].to_numpy()
    tab.delta_meas = df["delta_deg"].to_numpy()
    tab.wl = tab.wavelengths
    tab.data_file = str(csv_path)
    tab.aoi = float(np.median(tab.aois))
    # Mirror what load_data does: snapshot originals and seed entries.
    tab._orig_wavelengths = tab.wavelengths.copy()
    tab._orig_aois = tab.aois.copy()
    tab._orig_psi_meas = tab.psi_meas.copy()
    tab._orig_delta_meas = tab.delta_meas.copy()
    tab._trim_active = False
    # Re-enable the Sub-range buttons (Apply active, Reset disabled until
    # a trim is actually applied). Production load_data() does this.
    tab._update_trim_buttons_state()


def _find_widget(parent, predicate):
    """Depth-first search for a widget whose winfo_class+attrs satisfy predicate."""
    stack = [parent]
    while stack:
        w = stack.pop()
        try:
            if predicate(w):
                return w
        except Exception:
            pass
        stack.extend(w.winfo_children())
    return None


def _is_entry(parent, needle: str):
    def _p(w):
        try:
            if w.winfo_class() == "TEntry":
                # ttk.Entry doesn't expose its textvariable reliably; match
                # by widget order/position instead. Use a position-based
                # index via winfo_children walk ordering (parent -> children).
                return True
        except Exception:
            pass
        return False
    return _find_widget(parent, _p)


def _button_with_text(parent, needle: str):
    def _p(w):
        try:
            if w.winfo_class() in ("TButton", "Button"):
                t = w.cget("text") or ""
                if needle in t:
                    return True
        except Exception:
            pass
        return False
    return _find_widget(parent, _p)


# ---------------------------------------------------------------------------
# Source-inspection tests (no Tk)
# ---------------------------------------------------------------------------


def _fitter_tab_source() -> str:
    """Read the FitterTab source file via inspect (path-independent)."""
    import inspect

    from se_ellipsometry.gui.fitter_tab import FitterTab
    src_path = inspect.getsourcefile(FitterTab)
    return Path(src_path).read_text(encoding="utf-8")


def test_fitter_tab_has_subrange_attrs():
    """FitterTab declares all the sub-range state attributes."""
    src_text = _fitter_tab_source()
    for attr in (
        "_orig_wavelengths",
        "_orig_aois",
        "_orig_psi_meas",
        "_orig_delta_meas",
        "_trim_active",
        "wl_min_var",
        "wl_max_var",
    ):
        assert attr in src_text, f"missing attribute {attr}"


def test_fitter_tab_has_trim_action_methods():
    """FitterTab exposes _action_apply_trim and _action_reset_trim."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    assert hasattr(FitterTab, "_action_apply_trim")
    assert hasattr(FitterTab, "_action_reset_trim")


def test_subrange_row_built_in_build_widgets():
    """The Sub-range row is built inside _build_widgets (called from __init__)."""
    import inspect

    from se_ellipsometry.gui.fitter_tab import FitterTab
    src = inspect.getsource(FitterTab._build_widgets)
    assert "Sub-range λ" in src, "Sub-range row label missing from _build_widgets"
    assert "wl_min_var" in src
    assert "wl_max_var" in src
    assert "_update_trim_buttons_state" in src, (
        "Sub-range row should call _update_trim_buttons_state to set initial state"
    )


def test_load_data_snapshots_originals():
    """load_data() captures the loaded arrays into the _orig_* slots."""
    import inspect

    from se_ellipsometry.gui.fitter_tab import FitterTab
    src = inspect.getsource(FitterTab.load_data)
    assert "_orig_wavelengths" in src
    assert "_orig_psi_meas" in src
    assert "_orig_delta_meas" in src


def test_apply_trim_drops_caches_on_subset_change():
    """Applying a trim clears last_inversion / last_bspline / last_eps_fit."""
    import inspect

    from se_ellipsometry.gui.fitter_tab import FitterTab
    src = inspect.getsource(FitterTab._action_apply_trim)
    assert "last_inversion" in src
    assert "last_bspline" in src


# ---------------------------------------------------------------------------
# GUI tests (require Tk)
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_subrange_apply_trims_active_data(tk_root, tmp_path):
    """Apply trims self.wavelengths/etc. to the requested λ window."""
    from se_ellipsometry.gui.fitter_tab import FitterTab

    tab = FitterTab(tk_root)
    csv = _make_synthetic_csv(tmp_path, n=1000, wl_min=240.0, wl_max=1700.0)
    _populate_tab_with_csv(tab, csv)
    n_orig = len(tab.wavelengths)
    assert n_orig == 1000

    # User types [400, 1200] into the Sub-range entries and clicks Apply.
    tab.wl_min_var.set(400.0)
    tab.wl_max_var.set(1200.0)
    tab._action_apply_trim()

    # Data is now within [400, 1200] nm only
    assert tab._trim_active is True
    assert tab.wavelengths.min() >= 400.0 - 1e-9
    assert tab.wavelengths.max() <= 1200.0 + 1e-9
    assert 0 < len(tab.wavelengths) < n_orig, \
        f"expected < {n_orig} points after trim, got {len(tab.wavelengths)}"
    # All four arrays stay aligned
    assert len(tab.wavelengths) == len(tab.aois) == \
        len(tab.psi_meas) == len(tab.delta_meas)
    # Original snapshot untouched
    assert len(tab._orig_wavelengths) == n_orig


@pytest.mark.gui
def test_subrange_reset_restores_full_dataset(tk_root, tmp_path):
    """Reset puts back every point from the original Load."""
    from se_ellipsometry.gui.fitter_tab import FitterTab

    tab = FitterTab(tk_root)
    csv = _make_synthetic_csv(tmp_path, n=800, wl_min=240.0, wl_max=1700.0)
    _populate_tab_with_csv(tab, csv)
    n_orig = len(tab.wavelengths)

    tab.wl_min_var.set(500.0)
    tab.wl_max_var.set(900.0)
    tab._action_apply_trim()
    assert tab._trim_active
    assert len(tab.wavelengths) < n_orig

    tab._action_reset_trim()
    assert tab._trim_active is False
    assert len(tab.wavelengths) == n_orig
    np.testing.assert_array_equal(
        tab.wavelengths, tab._orig_wavelengths,
        err_msg="Reset should restore the original wavelength array exactly",
    )
    np.testing.assert_array_equal(tab.psi_meas, tab._orig_psi_meas)
    np.testing.assert_array_equal(tab.delta_meas, tab._orig_delta_meas)
    np.testing.assert_array_equal(tab.aois, tab._orig_aois)


@pytest.mark.gui
def test_subrange_reset_button_disabled_until_active(tk_root, tmp_path):
    """The Reset button is disabled until a trim is actually applied.

    The trim Reset is identified by its attribute on the FitterTab
    instance (tab.trim_reset_btn) rather than by text matching alone --
    the Fit section above also has a 'Reset' button (resets oscillator
    params), so a generic search-by-text would be ambiguous.
    """
    from se_ellipsometry.gui.fitter_tab import FitterTab

    tab = FitterTab(tk_root)
    csv = _make_synthetic_csv(tmp_path, n=200)
    _populate_tab_with_csv(tab, csv)

    reset = tab.trim_reset_btn  # explicit attribute on tab
    # Trim not yet active -> Reset should be disabled.
    assert "disabled" in reset.state(), \
        f"Reset should be disabled before any trim; got {reset.state()!r}"

    tab.wl_min_var.set(400.0)
    tab.wl_max_var.set(1000.0)
    tab._action_apply_trim()
    # After Apply, Reset becomes enabled.
    assert "disabled" not in reset.state(), \
        f"Reset should be enabled after Apply; got {reset.state()!r}"

    tab._action_reset_trim()
    # After Reset, Reset is disabled again.
    assert "disabled" in reset.state(), \
        f"Reset should be disabled after Reset; got {reset.state()!r}"


@pytest.mark.gui
def test_subrange_apply_clears_stale_inversion_cache(tk_root, tmp_path):
    """Applying a trim drops tab.last_inversion etc. so subsequent tools
    re-compute on the trimmed grid instead of using stale data."""
    from se_ellipsometry.gui.fitter_tab import FitterTab

    tab = FitterTab(tk_root)
    csv = _make_synthetic_csv(tmp_path, n=500)
    _populate_tab_with_csv(tab, csv)

    # Pretend an analytic inversion ran earlier with the full grid
    tab.last_inversion = {"wavelength_nm": tab.wavelengths.copy()}
    tab.last_bspline = {"eps1": np.zeros_like(tab.wavelengths)}
    tab.last_eps_fit = {"chi2_red": 0.5}

    tab.wl_min_var.set(300.0)
    tab.wl_max_var.set(1500.0)
    tab._action_apply_trim()

    # All caches cleared
    assert tab.last_inversion is None
    assert tab.last_bspline is None
    assert tab.last_eps_fit is None


@pytest.mark.gui
def test_subrange_apply_rejects_too_few_points(tk_root, tmp_path, monkeypatch):
    """A range that keeps < 3 points is rejected (no NaN-fitted fits)."""
    from se_ellipsometry.gui import fitter_tab as ft_mod
    from se_ellipsometry.gui.fitter_tab import FitterTab

    # Suppress the modal messagebox that would otherwise block headless tests.
    monkeypatch.setattr(ft_mod.messagebox, "showwarning", lambda *a, **kw: None)

    tab = FitterTab(tk_root)
    csv = _make_synthetic_csv(tmp_path, n=100, wl_min=240.0, wl_max=1700.0)
    _populate_tab_with_csv(tab, csv)

    # Aim for a window that keeps zero points (well outside the data).
    # 240-1700 nm grid with 100 points has spacing ~14.8 nm, so a
    # 1-nm window is empty.
    tab.wl_min_var.set(1000.0)
    tab.wl_max_var.set(1000.5)
    tab._action_apply_trim()

    # Should NOT have applied
    assert tab._trim_active is False
    assert len(tab.wavelengths) == 100  # unchanged


@pytest.mark.gui
def test_subrange_apply_swaps_inverted_range(tk_root, tmp_path):
    """User enters min > max; we swap rather than error."""
    from se_ellipsometry.gui.fitter_tab import FitterTab

    tab = FitterTab(tk_root)
    csv = _make_synthetic_csv(tmp_path, n=300, wl_min=240.0, wl_max=1700.0)
    _populate_tab_with_csv(tab, csv)

    # Inverted: min=1500, max=500
    tab.wl_min_var.set(1500.0)
    tab.wl_max_var.set(500.0)
    tab._action_apply_trim()

    # Should still trim correctly to [500, 1500]
    assert tab._trim_active is True
    assert tab.wavelengths.min() >= 500.0 - 1e-9
    assert tab.wavelengths.max() <= 1500.0 + 1e-9
    # Entries should have been swapped for clarity
    assert tab.wl_min_var.get() == 500.0
    assert tab.wl_max_var.get() == 1500.0


@pytest.mark.gui
def test_subrange_apply_noop_when_range_covers_everything(tk_root, tmp_path):
    """Apply with min<wl.min, max>wl.max is a no-op (no trim active)."""
    from se_ellipsometry.gui.fitter_tab import FitterTab

    tab = FitterTab(tk_root)
    csv = _make_synthetic_csv(tmp_path, n=400, wl_min=400.0, wl_max=800.0)
    _populate_tab_with_csv(tab, csv)
    n_orig = len(tab.wavelengths)

    # Set range strictly outside (covers everything with margin).
    tab.wl_min_var.set(0.0)
    tab.wl_max_var.set(10000.0)
    tab._action_apply_trim()

    assert tab._trim_active is False
    assert len(tab.wavelengths) == n_orig
