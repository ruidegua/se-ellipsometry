"""Tests for the B-spline inversion GUI integration (v0.2.1).

Coverage:
  - Source-inspection tests (no Tk):
      * Tools section has a B-spline button
      * FitterTab has `_action_bspline_inversion`
      * fitter_tools exposes `show_bspline_dialog`
      * Dialog references the backend `fit_bspline_epsilon`
  - GUI smoke test (with Tk root):
      * Build a FitterTab, populate synthetic Lorentz-substrate data,
        open the dialog, click Run, assert `tab.last_bspline` populated
        with sane RMSE on the inverted ε(ω).
      * Assert export buttons are enabled after a successful run.
      * Assert handoff button populates `tab.last_inversion`.

The GUI test runs synchronously (no threading) — bspline fit on ~60
wavelengths typically completes in < 1 s on a modern CPU.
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


def _make_synthetic_csv(tmp_dir: Path) -> Path:
    """Write a bare-substrate Lorentz CSV (60 wavelengths, noisy)."""
    from se_ellipsometry.io.csv_io import write_se_csv
    from se_ellipsometry.optics.se_bspline import forward_psi_delta_from_eps

    omega_eV = np.linspace(1.5, 4.5, 60)
    wl_nm = 1240.0 / omega_eV
    eps_inf = 1.5
    Am, Br, En = 8.0, 0.4, 3.0
    eps = eps_inf + Am * Br * omega_eV / (
        En ** 2 - omega_eV ** 2 - 1j * Br * omega_eV
    )
    eps1 = eps.real
    eps2 = eps.imag
    aoi = 70.0
    psi, delta = forward_psi_delta_from_eps(eps1, eps2, aoi)
    rng = np.random.default_rng(42)
    psi += rng.normal(0, 0.02, psi.shape)
    delta += rng.normal(0, 0.05, delta.shape)
    path = tmp_dir / "synth_lorentz.csv"
    write_se_csv(
        path,
        wavelength_nm=wl_nm,
        aoi_deg=np.full_like(wl_nm, aoi),
        psi_deg=psi,
        delta_deg=delta,
    )
    return path


def _populate_tab_with_csv(tab, csv_path) -> None:
    """Set tab data attributes directly (bypass the file dialog)."""
    from se_ellipsometry.io.csv_io import read_se_csv
    df = read_se_csv(csv_path)
    tab.wavelengths = df["wavelength_nm"].to_numpy()
    tab.aois = df["aoi_deg"].to_numpy()
    tab.psi_meas = df["psi_deg"].to_numpy()
    tab.delta_meas = df["delta_deg"].to_numpy()
    tab.wl = tab.wavelengths
    tab.data_file = str(csv_path)
    tab.aoi = float(np.median(tab.aois))


def _find_button_with_text(parent, needle):
    """Depth-first search for a ttk.Button whose `text` contains needle."""
    stack = [parent]
    while stack:
        w = stack.pop()
        try:
            if w.winfo_class() in ("TButton", "Button"):
                t = w.cget("text") or ""
                if needle in t:
                    return w
        except Exception:
            pass
        stack.extend(w.winfo_children())
    return None


# ---------------------------------------------------------------------------
# Source-inspection tests (no Tk)
# ---------------------------------------------------------------------------


def test_fitter_tab_has_bspline_action_method():
    """FitterTab exposes `_action_bspline_inversion`."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    assert hasattr(FitterTab, "_action_bspline_inversion")


def test_fitter_tools_exposes_bspline_dialog():
    """`show_bspline_dialog` is importable from fitter_tools."""
    from se_ellipsometry.gui import fitter_tools
    assert hasattr(fitter_tools, "show_bspline_dialog")
    assert "show_bspline_dialog" in fitter_tools.__all__


def test_fitter_tools_module_doc_lists_bspline():
    """fitter_tools docstring mentions the new bspline dialog."""
    from se_ellipsometry.gui import fitter_tools
    doc = (fitter_tools.__doc__ or "")
    assert "show_bspline_dialog" in doc


def test_tools_section_has_bspline_button():
    """The [0 Tools] section renders a B-spline button."""
    src = Path(
        r"D:\xiaorui_macOS\scripts\se-ellipsometry\src\se_ellipsometry\gui\fitter_tab.py"
    ).read_text(encoding="utf-8")
    assert "B-spline inversion (bare substrate)" in src


def test_show_bspline_dialog_calls_backend():
    """show_bspline_dialog references fit_bspline_epsilon from the backend."""
    import inspect

    from se_ellipsometry.gui import fitter_tools
    src = inspect.getsource(fitter_tools.show_bspline_dialog)
    assert "fit_bspline_epsilon" in src
    assert "wavelength_nm_to_energy_eV" in src


def test_show_bspline_dialog_has_expected_knobs():
    """Dialog exposes all CLI-equivalent knobs as Tk vars."""
    import inspect

    from se_ellipsometry.gui import fitter_tools
    src = inspect.getsource(fitter_tools.show_bspline_dialog)
    for knob in (
        "n_knots_var",
        "degree_var",
        "kk_weight_var",
        "max_nfev_var",
        "eps_inf_var",
        "seed_var",
        "verbose_var",
    ):
        assert knob in src, f"missing knob {knob}"


def test_show_bspline_dialog_has_export_and_handoff():
    """Dialog wires up CSV / JSON export + handoff to eps-fit dialog."""
    import inspect

    from se_ellipsometry.gui import fitter_tools
    src = inspect.getsource(fitter_tools.show_bspline_dialog)
    for s in (
        "_do_export_csv",
        "_do_export_json",
        "_do_handoff",
        "show_fit_epsilon_dialog",
        "tab.last_inversion",
        "tab.last_bspline",
    ):
        assert s in src, f"missing wiring for {s}"


def test_fitter_tab_action_calls_bspline_dialog():
    """`_action_bspline_inversion` imports + opens show_bspline_dialog."""
    src = Path(
        r"D:\xiaorui_macOS\scripts\se-ellipsometry\src\se_ellipsometry\gui\fitter_tab.py"
    ).read_text(encoding="utf-8")
    assert "def _action_bspline_inversion(self) -> None:" in src
    # The method does a lazy import inside the body.
    assert "show_bspline_dialog" in src


# ---------------------------------------------------------------------------
# GUI smoke tests (require Tk)
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_bspline_dialog_opens_cleanly(tk_root, tmp_path):
    """Dialog opens, builds all widgets, Run button exists."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui.fitter_tools import show_bspline_dialog

    tab = FitterTab(tk_root)
    csv_path = _make_synthetic_csv(tmp_path)
    _populate_tab_with_csv(tab, csv_path)
    assert tab.psi_meas is not None

    show_bspline_dialog(tab)

    # The dialog is a Toplevel child of the test root.
    children = tk_root.winfo_children()
    assert children, "show_bspline_dialog should create a Toplevel"
    dialog = children[-1]

    run_btn = _find_button_with_text(dialog, "Run B-spline fit")
    assert run_btn is not None, "Run button not found in dialog"
    csv_btn = _find_button_with_text(dialog, "Export CSV")
    json_btn = _find_button_with_text(dialog, "Export JSON")
    # Pre-fit: export + handoff buttons exist but are disabled.
    assert csv_btn is not None and json_btn is not None


@pytest.mark.gui
def test_bspline_dialog_run_populates_last_bspline(tk_root, tmp_path):
    """Clicking Run fits and caches `tab.last_bspline`."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui.fitter_tools import show_bspline_dialog

    tab = FitterTab(tk_root)
    csv_path = _make_synthetic_csv(tmp_path)
    _populate_tab_with_csv(tab, csv_path)

    show_bspline_dialog(tab)
    dialog = tk_root.winfo_children()[-1]
    run_btn = _find_button_with_text(dialog, "Run B-spline fit")
    assert run_btn is not None, "Run button not found"
    run_btn.invoke()  # synchronous call to _do_run

    assert hasattr(tab, "last_bspline"), "tab.last_bspline missing"
    bs = tab.last_bspline
    assert bs["success"], f"Fit did not succeed: chi2_red={bs['chi2_red']:.3e}"
    # Sanity: RMSE should be finite and in the same ballpark as the noise
    # level we injected (loose thresholds; numerical-fit quality is
    # covered by tests/test_bspline.py at the backend level).
    assert np.isfinite(bs["rmse_psi"]), "RMSE ψ must be finite"
    assert np.isfinite(bs["rmse_delta"]), "RMSE Δ must be finite"
    assert bs["rmse_psi"] < 2.0, f"RMSE psi too large: {bs['rmse_psi']}"
    assert bs["rmse_delta"] < 5.0, f"RMSE delta too large: {bs['rmse_delta']}"
    assert bs["eps1"].shape == (60,)
    assert bs["eps2"].shape == (60,)
    # ε2 should be positive (passive medium, exp reparameterization).
    assert np.all(bs["eps2"] > 0), "ε2 should be strictly positive"


@pytest.mark.gui
def test_bspline_dialog_run_enables_export_buttons(tk_root, tmp_path):
    """After Run, Export CSV / Export JSON / Handoff buttons are enabled."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui.fitter_tools import show_bspline_dialog

    tab = FitterTab(tk_root)
    csv_path = _make_synthetic_csv(tmp_path)
    _populate_tab_with_csv(tab, csv_path)

    show_bspline_dialog(tab)
    dialog = tk_root.winfo_children()[-1]
    run_btn = _find_button_with_text(dialog, "Run B-spline fit")
    assert run_btn is not None
    run_btn.invoke()

    csv_btn = _find_button_with_text(dialog, "Export CSV")
    json_btn = _find_button_with_text(dialog, "Export JSON")
    handoff_btn = _find_button_with_text(dialog, "Fit parametric to inverted")
    for btn, name in (
        (csv_btn, "CSV"),
        (json_btn, "JSON"),
        (handoff_btn, "handoff"),
    ):
        assert btn is not None, f"{name} button missing after Run"
        assert btn.cget("state") != "disabled", (
            f"{name} button should be enabled after successful fit"
        )


@pytest.mark.gui
def test_bspline_dialog_handoff_populates_last_inversion(tk_root, tmp_path):
    """Handoff button populates `tab.last_inversion` for show_fit_epsilon_dialog."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui.fitter_tools import show_bspline_dialog

    tab = FitterTab(tk_root)
    csv_path = _make_synthetic_csv(tmp_path)
    _populate_tab_with_csv(tab, csv_path)

    show_bspline_dialog(tab)
    dialog = tk_root.winfo_children()[-1]
    run_btn = _find_button_with_text(dialog, "Run B-spline fit")
    run_btn.invoke()

    handoff_btn = _find_button_with_text(dialog, "Fit parametric to inverted")
    assert handoff_btn is not None
    handoff_btn.invoke()

    # After handoff, tab.last_inversion should be populated in the format
    # that show_fit_epsilon_dialog understands.
    assert hasattr(tab, "last_inversion")
    inv = tab.last_inversion
    assert "wavelength_nm" in inv
    assert "eps1" in inv
    assert "eps2" in inv
    assert inv["source"] == "bspline"
    assert inv["eps1"].shape == (60,)
    assert inv["eps2"].shape == (60,)
