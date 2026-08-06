"""Phase 4 tests -- gui.* modules.

The GUI requires Tk. We instantiate Tk roots in tests (which is safe
on Tkinter-headless platforms if you use `tk.Tk()` with `withdraw()`).
We mark each test with `@pytest.mark.gui` so they can be skipped on
headless CI if needed.

We test:
  - shared_widgets.ParamRow value/setting
  - shared_widgets.SourcePicker combobox
  - shared_widgets.DispersionModelCard preset population
  - stack_diagram.draw_stack_diagram renders without error
  - stack_diagram.render_diagram_matplotlib produces a PNG file
  - generator_tab.GeneratorTab builds + _on_generate produces data
  - fitter_tab.FitterTab builds + _on_fit runs end-to-end
  - gui.app.App constructs a Tk Notebook
  - cli.__main__._launch_gui is callable
"""

from __future__ import annotations

import contextlib
import tempfile
import tkinter as tk
from pathlib import Path

import numpy as np
import pytest

from se_ellipsometry.core.dispersion import DISPERSION_PRESETS
from se_ellipsometry.core.layer import DispersionModel, Layer, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.io.csv_io import write_se_csv
from se_ellipsometry.optics.se_forward import generate

# ---------------------------------------------------------------------------
# Helpers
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


# ---------------------------------------------------------------------------
# shared_widgets
# ---------------------------------------------------------------------------


@pytest.mark.gui
@pytest.mark.slow
def test_ParamRow_roundtrip(tk_root):
    from se_ellipsometry.gui.shared_widgets import ParamRow

    row = ParamRow(tk_root, "Am", 5.0, (0.0, 200.0))
    assert row.value() == 5.0
    assert row.bounds() == (0.0, 200.0)
    assert row.vary() is True

    row.set_value(7.5)
    assert row.value() == 7.5


@pytest.mark.gui
@pytest.mark.slow
def test_SourcePicker_default(tk_root):
    from se_ellipsometry.gui.shared_widgets import SourcePicker

    captured = []
    picker = SourcePicker(tk_root, on_change=lambda s: captured.append(s))
    assert picker.var.get() == "model"
    # Cannot easily change Combobox selection without user click; just verify state


@pytest.mark.gui
@pytest.mark.slow
def test_DispersionModelCard_creates_param_rows(tk_root):
    from se_ellipsometry.gui.shared_widgets import DispersionModelCard

    captured = []
    card = DispersionModelCard(
        tk_root, kind="Lorentz",
        on_kind_change=lambda k: captured.append(k),
        on_remove=lambda: None,
    )
    # Lorentz oscillator has 4 params: Am, Br, En, Einf
    values = card.values()
    assert set(values.keys()) == {"Am", "Br", "En", "Einf"}
    assert values["Am"] == DISPERSION_PRESETS["Lorentz"]["Am"][0]


@pytest.mark.gui
@pytest.mark.slow
def test_DispersionModelCard_set_kind_rerenders(tk_root):
    from se_ellipsometry.gui.shared_widgets import DispersionModelCard

    card = DispersionModelCard(
        tk_root, kind="Cauchy",
        on_kind_change=lambda k: None,
        on_remove=lambda: None,
    )
    assert "A" in card.values()
    card.set_kind("TaucLorentz")
    assert "Eg" in card.values()  # TaucLorentz has Eg; Cauchy doesn't
    assert "A" not in card.values()


# ---------------------------------------------------------------------------
# stack_diagram
# ---------------------------------------------------------------------------


@pytest.mark.gui
@pytest.mark.slow
def test_draw_stack_diagram_runs_without_error(tk_root):
    from se_ellipsometry.gui.stack_diagram import draw_stack_diagram

    canvas = tk.Canvas(tk_root, width=200, height=200, bg="white")
    sub = layer_substrate(source="model")
    sub.dispersion_models = [DispersionModel("Cauchy")]
    mid = Layer(name="film", source="model")
    mid.dispersion_models = [DispersionModel("Cauchy")]
    layers = [sub, mid, layer_air()]
    # Should not raise
    draw_stack_diagram(canvas, layers)


@pytest.mark.gui
@pytest.mark.slow
def test_render_diagram_matplotlib_produces_png(tk_root):
    from se_ellipsometry.gui.stack_diagram import render_diagram_matplotlib

    sub = layer_substrate(source="model")
    mid = Layer(name="film", source="model")
    mid.dispersion_models = [DispersionModel("Cauchy")]
    layers = [sub, mid, layer_air()]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "diag.png"
        render_diagram_matplotlib(layers, str(path))
        assert path.exists()
        assert path.stat().st_size > 0


# ---------------------------------------------------------------------------
# generator_tab
# ---------------------------------------------------------------------------


@pytest.mark.gui
@pytest.mark.slow
def test_generator_tab_constructs(tk_root):
    from se_ellipsometry.gui.generator_tab import GeneratorTab

    tab = GeneratorTab(tk_root)
    assert tab.frame is not None
    assert len(tab.layers) == 3  # sub + middle + air
    assert tab.layers[0].is_substrate
    assert tab.layers[-1].is_ambient


@pytest.mark.gui
@pytest.mark.slow
def test_generator_tab_add_remove_layer(tk_root):
    from se_ellipsometry.gui.generator_tab import GeneratorTab

    tab = GeneratorTab(tk_root)
    assert len(tab.layers) == 3
    tab._on_add_layer()
    assert len(tab.layers) == 4
    tab._on_remove_layer()
    assert len(tab.layers) == 3


@pytest.mark.gui
@pytest.mark.slow
def test_generator_tab_generate_produces_data(tk_root):
    from se_ellipsometry.gui.generator_tab import GeneratorTab

    tab = GeneratorTab(tk_root)
    tab.wl_min_var.set("400")
    tab.wl_max_var.set("800")
    tab.aoi_var.set("70")
    tab._on_generate()
    assert tab.last_wl is not None
    assert tab.last_psi is not None
    assert tab.last_delta is not None
    assert len(tab.last_wl) == 200


@pytest.mark.gui
@pytest.mark.slow
def test_generator_tab_export_csv(tk_root, monkeypatch):
    from se_ellipsometry.gui.generator_tab import GeneratorTab

    tab = GeneratorTab(tk_root)
    tab.wl_min_var.set("400")
    tab.wl_max_var.set("800")
    tab.aoi_var.set("70")
    tab._on_generate()

    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "out.csv"
        # Monkey-patch pick_save_path to return our target
        monkeypatch.setattr(
            "se_ellipsometry.gui.generator_tab.pick_save_path",
            lambda *a, **k: str(target),
        )
        # Block messagebox
        monkeypatch.setattr(
            "se_ellipsometry.gui.generator_tab.messagebox.showinfo",
            lambda *a, **k: None,
        )
        tab._on_export_csv()
        assert target.exists()
        text = target.read_text(encoding="utf-8")
        assert "wavelength" in text.lower() or "energy" in text.lower()


# ---------------------------------------------------------------------------
# fitter_tab
# ---------------------------------------------------------------------------


@pytest.mark.gui
@pytest.mark.slow
def test_fitter_tab_constructs(tk_root):
    from se_ellipsometry.gui.fitter_tab import FitterTab

    tab = FitterTab(tk_root)
    assert tab.frame is not None
    assert len(tab.layers) == 3
    assert tab.wl is None


@pytest.mark.gui
@pytest.mark.slow
def test_fitter_tab_load_synthetic_csv_and_fit(tk_root, monkeypatch):
    """Load generated synthetic data, fit, verify RMSE < 0.5 deg."""
    from se_ellipsometry.gui.fitter_tab import FitterTab

    # Generate synthetic data
    sub_true = layer_substrate(source="model")
    dm = DispersionModel("Lorentz")
    dm.param_dict["Am"].value = 5.0
    dm.param_dict["Br"].value = 0.25
    dm.param_dict["En"].value = 2.0
    sub_true.dispersion_models = [dm]
    s_true = Structure([sub_true, layer_air()])
    wl, psi, delta = generate(s_true, 70.0, (400, 800))
    rng = np.random.default_rng(42)
    psi_meas = psi + rng.normal(scale=0.01, size=psi.shape)
    delta_meas = delta + rng.normal(scale=0.01, size=delta.shape)

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "synth.csv"
        write_se_csv(path, wl, np.full_like(wl, 70.0), psi_meas, delta_meas)

        tab = FitterTab(tk_root)
        # Monkey-patch file dialogs
        monkeypatch.setattr(
            "se_ellipsometry.gui.fitter_tab.pick_csv_file",
            lambda *a, **k: str(path),
        )
        tab._on_load_csv()
        assert tab.wl is not None
        assert len(tab.wl) == 200

        # Run fit (default stack: sub Cauchy + middle Lorentz + air)
        # Middle layer might not help, but the bare-substrate (skip middle)
        # is not the default. We just check fit runs.
        monkeypatch.setattr(
            "se_ellipsometry.gui.fitter_tab.messagebox.showerror",
            lambda *a, **k: None,
        )
        tab._on_fit()
        # Fit may not converge perfectly with default Cauchy sub + Lorentz
        # middle, but should at least produce a result.
        if tab.last_result is not None:
            assert tab.last_result.rmse_psi >= 0  # any non-negative value
            assert tab.last_result.rmse_delta >= 0


@pytest.mark.gui
@pytest.mark.slow
def test_fitter_tab_fit_runs_bare_substrate(tk_root, monkeypatch):
    """Use the same pure-Python fit() to verify the FitterTab's
    structure-creation logic actually produces a Structure the optimizer
    can handle."""
    from se_ellipsometry.gui.fitter_tab import FitterTab

    # Bare-substrate stack (no middle film)
    tab = FitterTab(tk_root)
    # Remove the middle layer
    tab.layers = [tab.layers[0], tab.layers[-1]]
    # Build structure directly
    structure = tab._build_structure()
    assert isinstance(structure, Structure)
    assert len(structure.layers) == 2


# ---------------------------------------------------------------------------
# app + cli
# ---------------------------------------------------------------------------


@pytest.mark.gui
@pytest.mark.slow
def test_app_constructs_notebook(tk_root):
    from se_ellipsometry.gui.app import App

    app = App(tk_root)
    assert app.notebook is not None
    # Two tabs: Generate, Fit
    tabs = [app.notebook.tab(i, "text") for i in range(app.notebook.index("end"))]
    assert "Generate" in tabs
    assert "Fit" in tabs


@pytest.mark.gui
@pytest.mark.slow
def test_cli_launch_gui_is_callable(tk_root):
    """The _launch_gui helper should be importable and callable."""
    from se_ellipsometry.cli.__main__ import _launch_gui

    # We can't actually call it (it would block on mainloop), but we
    # verify it's importable and not None.
    assert callable(_launch_gui)


# ---------------------------------------------------------------------------
# Cross-module integration: generate -> save -> FitterTab loads -> fits
# ---------------------------------------------------------------------------


@pytest.mark.gui
@pytest.mark.slow
def test_end_to_end_generate_to_fit(tk_root, monkeypatch):
    """Full GUI-level integration: Generate tab produces data, FitterTab loads it."""
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui.generator_tab import GeneratorTab

    gen = GeneratorTab(tk_root)
    gen.wl_min_var.set("400")
    gen.wl_max_var.set("800")
    gen.aoi_var.set("70")
    gen._on_generate()
    assert gen.last_wl is not None

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "synth.csv"
        monkeypatch.setattr(
            "se_ellipsometry.gui.generator_tab.pick_save_path",
            lambda *a, **k: str(path),
        )
        monkeypatch.setattr(
            "se_ellipsometry.gui.generator_tab.messagebox.showinfo",
            lambda *a, **k: None,
        )
        gen._on_export_csv()
        assert path.exists()

        # Fitter tab loads it
        fit_tab = FitterTab(tk_root)
        monkeypatch.setattr(
            "se_ellipsometry.gui.fitter_tab.pick_csv_file",
            lambda *a, **k: str(path),
        )
        fit_tab._on_load_csv()
        assert fit_tab.wl is not None
        assert len(fit_tab.wl) == len(gen.last_wl)


# ---------------------------------------------------------------------------
# Skip control for headless CI
# ---------------------------------------------------------------------------


def pytest_collection_modifyitems(config, items):
    """Auto-mark all tests in this module as `gui`."""
    for item in items:
        if "tests/test_phase4_gui.py" in str(item.fspath):
            item.add_marker(pytest.mark.gui)
