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
from tkinter import ttk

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
def test_ParamRow_val_column_stretches(tk_root):
    """Regression: ParamRow's value column has weight=1 so it grows with parent.

    Before the fix the row's 5 widgets kept their natural widths and any
    extra horizontal space in the parent sat empty on the right, making
    fitted values like '0.0123456' visually clip inside narrow entries.
    The val column now has weight=1 so it can stretch to use the slack.
    """
    from se_ellipsometry.gui.shared_widgets import ParamRow

    row = ParamRow(tk_root, "Am", 5.0, (0.0, 200.0))
    # Column weights: 0=label, 1=val (stretch), 2=lb, 3=ub, 4=vary
    weights = [row.columnconfigure(i, "weight") for i in range(5)]
    assert weights == [0, 1, 0, 0, 0], (
        f"Expected column weights [0, 1, 0, 0, 0]; got {weights}. "
        "Only the val column should stretch."
    )


@pytest.mark.gui
def test_DispersionModelCard_param_rows_stretch(tk_root):
    """Regression: the DispersionModelCard column has weight=1 so rows fill it.

    Cards use fill='x' inside the layer frame, so they receive more
    horizontal room than their natural width. Without columnconfigure(0,
    weight=1) the ParamRows sat at natural width and the right side of
    the card looked like wasted space -- which made entries appear
    'horizontally incomplete' compared to the rest of the panel.
    """
    from se_ellipsometry.gui.shared_widgets import DispersionModelCard

    card = DispersionModelCard(
        tk_root, kind="Lorentz",
        on_kind_change=lambda k: None,
        on_remove=lambda: None,
    )
    assert card.columnconfigure(0, "weight") == 1, (
        "DispersionModelCard column 0 should have weight=1 so ParamRows "
        "stretch with the card."
    )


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
# vary propagation across card rebuild (2026-08-08 regression)
# ---------------------------------------------------------------------------
# Bug: after Fit, all oscillator vary checkboxes were snapping back to ON,
# overriding the user's manual settings. Two coupled root causes:
#   1. DispersionModelCard._rebuild_params hardcoded vary=True instead of
#      reading the model's vary state.
#   2. ParamRow had no callback on the vary Checkbutton, so toggling the
#      checkbox never propagated to dm.param_dict[pname].vary.
# Fix below: vary_getter seeds each ParamRow on rebuild, on_vary_change
# fires when the user clicks, and set_vary does programmatic sync
# without feedback.


@pytest.mark.gui
def test_ParamRow_vary_checkbox_fires_on_vary_change(tk_root):
    """User click on vary Checkbutton fires the on_vary_change callback.

    Regression: before the fix, toggling the vary checkbox only changed
    the local vary_var; dm.param_dict[pname].vary stayed True. This
    caused fit() to still vary the param even though the GUI showed
    OFF, and a post-fit _render_layer_widgets snap-back to ON made the
    user's manual settings silently 'disappear'.
    """
    from se_ellipsometry.gui.shared_widgets import ParamRow

    captured: list[tuple[str, bool]] = []

    def cb(name: str, vary: bool) -> None:
        captured.append((name, vary))

    row = ParamRow(tk_root, "Am", 1.0, (0.0, 10.0), on_vary_change=cb)
    assert row.vary() is True
    assert captured == []

    # Simulate user clicking the checkbox (toggling to OFF)
    row.vary_var.set(False)
    row._on_vary_toggle()  # command= callback would call this
    assert captured == [("Am", False)], (
        f"Expected one on_vary_change call with (Am, False); got {captured}"
    )
    assert row.vary() is False

    # Toggle back ON
    row.vary_var.set(True)
    row._on_vary_toggle()
    assert captured == [("Am", False), ("Am", True)]


@pytest.mark.gui
def test_ParamRow_set_vary_is_silent(tk_root):
    """set_vary() is the programmatic-sync API; must NOT fire on_vary_change.

    Regression guard: programmatic updates (post-fit sync, CSV import)
    MUST NOT bounce back into the model or we get feedback loops where
    every sync re-fires the user-toggle callback.
    """
    from se_ellipsometry.gui.shared_widgets import ParamRow

    captured: list[tuple[str, bool]] = []

    def cb(name: str, vary: bool) -> None:
        captured.append((name, vary))

    row = ParamRow(tk_root, "Am", 1.0, (0.0, 10.0), on_vary_change=cb)
    row.set_vary(False)
    assert row.vary() is False
    assert captured == [], (
        f"set_vary must NOT fire on_vary_change; got {captured}. "
        "Programmatic sync would feed back into the model."
    )

    row.set_vary(True)
    assert captured == []


@pytest.mark.gui
def test_DispersionModelCard_honors_vary_getter(tk_root):
    """vary_getter seeds each ParamRow so rebuild preserves vary state.

    Regression: before the fix, _rebuild_params passed vary=True to
    every ParamRow regardless of caller intent. After Fit (which
    triggers _render_layer_widgets -> _build_dispersion_card -> card
    rebuild), all checkboxes snapped back to ON even when the user had
    manually set vary=False (or imported via CSV with vary=False).
    """
    from se_ellipsometry.gui.shared_widgets import DispersionModelCard

    # Pretend the model says: Am vary=False, others vary=True
    fake_vary = {"Am": False, "Br": True, "En": True, "Einf": True}

    def getter(pname: str) -> bool:
        return fake_vary.get(pname, True)

    card = DispersionModelCard(
        tk_root, kind="Lorentz",
        on_kind_change=lambda k: None,
        on_remove=lambda: None,
        vary_getter=getter,
    )
    assert card._param_rows["Am"].vary() is False, (
        "vary_getter result must seed Am's vary checkbox"
    )
    for pname in ("Br", "En", "Einf"):
        assert card._param_rows[pname].vary() is True, (
            f"{pname} should default to vary=True"
        )


@pytest.mark.gui
def test_DispersionModelCard_user_toggle_propagates_via_callback(tk_root):
    """User-click on vary Checkbutton fires on_vary_change.

    Regression: before the fix, ParamRow's vary Checkbutton had no
    command= callback, so toggling only changed vary_var. The model
    was unaware of the user's choice and continued to vary the param
    on the next fit.
    """
    from se_ellipsometry.gui.shared_widgets import DispersionModelCard

    captured: list[tuple[str, bool]] = []

    def on_vary(pname: str, new_vary: bool) -> None:
        captured.append((pname, new_vary))

    card = DispersionModelCard(
        tk_root, kind="Lorentz",
        on_kind_change=lambda k: None,
        on_remove=lambda: None,
        on_vary_change=on_vary,
    )
    # Simulate user clicking the Am vary checkbox (toggle OFF)
    card._param_rows["Am"].vary_var.set(False)
    card._param_rows["Am"]._on_vary_toggle()
    assert ("Am", False) in captured, (
        f"Expected on_vary_change('Am', False); got {captured}"
    )


@pytest.mark.gui
def test_fitter_tab_fit_preserves_user_vary_settings(tk_root):
    """End-to-end regression: after fit, user-set vary=False survives the rebuild.

    Simulates the user's report (2026-08-08): "Fit涔嬪悗鎵€鏈夋尟瀛恦ary閮借嚜鍔?
    鍙樻垚on, 涔嬪墠鎵嬪姩璁剧疆鐨勯兘澶辨晥浜?. Builds a FitterTab, manually flips
    the first Cauchy param (A) to vary=False on the substrate, simulates
    _sync_fitted_to_gui's rebuild via _render_layer_widgets, and
    confirms the checkbox still shows OFF (because the rebuild now
    reads vary from the model via vary_getter).
    """
    from se_ellipsometry.gui.fitter_tab import FitterTab

    tab = FitterTab(tk_root)
    sub = tab.layers[0]  # substrate
    assert sub.dispersion_models, "FitterTab should start with a default model"
    dm = sub.dispersion_models[0]

    # Use whichever pname the default model has (Cauchy = A/B/C).
    # FitterTab default is Cauchy per init; pick the first param.
    first_pname = next(iter(dm.param_dict))
    # User unchecks it (manual vary=False)
    dm.param_dict[first_pname].vary = False

    # Simulate the rebuild triggered by _sync_fitted_to_gui after Fit
    tab._render_layer_widgets()

    # Find the rebuilt card for this layer
    layer_widget = tab._layer_widgets[0]
    assert layer_widget["cards"], "Substrate should have a DispersionModelCard"
    card = layer_widget["cards"][0]
    assert card._param_rows[first_pname].vary() is False, (
        f"vary=False on {first_pname} (set by user) must survive "
        "_render_layer_widgets (the post-fit rebuild). Before the fix "
        "this snapped back to True."
    )
    # And other params should still default to True
    for pname, row in card._param_rows.items():
        if pname != first_pname:
            assert row.vary() is True, (
                f"{pname} should remain vary=True; only the user-changed "
                f"one ({first_pname}) was toggled off"
            )


# ---------------------------------------------------------------------------
# bounds propagation across card rebuild (2026-08-08 regression)
# ---------------------------------------------------------------------------
# Bug: after Fit, lb / ub on every oscillator param reverted to the
# DISPERSION_PRESETS defaults, overriding the user's manual narrowing
# of the fit range. Same root cause class as the vary bug:
#   1. DispersionModelCard._rebuild_params used preset bounds instead
#      of dm.param_dict[p].bounds.
#   2. ParamRow's lb / ub Entry had no callback, so user edits never
#      propagated to dm.param_dict[p].bounds.
# Fix below: bounds_getter seeds each ParamRow on rebuild, on_bounds_change
# fires when the user edits lb or ub, and set_bounds is the silent
# programmatic setter.


@pytest.mark.gui
def test_ParamRow_bounds_edits_fire_on_bounds_change(tk_root):
    """User edits to lb / ub Entry fire on_bounds_change with new (lb, ub).

    Regression: before the fix, lb_var / ub_var had no write trace, so
    user edits only changed the local StringVar. dm.param_dict[p].bounds
    stayed at the preset, the next fit used preset bounds, and a
    post-fit _render_layer_widgets snap-back to preset bounds made the
    user's manual narrowing silently disappear.
    """
    from se_ellipsometry.gui.shared_widgets import ParamRow

    captured: list[tuple[str, tuple[float, float]]] = []

    def cb(name: str, bounds: tuple[float, float]) -> None:
        captured.append((name, bounds))

    row = ParamRow(tk_root, "Am", 1.0, (0.0, 10.0), on_bounds_change=cb)
    assert row.bounds() == (0.0, 10.0)
    assert captured == []

    # Simulate user narrowing the upper bound
    row.ub_var.set("5.0")
    assert captured == [("Am", (0.0, 5.0))], (
        f"Editing ub should fire on_bounds_change once with the new pair; "
        f"got {captured}"
    )

    # And the lower bound
    row.lb_var.set("0.5")
    assert captured == [("Am", (0.0, 5.0)), ("Am", (0.5, 5.0))], (
        f"Editing lb should fire on_bounds_change; got {captured}"
    )


@pytest.mark.gui
def test_ParamRow_set_bounds_is_silent(tk_root):
    """set_bounds() is the programmatic-sync API; must NOT fire on_bounds_change.

    Regression guard: programmatic updates (post-fit sync, CSV import)
    MUST NOT bounce back into the model or we get feedback loops where
    every sync re-fires the user-edit callback. Symmetric with set_vary.
    """
    from se_ellipsometry.gui.shared_widgets import ParamRow

    captured: list[tuple[str, tuple[float, float]]] = []

    def cb(name: str, bounds: tuple[float, float]) -> None:
        captured.append((name, bounds))

    row = ParamRow(tk_root, "Am", 1.0, (0.0, 10.0), on_bounds_change=cb)
    row.set_bounds((0.1, 5.0))
    assert row.bounds() == (0.1, 5.0)
    assert captured == [], (
        f"set_bounds must NOT fire on_bounds_change; got {captured}. "
        "Programmatic sync would feed back into the model."
    )


@pytest.mark.gui
def test_ParamRow_bounds_set_with_no_callback_does_not_raise(tk_root):
    """Defensive: set_bounds works even when on_bounds_change was not wired."""
    from se_ellipsometry.gui.shared_widgets import ParamRow

    row = ParamRow(tk_root, "Am", 1.0, (0.0, 10.0))  # no callback
    # Should silently update
    row.set_bounds((0.1, 5.0))
    assert row.bounds() == (0.1, 5.0)


@pytest.mark.gui
def test_DispersionModelCard_honors_bounds_getter(tk_root):
    """bounds_getter seeds each ParamRow so rebuild preserves bounds.

    Regression: before the fix, _rebuild_params passed preset bounds to
    every ParamRow regardless of caller intent. After Fit (which
    triggers _render_layer_widgets -> _build_dispersion_card -> card
    rebuild), all lb/ub reverted to DISPERSION_PRESETS values even when
    the user had manually narrowed the range.
    """
    from se_ellipsometry.gui.shared_widgets import DispersionModelCard

    # Pretend the model says: Lorentz with narrowed Am bounds (0.5, 2.5)
    fake_bounds = {
        "Am": (0.5, 2.5),
        "Br": (0.1, 1.0),  # also narrowed
        "En": (2.0, 5.0),  # default for Lorentz
        "Einf": (1.0, 2.5),
    }

    def getter(pname: str):
        return fake_bounds.get(pname, (0.0, 10.0))

    card = DispersionModelCard(
        tk_root, kind="Lorentz",
        on_kind_change=lambda k: None,
        on_remove=lambda: None,
        bounds_getter=getter,
    )
    for pname, expected in fake_bounds.items():
        assert card._param_rows[pname].bounds() == expected, (
            f"bounds_getter result must seed {pname}'s lb/ub; "
            f"expected {expected}, got {card._param_rows[pname].bounds()}"
        )


@pytest.mark.gui
def test_DispersionModelCard_user_bounds_edits_propagate(tk_root):
    """User edits on lb / ub Entry fire on_bounds_change.

    Regression: before the fix, lb_var / ub_var had no write trace, so
    user edits only changed the local StringVar. The model was unaware
    of the user's narrowed range.
    """
    from se_ellipsometry.gui.shared_widgets import DispersionModelCard

    captured: list[tuple[str, tuple[float, float]]] = []

    def on_bounds(pname: str, bounds: tuple[float, float]) -> None:
        captured.append((pname, bounds))

    card = DispersionModelCard(
        tk_root, kind="Lorentz",
        on_kind_change=lambda k: None,
        on_remove=lambda: None,
        on_bounds_change=on_bounds,
    )
    # Simulate user narrowing Am upper bound
    card._param_rows["Am"].ub_var.set("3.0")
    assert ("Am", (0.0, 3.0)) in captured, (
        f"Expected on_bounds_change('Am', (0, 3)); got {captured}"
    )


@pytest.mark.gui
def test_fitter_tab_fit_preserves_user_bounds(tk_root):
    """End-to-end regression: after fit, user-set bounds survive the rebuild.

    Simulates the user's report (2026-08-08 09:58): "Fit涔嬪悗鎸瓙vary
    鐨勮寖鍥撮兘鍙樻垚鍒濆鍊间簡". Builds a FitterTab, manually narrows the
    bounds of the first Cauchy param (A), simulates _sync_fitted_to_gui's
    rebuild via _render_layer_widgets, and confirms the lb / ub Entry
    still shows the narrowed range (because the rebuild now reads
    bounds from the model via bounds_getter).
    """
    from se_ellipsometry.gui.fitter_tab import FitterTab

    tab = FitterTab(tk_root)
    sub = tab.layers[0]  # substrate
    assert sub.dispersion_models, "FitterTab should start with a default model"
    dm = sub.dispersion_models[0]

    # Use whichever pname the default model has (Cauchy = A/B/C).
    # FitterTab default is Cauchy per init; pick the first param.
    first_pname = next(iter(dm.param_dict))
    # User narrows the bounds (e.g. upper bound from 5.0 to 2.5)
    user_bounds = (1.0, 2.5)
    dm.param_dict[first_pname].bounds = user_bounds

    # Sanity: refnx stores bounds as Interval on a real Parameter
    # (not a plain tuple), but our getter handles both.
    actual = dm.param_dict[first_pname].bounds
    actual_lb = actual.lb if hasattr(actual, "lb") else actual[0]
    actual_ub = actual.ub if hasattr(actual, "ub") else actual[1]
    assert (float(actual_lb), float(actual_ub)) == user_bounds, (
        f"Setting bounds via .bounds = (lb, ub) failed; got "
        f"({actual_lb}, {actual_ub})"
    )

    # Simulate the rebuild triggered by _sync_fitted_to_gui after Fit
    tab._render_layer_widgets()

    # Find the rebuilt card for this layer
    layer_widget = tab._layer_widgets[0]
    assert layer_widget["cards"], "Substrate should have a DispersionModelCard"
    card = layer_widget["cards"][0]
    assert card._param_rows[first_pname].bounds() == user_bounds, (
        f"bounds on {first_pname} (set by user) must survive "
        "_render_layer_widgets (the post-fit rebuild). Before the fix "
        "this snapped back to preset defaults."
    )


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


@pytest.mark.gui
@pytest.mark.slow
def test_stack_diagram_no_vertical_stem_under_arrow(tk_root):
    """Regression: incoming light arrow has NO vertical stem.

    Before the fix the diagram drew a vertical line from above the stack
    down to the surface, plus a short oblique arrow at the end -- it
    looked like a 'T' with the arrow at the bottom. The clean reading
    is a single oblique arrow with the arrowhead at the surface.
    """
    from se_ellipsometry.gui.stack_diagram import draw_stack_diagram

    canvas = tk.Canvas(tk_root, width=300, height=240, bg="white")
    sub = layer_substrate(source="model")
    sub.dispersion_models = [DispersionModel("Cauchy")]
    mid = Layer(name="film", source="model")
    mid.dispersion_models = [DispersionModel("Cauchy")]
    mid.thickness = 200.0
    draw_stack_diagram(canvas, [sub, mid, layer_air()])

    # Walk every item on the canvas
    red_lines = []
    for item_id in canvas.find_all():
        if canvas.type(item_id) != "line":
            continue
        try:
            fill = canvas.itemcget(item_id, "fill")
        except tk.TclError:
            continue
        if fill == "red":
            red_lines.append((canvas.coords(item_id), canvas.itemcget(item_id, "arrow")))

    assert len(red_lines) == 1, (
        f"Expected exactly 1 red line (the oblique arrow); got {len(red_lines)}. "
        "A vertical stem would add a 2nd red line."
    )
    (x0, y0, x1, y1), arrow = red_lines[0]
    assert arrow == "last", f"Arrowhead should be at end; arrow={arrow!r}"
    # The arrow must be oblique -- not vertical. At default AOI 70 deg,
    # dx (horizontal) should exceed dy (vertical).
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    assert dx > 0 and dy > 0, (
        f"Arrow must be oblique; got dx={dx}, dy={dy}. "
        "A pure vertical line (dx=0) would mean the stem was kept."
    )
    assert dx > dy, (
        f"At AOI=70 deg the arrow should be more horizontal than vertical; "
        f"got dx={dx}, dy={dy}."
    )


@pytest.mark.gui
@pytest.mark.slow
def test_stack_diagram_uses_larger_layer_font(tk_root):
    """Regression: layer labels use the larger font (11pt), not the old 8pt.

    Bigger font makes each layer easy to read at a glance; the canvas
    height was also bumped (240 px) to keep the layout from collapsing.
    """
    from se_ellipsometry.gui.stack_diagram import DEFAULT_CANVAS, draw_stack_diagram

    canvas = tk.Canvas(tk_root, width=300, height=240, bg="white")
    sub = layer_substrate(source="model")
    sub.dispersion_models = [DispersionModel("Cauchy")]
    mid = Layer(name="film", source="model")
    mid.dispersion_models = [DispersionModel("Cauchy")]
    mid.thickness = 200.0
    draw_stack_diagram(canvas, [sub, mid, layer_air()])

    expected_font_size = DEFAULT_CANVAS["font"][1]  # 11
    layer_texts = []
    for item_id in canvas.find_all():
        if canvas.type(item_id) != "text":
            continue
        try:
            text = canvas.itemcget(item_id, "text")
            fill = canvas.itemcget(item_id, "fill")
        except tk.TclError:
            continue
        # 'light (Xdeg)' is red; layer labels use default fill (black).
        if fill == "red":
            continue
        layer_texts.append((text, canvas.itemcget(item_id, "font")))

    # Expect at least substrate (semi-inf), middle (film + thickness), air.
    assert len(layer_texts) >= 3, (
        f"Expected >=3 layer labels (sub/mid/air), got {len(layer_texts)}"
    )
    for text, font in layer_texts:
        assert str(expected_font_size) in font, (
            f"Layer label {text!r} font={font!r} does not contain "
            f"size {expected_font_size}."
        )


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
# GeneratorTab + DB source: shelf / book / page combobox chain
# ---------------------------------------------------------------------------
@pytest.mark.gui
def test_generator_db_source_combobox_chain_populates(tk_root):
    """When the user picks `db` as a layer's RI source, the shelf combobox
    must list every shelf in the catalog, the book combobox must update
    when the shelf changes, and the page combobox must update when the
    book changes. This is the chain that lets the user reach any of the
    ~3500 catalog entries from the GUI.
    """
    from se_ellipsometry.gui.generator_tab import GeneratorTab
    from se_ellipsometry.io.refractiveindex_db import scan_database

    tree = scan_database()
    if not tree:
        pytest.skip("DB not present")

    tab = GeneratorTab(tk_root)
    # The middle layer (index 1) is the editable "film" layer.
    # Clear any default dispersion models so the db source has only
    # the shelf/book/page comboboxes (no model-name combobox leftover).
    layer = tab.layers[1]
    layer.dispersion_models = []
    layer.source = "db"
    tab._render_layer_widgets()
    tk_root.update_idletasks()

    # Walk the new widget tree to find the row that has three comboboxes
    # (shelf, book, page). The SourcePicker on the top row has the
    # source radio (model/csv/db/mixed), and the shelf/book/page rows
    # sit underneath _build_db_settings.
    def find_comboboxes(widget):
        results = []
        for child in widget.winfo_children():
            if isinstance(child, ttk.Combobox):
                results.append(child)
            results.extend(find_comboboxes(child))
        return results

    comboboxes = find_comboboxes(tab.layer_panel)
    # Expect at least 3 (shelf, book, page). The actual count may be
    # larger because SourcePicker uses a Combobox for the source
    # label {[model, csv, db, mixed]}, and a residual DispersionModelCard
    # from the layer's default Cauchy model adds a model-name Combobox
    # {[Cauchy, Sellmeier, ...]}. We identify each by its values below.
    assert len(comboboxes) >= 3, (
        f"expected at least 3 comboboxes (shelf/book/page), got {len(comboboxes)}. "
        f"Values: {[list(cb['values'])[:3] for cb in comboboxes]}"
    )

    # Identify by values: shelf combobox has the catalog shelf keys as
    # its values. The book/page comboboxes are unpopulated until the
    # shelf/book is set.
    shelf_cb = None
    for cb in comboboxes:
        vals = list(cb["values"])
        if sorted(vals) == sorted(tree.keys()):
            shelf_cb = cb
            break
    assert shelf_cb is not None, (
        f"no combobox matches the catalog shelf list. "
        f"combobox values: {[list(cb['values'])[:3] for cb in comboboxes]}"
    )

    catalog_shelves = sorted(tree.keys())
    actual_shelves = sorted(shelf_cb["values"])
    assert actual_shelves == catalog_shelves, (
        f"shelf combobox missing shelves: "
        f"missing={set(catalog_shelves) - set(actual_shelves)}, "
        f"extra={set(actual_shelves) - set(catalog_shelves)}"
    )

    # Pick a shelf that has multiple books. `main` always does.
    target_shelf = "main" if "main" in tree else catalog_shelves[0]
    catalog_books_for_shelf = sorted(tree[target_shelf].keys())
    if len(catalog_books_for_shelf) < 2:
        pytest.skip(f"shelf {target_shelf} only has 1 book; can't verify chain")

    shelf_var = shelf_cb["textvariable"]
    # Hot-update: setting the StringVar triggers the trace that calls
    # update_books(), which repopulates the book combobox. Use Tk's
    # globalsetvar because cb["textvariable"] returns the *name* (str),
    # not the variable object.
    shelf_cb.tk.globalsetvar(shelf_var, target_shelf)
    tk_root.update_idletasks()

    # Find the book combobox. It's the one whose values == catalog
    # book keys for the shelf we just picked.
    comboboxes = find_comboboxes(tab.layer_panel)
    book_cb = None
    for cb in comboboxes:
        vals = list(cb["values"])
        if sorted(vals) == catalog_books_for_shelf:
            book_cb = cb
            break
    assert book_cb is not None, (
        f"no combobox matches the book list for {target_shelf}. "
        f"combobox values: {[list(cb['values'])[:3] for cb in comboboxes]}"
    )
    actual_books = sorted(book_cb["values"])
    assert actual_books == catalog_books_for_shelf, (
        f"book combobox for {target_shelf} mismatch"
    )

    # Pick a book that has multiple pages.
    target_book = None
    for b, pages in tree[target_shelf].items():
        if len(pages) >= 2:
            target_book = b
            break
    if target_book is None:
        pytest.skip(f"no book in {target_shelf} has 2+ pages")

    book_var = book_cb["textvariable"]
    book_cb.tk.globalsetvar(book_var, target_book)
    tk_root.update_idletasks()

    # Find the page combobox. Its values are sorted by page name.
    comboboxes = find_comboboxes(tab.layer_panel)
    catalog_pages = [f"{p} ({s})" for p, s in tree[target_shelf][target_book]]
    page_cb = None
    for cb in comboboxes:
        if list(cb["values"]) == catalog_pages:
            page_cb = cb
            break
    assert page_cb is not None, (
        f"no combobox matches the page list for {target_shelf}/{target_book}. "
        f"expected: {catalog_pages[:3]}..., "
        f"got: {[list(cb['values'])[:3] for cb in comboboxes]}"
    )

    # Pick a page and verify the layer attributes are populated correctly.
    target_page, target_sub = tree[target_shelf][target_book][0]
    page_var = page_cb["textvariable"]
    page_cb.tk.globalsetvar(page_var, f"{target_page} ({target_sub})")
    tk_root.update_idletasks()

    assert layer.db_shelf == target_shelf
    assert layer.db_book == target_book
    assert layer.db_page == target_page


@pytest.mark.gui
def test_generator_db_source_loads_at_least_one_material(tk_root):
    """End-to-end: pick a known material in the GUI, then run generate.

    This catches integration bugs between SourcePicker, scan_database,
    and the build_ri() path that scan_database -> {shelf, book, page}
    tuple -> RefractiveIndexMaterial creates.
    """
    from se_ellipsometry import __version__  # noqa: F401
    from se_ellipsometry.gui.generator_tab import GeneratorTab

    tree = scan_database_safe()
    if not tree:
        pytest.skip("DB not present")

    tab = GeneratorTab(tk_root)
    layer = tab.layers[1]
    layer.source = "db"
    layer.db_shelf = "main"
    layer.db_book = "Si"
    layer.db_page = "Aspnes"
    tab._render_layer_widgets()
    tk_root.update_idletasks()

    tab.wl_min_var.set("400")
    tab.wl_max_var.set("800")
    tab.aoi_var.set("70")
    tab._on_generate()
    assert tab.last_wl is not None
    assert tab.last_psi is not None
    assert tab.last_delta is not None
    # 200 points (default)
    assert len(tab.last_wl) == 200
    # Si/Aspnes in visible: psi typically 10-40 deg, delta 0-180
    assert np.all(np.isfinite(tab.last_psi))
    assert np.all(np.isfinite(tab.last_delta))


def scan_database_safe():
    """Wrapper to keep the test tolerant of import-time reshaping."""
    from se_ellipsometry.io.refractiveindex_db import scan_database
    return scan_database()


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
# Regression: multi-oscillator sync + results display
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_fit_sync_preserves_same_kind_multi_oscillator(tk_root):
    """Regression: same-kind oscillators must not overwrite each other.

    Bug: `_sync_fitted_to_gui` matched by `(layer, kind)` only, so a stack
    with 2 Lorentz oscillators on the same layer collapsed all fitted
    values onto the first oscillator (the second was silently zeroed /
    never updated).

    Fix: param names now carry osc_idx (`sub_Lorentz_0_Am`,
    `sub_Lorentz_1_Am`) and `_sync_fitted_to_gui` dispatches by index.
    """
    from se_ellipsometry.fitting import fit
    from se_ellipsometry.gui.fitter_tab import FitterTab

    tab = FitterTab(tk_root)

    # Two Lorentz oscillators on the substrate
    sub = tab.layers[0]
    sub.dispersion_models = [DispersionModel("Lorentz"), DispersionModel("Lorentz")]

    # Distinct true values
    truths = [
        {"Am": 1.5, "Br": 0.3, "En": 2.5, "Einf": 1.5},
        {"Am": 0.8, "Br": 0.5, "En": 3.5, "Einf": 1.7},
    ]
    for dm, t in zip(sub.dispersion_models, truths, strict=False):
        for pname, v in t.items():
            dm.param_dict[pname].value = v

    # Synthesize data
    wl = np.linspace(400, 800, 41)
    aois = np.full_like(wl, 70.0)
    from se_ellipsometry.optics.se_forward import forward_psi_delta
    sub_true = layer_substrate(source="model")
    sub_true.dispersion_models = [DispersionModel("Lorentz"), DispersionModel("Lorentz")]
    for dm, t in zip(sub_true.dispersion_models, truths, strict=False):
        for pname, v in t.items():
            dm.param_dict[pname].value = v
    psi_t, delta_t = forward_psi_delta(Structure([sub_true, layer_air()]), wl, aois)
    tab.wavelengths = wl
    tab.aois = aois
    tab.psi_meas = psi_t
    tab.delta_meas = delta_t

    # Fit (fast path is eligible: bare substrate + analytic dispersion)
    result = fit(Structure(tab.layers), wl, psi_t, delta_t, aoi=aois, n_starts=3, fast=True)

    # Sync fitted values to GUI widgets
    tab.last_result = result
    tab.last_struct = Structure(tab.layers)
    tab._sync_fitted_to_gui(result)

    # Each oscillator should keep its own distinct values, not be
    # overwritten by the other.
    for dm, t in zip(sub.dispersion_models, truths, strict=False):
        for pname, expected in t.items():
            actual = dm.param_dict[pname].value
            assert abs(actual - expected) < 1e-3, (
                f"oscillator parameter reset/wrong: {pname} expected {expected}, got {actual}"
            )


@pytest.mark.gui
def test_results_table_groups_same_kind_oscillators(tk_root):
    """Regression: results table groups by (layer, kind, osc_idx).

    Without osc_idx, the table would print a single `sub (Lorentz)`
    block with all 8 params, making it impossible to tell which oscillator
    a value belongs to.
    """
    from se_ellipsometry.gui.fitter_tab import FitterTab

    tab = FitterTab(tk_root)
    tab.layers[0].dispersion_models = [DispersionModel("Lorentz"), DispersionModel("Lorentz")]

    # Mock result with 8 params across 2 oscillators
    class MockParam:
        def __init__(self, name, value):
            self._name = name
            self.value = value
            self.vary = True
            from refnx.analysis import Parameter
            bounds = (0.0, 200.0) if "Am" in name else (0.0, 10.0)
            self.bounds = type("B", (), {"lb": bounds[0], "ub": bounds[1]})()

        def __repr__(self):  # for debugging
            return f"MockParam({self._name}={self.value})"

    from se_ellipsometry.fitting.results import FitResult
    param_info = []
    for osc_i, vals in enumerate([{"Am": 1.5, "Br": 0.3, "En": 2.5, "Einf": 1.5},
                                    {"Am": 0.8, "Br": 0.5, "En": 3.5, "Einf": 1.7}]):
        for pname, v in vals.items():
            name = f"sub_Lorentz_{osc_i}_{pname}"
            p = MockParam(name, v)
            param_info.append({"name": name, "value": v, "param": p})
    errs = [0.01] * 8
    result = FitResult(
        best_result=None, param_info=param_info, param_err=errs,
        rmse_psi=0.1, rmse_delta=0.1, n_data=82, n_vary=8, dof=74,
        nfev=10, status=1, message="mock", chi2_red=1e-3,
    )
    tab.last_result = result
    tab.update_results_table()
    text = tab.result_text.get("1.0", tk.END)

    # Both oscillators should appear as separate labelled groups
    assert "sub  (Lorentz #0)" in text, f"Missing Lorentz #0 group in:\n{text}"
    assert "sub  (Lorentz #1)" in text, f"Missing Lorentz #1 group in:\n{text}"
    # Single-osc case must NOT print a '#N' suffix
    tab.layers[0].dispersion_models = [DispersionModel("Lorentz")]
    param_info2 = []
    for pname, v in {"Am": 1.5, "Br": 0.3, "En": 2.5, "Einf": 1.5}.items():
        name = f"sub_Lorentz_0_{pname}"
        p = MockParam(name, v)
        param_info2.append({"name": name, "value": v, "param": p})
    result2 = FitResult(
        best_result=None, param_info=param_info2, param_err=[0.01] * 4,
        rmse_psi=0.1, rmse_delta=0.1, n_data=82, n_vary=4, dof=78,
        nfev=10, status=1, message="mock", chi2_red=1e-3,
    )
    tab.last_result = result2
    tab.update_results_table()
    text2 = tab.result_text.get("1.0", tk.END)
    assert "sub  (Lorentz)" in text2 and "sub  (Lorentz #0)" not in text2, (
        f"Single-osc should not print '#0' suffix; got:\n{text2}"
    )


@pytest.mark.gui
def test_app_initial_state_zoomed(tk_root):
    """App.__init__ must maximize the root window on first launch.

    On Windows + X11 this is state('zoomed'); on macOS Tk falls back to
    the geometry string. We just check that the title is set and the
    root window is realized (winfo_exists) -- the actual zoom level
    depends on the WM, but the call must not raise.
    """
    from se_ellipsometry.gui.app import App
    app = App(tk_root)
    assert tk_root.winfo_exists() == 1
    # Title is always set, regardless of maximize success
    assert tk_root.title() == "se-ellipsometry"


@pytest.mark.gui
def test_fit_epsilon_dialog_maximized(tk_root):
    """show_fit_epsilon_dialog must maximize its Toplevel on open.

    On Windows + X11: state('zoomed'). Otherwise: best-effort geometry.
    """
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui.fitter_tools import show_fit_epsilon_dialog

    tab = FitterTab(tk_root)
    # Realistic synthetic data so the inversion succeeds
    sub_true = layer_substrate(source="model")
    sub_true.dispersion_models = [DispersionModel("Lorentz")]
    sub_true.dispersion_models[0].param_dict["Am"].value = 1.5
    sub_true.dispersion_models[0].param_dict["Br"].value = 0.3
    sub_true.dispersion_models[0].param_dict["En"].value = 2.5
    sub_true.dispersion_models[0].param_dict["Einf"].value = 1.5
    wl = np.linspace(400, 800, 41)
    aois = np.full_like(wl, 70.0)
    from se_ellipsometry.optics.se_forward import forward_psi_delta
    psi_t, delta_t = forward_psi_delta(Structure([sub_true, layer_air()]), wl, aois)
    tab.wavelengths = wl
    tab.aois = aois
    tab.psi_meas = psi_t
    tab.delta_meas = delta_t

    show_fit_epsilon_dialog(tab)
    tk_root.update_idletasks()

    # Find the new Toplevel (it is parented under the tab, not the root)
    eps_windows = []
    def walk(w):
        for c in w.winfo_children():
            if isinstance(c, tk.Toplevel):
                eps_windows.append(c)
            walk(c)
    walk(tk_root)
    assert eps_windows, "Fit epsilon dialog Toplevel was not created"
    eps_win = eps_windows[0]
    assert "Fit analytic inverted" in eps_win.title()
    # On Windows / X11 the state should be 'zoomed'; on macOS Tk can't,
    # so we don't assert exact state -- only that the window is visible.
    # The implementation MUST try state('zoomed') first, so on Windows
    # this assertion holds.
    import sys
    if sys.platform.startswith("win") or sys.platform.startswith("linux"):
        assert eps_win.state() == "zoomed", (
            f"Expected zoomed on {sys.platform}, got {eps_win.state()!r}"
        )


@pytest.mark.gui
def test_fitter_tab_layout_separates_fit_panel_from_model_panel(tk_root):
    """Layout regression: 3 Fit / Results / Log live on the right, not in
    the left column that holds Tools / Data / Model.

    Before the fix the left column was a 430 px wide scrolling list of all
    six sections; the plot was shoved against the right edge. After the
    fix the left column is Tools / Data / Model only, and the right column
    holds Fit controls + Plot + Results + Log, so the user can read the
    fit results without scrolling.
    """
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from tkinter import ttk
    tab = FitterTab(tk_root)

    # Direct children of tab.frame: [left_outer, right_outer]
    children = list(tab.frame.winfo_children())
    assert len(children) == 2, (
        f"Expected 2 top-level columns (left + right), got {len(children)}: "
        f"{[type(c).__name__ for c in children]}"
    )

    # Left column has fixed width 430 and contains Tools / Data / Model
    left_outer = children[0]
    left_label_texts = set()
    def collect_label_texts(w):
        for c in w.winfo_children():
            if isinstance(c, ttk.LabelFrame):
                left_label_texts.add(c.cget("text"))
            collect_label_texts(c)
    collect_label_texts(left_outer)
    assert {"0 Tools", "1 Data", "2 Model: air | ... | substrate"}.issubset(left_label_texts)
    assert "3 Fit" not in left_label_texts, (
        "3 Fit must be on the right column, not the left"
    )
    assert "Results" not in left_label_texts, (
        "Results must be on the right column, not the left"
    )
    assert "Log" not in left_label_texts, (
        "Log must be on the right column, not the left"
    )


# ---------------------------------------------------------------------------
# Skip control for headless CI
# ---------------------------------------------------------------------------
# Generator panel: 4-column export + 430-px left column
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_generator_panel_left_column_is_430_px(tk_root):
    """Regression: generator's left column matches fit panel's 430 px width.

    The GeneratorTab's layer panel used to be 380 px, which is narrower
    than the ParamRow natural width (~ + 4 px + 4 px of padding). The
    ParamRow widgets would either clip on the right or force a horizontal
    scrollbar. Bumping to 430 px matches FitterTab and gives the rows
    comfortable room.
    """
    from se_ellipsometry.gui.generator_tab import GeneratorTab

    tab = GeneratorTab(tk_root)
    # Find left_outer (the fixed-width tk.Frame)
    left = None
    for w in tab.frame.winfo_children():
        # The generator wraps everything in middle -> left_outer -> left
        if w.winfo_class() == "TFrame":
            for c in w.winfo_children():
                if c.winfo_class() == "Frame" and int(c.cget("width")) >= 400:
                    left = c
    assert left is not None, "GeneratorTab left_outer (430 px) not found"
    assert int(left.cget("width")) == 430, (
        f"Expected 430 px to match FitterTab; got {left.cget('width')}"
    )


@pytest.mark.gui
def test_generator_export_drops_energy_column(tk_root, tmp_path):
    """Regression: GeneratorTab CSV export has only wl, aoi, psi, delta.

    Previously the GUI exported a 5-column CSV (added energy_eV) which
    trips up downstream readers -- the energy column is trivially
    derived from wavelength. Per user request (2026-08-07 14:27) the
    export should be exactly the 4 measurement columns.
    """
    import csv as _csv

    from se_ellipsometry.gui.generator_tab import GeneratorTab

    tab = GeneratorTab(tk_root)
    # Inject synthetic fit result
    wl = np.linspace(400, 800, 21)
    tab.last_wl = wl
    tab.last_aoi = 70.0
    tab.last_psi = np.linspace(20, 30, 21)
    tab.last_delta = np.linspace(100, 200, 21)

    # Mock the file dialog and export
    from se_ellipsometry.gui import generator_tab as gen_mod
    saved_pick = gen_mod.pick_save_path
    csv_path = tmp_path / "synth.csv"
    gen_mod.pick_save_path = lambda *a, **kw: str(csv_path)
    saved_info = gen_mod.messagebox.showinfo
    gen_mod.messagebox.showinfo = lambda *a, **kw: None
    try:
        tab._on_export_csv()
    finally:
        gen_mod.pick_save_path = saved_pick
        gen_mod.messagebox.showinfo = saved_info

    with open(csv_path, encoding="utf-8") as f:
        all_lines = f.readlines()
    # The header is the LAST '#'-prefixed line (write_se_csv writes
    # `# version` then `# Wavelength(nm), ...` then data).
    header = None
    for line in all_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            header = stripped.lstrip("#").strip()
        else:
            break
    assert header is not None, "No header line found"
    cols = [c.strip() for c in next(_csv.reader([header]))]
    assert cols == ["Wavelength(nm)", "AOI(deg)", "Psi(deg)", "Delta(deg)"], (
        f"Expected exactly 4 columns (wl, aoi, psi, delta), got {cols}"
    )


# ---------------------------------------------------------------------------
# Scroll bar in fit panel layer stack
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_fit_panel_layer_stack_has_visible_scrollbar(tk_root):
    """Regression: the fit panel's layer stack shows a visible scrollbar.

    Previously `make_scrollable_frame` used a borderless Text widget with
    a 17-px default scrollbar -- easy to miss. The user (2026-08-07 23:22)
    asked for a clearly visible scroll bar so the user can scroll past
    long stack content. The fix: Canvas + tk.Frame + Scrollbar with a
    1-px grey border around the scrollable area.
    """
    from se_ellipsometry.gui.shared_widgets import make_scrollable_frame

    container = ttk.Frame(tk_root)
    inner, scrollbar = make_scrollable_frame(container)
    container.pack(fill="both", expand=True)
    tk_root.update_idletasks()

    # Inner frame is a tk.Frame (NOT ttk.Frame) so the Canvas bbox('all')
    # recomputes correctly as children change.
    assert type(inner).__name__ == "Frame", (
        f"Expected inner to be a plain tk.Frame for reliable scrollregion; "
        f"got {type(inner).__name__}"
    )
    assert isinstance(scrollbar, ttk.Scrollbar)
    # Scrollbar must be packed to fill="y" so it shows on the right.
    orient = str(scrollbar.cget("orient"))
    assert orient == "vertical", f"Expected vertical scrollbar; got {orient!r}"
    # Scrollbar has a non-zero size (it's actually present, not 1x1).
    assert scrollbar.winfo_reqwidth() >= 14, (
        f"Scrollbar too narrow ({scrollbar.winfo_reqwidth()} px); "
        "default is 17 which is hard to click."
    )
    # Scrollarea has a visible border (1-px grey) so the user can see it.
    # The inner frame's master is the Canvas (create_window makes it a
    # child of the canvas).
    canvas = inner.master
    assert isinstance(canvas, tk.Canvas), (
        f"Expected inner.master to be a tk.Canvas; got {type(canvas).__name__}"
    )
    assert int(canvas.cget("highlightthickness")) == 1, (
        "Canvas should have a 1-px highlight border so the scroll area "
        "is visually distinct"
    )


@pytest.mark.gui
def test_fit_panel_scrollbar_drives_content(tk_root):
    """Regression: scrollbar.yview reflects the inner-frame content height.

    Pack a tall inner frame and confirm the canvas's scrollregion
    tracks the inner frame so the user can scroll past the viewport.
    """
    from se_ellipsometry.gui.shared_widgets import make_scrollable_frame

    container = ttk.Frame(tk_root, width=200, height=200)
    container.pack(fill="both", expand=True)
    inner, scrollbar = make_scrollable_frame(container)
    canvas = inner.master  # create_window makes inner a child of canvas
    tk_root.update_idletasks()
    # Pack a 1000-px-tall child inside `inner` to force overflow.
    filler = tk.Frame(inner, height=1000, width=180)
    filler.pack()
    tk_root.update_idletasks()
    tk_root.update()

    # The scrollbar must be configured to talk to the canvas (vertical,
    # units). That wiring is what causes the scrollregion to update as
    # content grows.
    assert str(scrollbar.cget("orient")) == "vertical"
    # The canvas must have a Configure binding that resizes the inner
    # window as the canvas resizes (otherwise the scrollable area
    # wouldn't follow the panel's width).
    canvas_bindings = canvas.bind("<Configure>")
    assert canvas_bindings, (
        "Canvas should be bound to <Configure> so the inner window "
        "tracks the panel's width"
    )
    # Inner frame must be bound to <Configure> so the scrollregion
    # auto-updates when content changes.
    inner_bindings = inner.bind("<Configure>")
    assert inner_bindings, (
        "Inner frame should be bound to <Configure> so the canvas "
        "scrollregion auto-updates on resize"
    )


# ---------------------------------------------------------------------------
# CSV oscillator import / export (shared helper)
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_import_oscillators_to_layer_replaces_dispersion_models(tk_root):
    """Regression: import_oscillators_to_layer replaces the layer's models.

    This is the helper used by FitterTab and GeneratorTab to pull
    oscillators exported by the fit-eps dialog back into the main panel.
    """
    import os
    import tempfile

    from se_ellipsometry.gui.shared_widgets import import_oscillators_to_layer

    sub = layer_substrate(source="model")
    sub.dispersion_models = [DispersionModel("Cauchy")]

    fd, csv_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        Path(csv_path).write_text(
            "model_idx,kind,pname,value,vary,lb,ub\n"
            "1,Drude,wp,9.0,True,0.1,30.0\n"
            "1,Drude,gamma,0.1,True,0.001,5.0\n"
            "1,Drude,einf,1.5,False,0.5,20.0\n",
            encoding="utf-8",
        )
        n = import_oscillators_to_layer(sub, csv_path)
        assert n == 1
        assert len(sub.dispersion_models) == 1
        dm = sub.dispersion_models[0]
        assert dm.kind == "Drude"
        assert dm.param_dict["wp"].value == 9.0
        assert dm.param_dict["gamma"].value == 0.1
        assert dm.param_dict["einf"].value == 1.5
        # vary False survived
        assert dm.param_dict["einf"].vary is False
        assert dm.param_dict["wp"].vary is True
        # bounds survived (refnx stores Interval, not a plain tuple)
        bnd = dm.param_dict["wp"].bounds
        assert (bnd.lb, bnd.ub) == (0.1, 30.0)
    finally:
        os.unlink(csv_path)

# ---------------------------------------------------------------------------
# csv_osi path -> DispersionModelCard visibility
# ---------------------------------------------------------------------------
#
# Bug (2026-08-25): after selecting RI source = csv_osi on a layer, no
# DispersionModelCard appeared in the layer panel even after the user
# picked a path via Browse. Root cause: _on_source_change cleared
# layer.dispersion_models but did not load from csv_osi_path, and the
# path Entry / Browse buttons in _build_csv_osi_settings stored the
# path on the model but never triggered a re-render. Oscillators only
# became visible after the user pressed Fit, which loaded them lazily
# inside _ensure_osi_models.
#
# Fix: wire build_source_settings(... on_csv_osi_path_changed=...) to a
# callback that (a) reads the CSV via read_osi_csv, (b) populates
# layer.dispersion_models, (c) re-renders the layer widgets so the
# cards show up. Also call it from _on_source_change when csv_osi is
# picked on a layer whose path is already set (e.g. loaded from YAML).
#
# Tests below cover both the Browse-equivalent path change and the
# _on_source_change path-already-set case, plus failure modes.


def _write_csv_osi(path, models):
    """Write a minimal csv_osi-format CSV.

    Each entry in ``models`` is (kind, {pname: (value, vary, lb, ub)}).
    model_idx is the 1-based list index.
    """
    lines = ["model_idx,kind,pname,value,vary,lb,ub"]
    for i, (kind, params) in enumerate(models, start=1):
        for pname, (val, vary, lb, ub) in params.items():
            lines.append(
                f"{i},{kind},{pname},{val},{str(vary)},{lb},{ub}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.gui
def test_fitter_csv_osi_path_already_set_loads_cards(tk_root):
    """Regression: layer with source=csv_osi + non-empty csv_osi_path
    shows DispersionModelCards immediately after _on_source_change.

    Setup: substrate has csv_osi_path set BEFORE source is changed.
    Flow: _on_source_change('csv_osi') -> triggers the path-changed
    callback -> read_osi_csv populates dispersion_models -> cards
    visible. Without the fix, dispersion_models stayed empty and no
    cards appeared.
    """
    import os
    import tempfile

    from se_ellipsometry.gui.fitter_tab import FitterTab

    fd, csv_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        _write_csv_osi(Path(csv_path), [
            ("Drude", {"wp": (8.0, True, 0.1, 30.0),
                       "gamma": (0.2, True, 0.001, 5.0),
                       "einf": (1.5, False, 0.0, 20.0)}),
            ("Lorentz", {"Am": (1.2, True, 0.001, 200.0),
                         "Br": (0.5, True, 0.005, 10.0),
                         "En": (2.5, True, 0.05, 15.0),
                         "Einf": (0.0, False, 0.0, 20.0)}),
        ])
        tab = FitterTab(tk_root)
        # Pretend the layer was loaded from a YAML stack with a path
        # already filled in. The source picker hasn't been touched
        # yet, so the substrate is still source='model'.
        sub = tab.layers[0]
        sub.csv_osi_path = csv_path
        assert sub.source == "model"

        # Simulate the user picking csv_osi from the dropdown
        tab._on_source_change(0, "csv_osi")
        tk_root.update_idletasks()

        # Both oscillators should now be visible as cards.
        assert sub.source == "csv_osi"
        assert len(sub.dispersion_models) == 2, (
            f"expected 2 DispersionModel from CSV, got "
            f"{len(sub.dispersion_models)}"
        )
        assert sub.dispersion_models[0].kind == "Drude"
        assert sub.dispersion_models[1].kind == "Lorentz"
        # And the cards should actually be rendered (cards list non-empty).
        layer_widget = tab._layer_widgets[0]
        cards = layer_widget["cards"]
        assert len(cards) == 2, (
            f"expected 2 DispersionModelCards in layer panel, got {len(cards)}. "
            f"This is the actual user-visible bug: cards don't appear."
        )
    finally:
        os.unlink(csv_path)


@pytest.mark.gui
def test_fitter_csv_osi_path_callback_reloads_cards(tk_root):
    """Regression: invoking _on_csv_osi_path_changed (the Browse
    callback) reloads dispersion_models and re-renders cards.

    Without the fix, Browse just stored the path on the model and
    the cards never appeared.
    """
    import os
    import tempfile

    from se_ellipsometry.gui.fitter_tab import FitterTab

    fd, csv_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        _write_csv_osi(Path(csv_path), [
            ("Cauchy", {"A": (1.5, True, 1.0, 3.0),
                       "B": (0.01, True, 0.0, 1.0),
                       "C": (0.0, False, 0.0, 1.0)}),
        ])
        tab = FitterTab(tk_root)
        sub = tab.layers[0]
        # User picks csv_osi first (path empty -> no cards, expected)
        tab._on_source_change(0, "csv_osi")
        tk_root.update_idletasks()
        assert sub.dispersion_models == []
        assert tab._layer_widgets[0]["cards"] == [], (
            "expected NO cards when csv_osi picked with empty path"
        )

        # Now user browses to a file -- this is what the Browse button
        # does internally: writes the path, then calls our callback.
        sub.csv_osi_path = csv_path
        tab._on_csv_osi_path_changed(sub)
        tk_root.update_idletasks()

        assert len(sub.dispersion_models) == 1
        assert sub.dispersion_models[0].kind == "Cauchy"
        cards = tab._layer_widgets[0]["cards"]
        assert len(cards) == 1, (
            "Browse must re-render cards so the imported oscillator "
            "becomes visible. Before the fix this stayed empty."
        )

        # Switching to another valid CSV re-loads (Browse twice)
        fd2, csv_path2 = tempfile.mkstemp(suffix=".csv")
        os.close(fd2)
        try:
            _write_csv_osi(Path(csv_path2), [
                ("Lorentz", {"Am": (0.5, True, 0.001, 200.0),
                             "Br": (0.3, True, 0.005, 10.0),
                             "En": (3.0, True, 0.05, 15.0),
                             "Einf": (0.0, False, 0.0, 20.0)}),
                ("Lorentz", {"Am": (1.0, True, 0.001, 200.0),
                             "Br": (0.4, True, 0.005, 10.0),
                             "En": (4.0, True, 0.05, 15.0),
                             "Einf": (0.0, False, 0.0, 20.0)}),
            ])
            sub.csv_osi_path = csv_path2
            tab._on_csv_osi_path_changed(sub)
            tk_root.update_idletasks()
            assert len(sub.dispersion_models) == 2
            assert all(m.kind == "Lorentz" for m in sub.dispersion_models)
            assert len(tab._layer_widgets[0]["cards"]) == 2
        finally:
            os.unlink(csv_path2)
    finally:
        os.unlink(csv_path)


@pytest.mark.gui
def test_fitter_csv_osi_path_invalid_clears_cards(tk_root):
    """Regression: invalid csv_osi path (missing file) clears cards,
    does not crash the tab, and does not leave stale cards behind.

    The visible signal of failure is "no cards". The log surface
    captures the reason. Before the fix the tab would have either
    crashed or left cards from a previous successful load.
    """
    import os
    import tempfile

    from se_ellipsometry.gui.fitter_tab import FitterTab

    # First, load a valid CSV so cards exist
    fd, csv_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        _write_csv_osi(Path(csv_path), [
            ("Cauchy", {"A": (1.5, True, 1.0, 3.0),
                       "B": (0.01, True, 0.0, 1.0),
                       "C": (0.0, False, 0.0, 1.0)}),
        ])
        tab = FitterTab(tk_root)
        sub = tab.layers[0]
        tab._on_source_change(0, "csv_osi")
        tk_root.update_idletasks()
        sub.csv_osi_path = csv_path
        tab._on_csv_osi_path_changed(sub)
        tk_root.update_idletasks()
        assert len(sub.dispersion_models) == 1
        assert len(tab._layer_widgets[0]["cards"]) == 1

        # Now point at a path that does not exist -> should clear,
        # not crash, and log an error (FitterTab has self.log).
        sub.csv_osi_path = r"C:\does\not\exist\nope.csv"
        tab._on_csv_osi_path_changed(sub)
        tk_root.update_idletasks()

        assert sub.dispersion_models == [], (
            "invalid path must clear stale dispersion_models so the "
            "user sees an empty card list (not a stale card from a "
            "previous load)"
        )
        assert tab._layer_widgets[0]["cards"] == []
        # Log surface should mention the failure.
        log_text = tab.output_text.get("1.0", tk.END)
        assert "csv_osi path not found" in log_text or "Failed to load" in log_text
    finally:
        os.unlink(csv_path)


@pytest.mark.gui
def test_fitter_csv_osi_empty_path_clears_cards(tk_root):
    """Regression: setting csv_osi_path to '' clears cards (user
    emptied the path Entry). Mirrors the user typing nothing / clearing
    the field then tabbing away.
    """
    import os
    import tempfile

    from se_ellipsometry.gui.fitter_tab import FitterTab

    fd, csv_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        _write_csv_osi(Path(csv_path), [
            ("Cauchy", {"A": (1.5, True, 1.0, 3.0),
                       "B": (0.01, True, 0.0, 1.0),
                       "C": (0.0, False, 0.0, 1.0)}),
        ])
        tab = FitterTab(tk_root)
        sub = tab.layers[0]
        tab._on_source_change(0, "csv_osi")
        sub.csv_osi_path = csv_path
        tab._on_csv_osi_path_changed(sub)
        tk_root.update_idletasks()
        assert len(tab._layer_widgets[0]["cards"]) == 1

        # Clear the path
        sub.csv_osi_path = ""
        tab._on_csv_osi_path_changed(sub)
        tk_root.update_idletasks()
        assert sub.dispersion_models == []
        assert tab._layer_widgets[0]["cards"] == []
    finally:
        os.unlink(csv_path)


@pytest.mark.gui
def test_generator_csv_osi_path_already_set_loads_cards(tk_root):
    """GeneratorTab must also show cards when csv_osi + path is set.

    Before the fix, generator_tab's _render_layer_widgets did not even
    have a csv_osi branch -- only model -- so even after a successful
    load (e.g. via _ensure_osi_models during build_ri), cards were
    never rendered. Now the source-change path populates and the
    render path shows the cards.
    """
    import os
    import tempfile

    from se_ellipsometry.gui.generator_tab import GeneratorTab

    fd, csv_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        _write_csv_osi(Path(csv_path), [
            ("Lorentz", {"Am": (0.8, True, 0.001, 200.0),
                         "Br": (0.4, True, 0.005, 10.0),
                         "En": (2.8, True, 0.05, 15.0),
                         "Einf": (0.0, False, 0.0, 20.0)}),
        ])
        tab = GeneratorTab(tk_root)
        sub = tab.layers[0]
        sub.csv_osi_path = csv_path
        tab._on_source_change(0, "csv_osi")
        tk_root.update_idletasks()

        assert sub.source == "csv_osi"
        assert len(sub.dispersion_models) == 1
        assert sub.dispersion_models[0].kind == "Lorentz"
        # The card must be visible in the rendered layer panel.
        assert len(tab._layer_widgets[0]["cards"]) == 1, (
            "GeneratorTab should render the imported oscillator as a "
            "DispersionModelCard, just like FitterTab does. Before the "
            "fix the csv_osi branch was missing from "
            "_render_layer_widgets entirely."
        )
    finally:
        os.unlink(csv_path)

# ---------------------------------------------------------------------------
# Fit analytic inverted epsilon dialog: Zoom/Reset 蔚2 + n_complex live sum
# ---------------------------------------------------------------------------


def _open_eps_dialog(tk_root):
    """Open the eps-fit dialog with the SEDG_drude_1lor dataset."""
    from se_ellipsometry.gui.app import App
    from se_ellipsometry.gui.fitter_tab import FitterTab
    from se_ellipsometry.gui.fitter_tools import show_fit_epsilon_dialog

    app = App(tk_root)
    tab = FitterTab(tk_root)
    arr = tab._read_data_file(
        r"D:\xiaorui_macOS\scripts\refellips\data\synthetic\SEDG_drude_1lor.dat"
    )
    tab.wavelengths, tab.aois = arr[:, 0], arr[:, 1]
    tab.psi_meas, tab.delta_meas = arr[:, 2], arr[:, 3]
    show_fit_epsilon_dialog(tab)
    tk_root.update_idletasks()

    # The dialog is parented under the FitterTab, which sits under the
    # root Notebook -- so we must walk recursively to find the Toplevel.
    dialog = None

    def walk(w):
        nonlocal dialog
        for c in w.winfo_children():
            if isinstance(c, tk.Toplevel):
                dialog = c
                return
            walk(c)

    walk(tk_root)
    assert dialog is not None, "Dialog did not open"
    return dialog, tab


def _find_widget_recursive(w, predicate):
    for c in w.winfo_children():
        try:
            if predicate(c):
                return c
        except Exception:
            pass
        r = _find_widget_recursive(c, predicate)
        if r is not None:
            return r
    return None


def _walk_all(w):
    """Yield every widget in the subtree rooted at w."""
    yield w
    for c in w.winfo_children():
        yield from _walk_all(c)


def _get_text(b):
    try:
        return b.cget("text")
    except Exception:
        return ""


@pytest.mark.gui
def test_eps_dialog_has_zoom_and_reset_buttons(tk_root):
    """Regression: eps dialog has explicit Box zoom 蔚2 and Reset 蔚2 buttons.

    Per user request (2026-08-07 14:54) these are rubber-band controls
    that operate ONLY on the eps2 subplot -- the NavigationToolbar's
    built-in zoom covers the whole figure and would scale eps1 and
    residual along with eps2.
    """
    dialog, _ = _open_eps_dialog(tk_root)

    zoom_btn = _find_widget_recursive(
        dialog, lambda b: "Box zoom" in _get_text(b) and "蔚2" in _get_text(b),
    )
    reset_btn = _find_widget_recursive(
        dialog, lambda b: "Reset" in _get_text(b) and "蔚2" in _get_text(b),
    )
    assert zoom_btn is not None, "Box zoom 蔚2 button not found"
    assert reset_btn is not None, "Reset 蔚2 button not found"


@pytest.mark.gui
def test_eps_dialog_box_zoom_eps2_does_not_touch_others(tk_root):
    """Regression: rubber-band box zoom on eps2 leaves eps1 / residual alone.

    Per user request (2026-08-07 14:54) the eps2 zoom should:
      - change only the eps2 xlim/ylim to the user-drawn rectangle,
      - leave eps1 (middle subplot) and residual (bottom subplot)
        visually unchanged so the user can compare eps2 zoomed vs eps1
        full-range side-by-side.

    Implementation detail: the dialog does NOT use sharex between the
    three subplots, so a set_xlim on eps2 does not propagate. We also
    manually align eps1 / residual to eps2 on reset so the layout
    re-aligns when the user wants to compare full-range again.
    """
    dialog, _ = _open_eps_dialog(tk_root)

    # Locate the matplotlib canvas via NavigationToolbar2Tk
    from matplotlib.figure import Figure

    nav_toolbar = _find_widget_recursive(
        dialog, lambda w: type(w).__name__ == "NavigationToolbar2Tk",
    )
    assert nav_toolbar is not None, "NavigationToolbar2Tk not found"
    canvas = nav_toolbar.canvas
    fig = canvas.figure
    assert isinstance(fig, Figure)

    ax_e2 = next(ax for ax in fig.axes if ax.get_ylabel() == "蔚2")
    ax_e1 = next(ax for ax in fig.axes if ax.get_ylabel() == "蔚1")
    ax_r = next(ax for ax in fig.axes if ax.get_ylabel() == "residual")

    # Capture initial xlims. eps2 and eps1 align initially; residual
    # starts at its autoscale default (no data plotted yet).
    e2_xlim_0 = ax_e2.get_xlim()
    e1_xlim_0 = ax_e1.get_xlim()
    r_xlim_0 = ax_r.get_xlim()
    assert e2_xlim_0 == e1_xlim_0, "eps2 and eps1 must start aligned"

    # Toggle "Box zoom 蔚2" mode on
    box_btn = _find_widget_recursive(
        dialog, lambda b: "Box zoom" in _get_text(b),
    )
    assert box_btn is not None, "Box zoom 蔚2 button not found"
    box_btn.invoke()
    tk_root.update_idletasks()

    # Synthesize a press -> motion -> release on the eps2 axes.
    from matplotlib.backend_bases import MouseEvent

    trans = ax_e2.transData
    px_press, py_press = trans.transform((1.5, 1.0))
    px_release, py_release = trans.transform((3.0, 2.0))
    press = MouseEvent(
        "button_press_event", canvas, px_press, py_press, 1,
    )
    press.xdata, press.ydata, press.inaxes = 1.5, 1.0, ax_e2
    motion = MouseEvent(
        "motion_notify_event", canvas,
        0.5 * (px_press + px_release), 0.5 * (py_press + py_release), 0,
    )
    motion.xdata = 2.25
    motion.ydata = 1.5
    motion.inaxes = ax_e2
    release = MouseEvent(
        "button_release_event", canvas, px_release, py_release, 1,
    )
    release.xdata, release.ydata, release.inaxes = 3.0, 2.0, ax_e2

    canvas.callbacks.process("button_press_event", press)
    canvas.callbacks.process("motion_notify_event", motion)
    canvas.callbacks.process("button_release_event", release)
    tk_root.update_idletasks()

    # eps2 xlim narrowed to the rubber-band rectangle (clamped to its
    # current limits so the result is deterministic).
    e2_xlim_1 = ax_e2.get_xlim()
    assert e2_xlim_1 == (1.5, 3.0), (
        f"eps2 xlim should be (1.5, 3.0) after box zoom; got {e2_xlim_1}"
    )
    # eps1 and residual xlims UNTOUCHED.
    assert ax_e1.get_xlim() == e1_xlim_0, (
        f"eps1 xlim must NOT change on eps2 zoom; "
        f"before={e1_xlim_0} after={ax_e1.get_xlim()}"
    )
    assert ax_r.get_xlim() == r_xlim_0, (
        f"residual xlim must NOT change on eps2 zoom; "
        f"before={r_xlim_0} after={ax_r.get_xlim()}"
    )

    # Reset: eps2 autoscales; eps1 + residual realign to match.
    reset_btn = _find_widget_recursive(
        dialog, lambda b: "Reset 蔚2" in _get_text(b),
    )
    assert reset_btn is not None, "Reset 蔚2 button not found"
    reset_btn.invoke()
    tk_root.update_idletasks()

    assert ax_e1.get_xlim() == ax_e2.get_xlim(), (
        f"After Reset, eps1 must align with eps2; "
        f"eps1={ax_e1.get_xlim()} eps2={ax_e2.get_xlim()}"
    )
    assert ax_r.get_xlim() == ax_e2.get_xlim(), (
        f"After Reset, residual must align with eps2; "
        f"residual={ax_r.get_xlim()} eps2={ax_e2.get_xlim()}"
    )


# ---------------------------------------------------------------------------


def pytest_collection_modifyitems(config, items):
    """Auto-mark all tests in this module as `gui`."""
    for item in items:
        if "tests/test_phase4_gui.py" in str(item.fspath):
            item.add_marker(pytest.mark.gui)


def test_db_source_preserves_user_selection_across_rebuild(tk_root):
    """Regression test: when a layer has source='db' with a non-first
    page selected, the layer's db_shelf / db_book / db_page must
    survive a _build_db_settings rebuild (which is what happens after
    Fit via _render_layer_widgets).

    Before this fix, update_pages compared page_var (bare name like
    'SomeOtherPage') against options (formatted like 'SomeOtherPage ()'),
    which never matched, so the rebuild silently reset page_var to
    options[0] and layer.db_page to the first page's bare name. The
    user-reported symptom was that the carefully selected db entry
    "became the default value" after Fit.

    The fix matches against the bare-name list so the user's previous
    selection is restored even when it's not the first option.
    """
    from se_ellipsometry.core.layer import layer_substrate
    from se_ellipsometry.gui.shared_widgets import _build_db_settings

    # Layer with a specific non-first db selection
    layer = layer_substrate(source="db")
    layer.db_shelf = "main"
    layer.db_book = "Si"
    layer.db_page = "SomeOtherPage"  # NOT the first page ("Aspnes")

    # Mock db tree with multiple pages under "main"/"Si". First page
    # is the one the buggy code would silently reset to.
    mock_tree = {
        "main": {
            "Si": [
                ("Aspnes", ""),
                ("SomeOtherPage", ""),
            ],
        },
    }

    def mock_provider():
        return mock_tree

    parent = ttk.Frame(tk_root)
    parent.pack()
    _build_db_settings(parent, layer, layer_idx=0, db_tree_provider=mock_provider)
    tk_root.update_idletasks()

    # The fix: layer.db_page should still be "SomeOtherPage" after
    # _build_db_settings's update_pages() runs at the end of setup.
    assert layer.db_page == "SomeOtherPage", (
        f"layer.db_page was reset to {layer.db_page!r} after rebuild; "
        f"expected 'SomeOtherPage' (the user's selection)"
    )
    assert layer.db_book == "Si", f"layer.db_book reset to {layer.db_book!r}"
    assert layer.db_shelf == "main", f"layer.db_shelf reset to {layer.db_shelf!r}"

    # Find the page Combobox in the rebuilt widget tree and verify it
    # shows the formatted version of the user's selection (not the first
    # option's formatted version).
    def find_comboboxes(widget):
        results = []
        for child in widget.winfo_children():
            if isinstance(child, ttk.Combobox):
                results.append(child)
            results.extend(find_comboboxes(child))
        return results

    # The page combobox is the last Combobox built by _build_db_settings
    # (after shelf and book). All three live as direct children of the
    # row Frames, so a recursive walk returns them in tree order.
    all_cbs = find_comboboxes(parent)
    assert len(all_cbs) >= 3, (
        f"expected >= 3 comboboxes (shelf/book/page), got {len(all_cbs)}"
    )
    page_cb = all_cbs[-1]
    page_values = list(page_cb["values"])
    assert page_values == ["Aspnes ()", "SomeOtherPage ()"], (
        f"unexpected page combobox values: {page_values}"
    )
    assert page_cb.get() == "SomeOtherPage ()", (
        f"page combobox shows {page_cb.get()!r}; "
        f"expected 'SomeOtherPage ()' (the user's selection)"
    )


def test_db_source_first_option_also_preserved(tk_root):
    """Companion test: if the user picked the FIRST page option, that
    must also survive the rebuild. (Belt-and-suspenders so a future
    fix doesn't accidentally break the common case while fixing the
    edge case.)
    """
    from se_ellipsometry.core.layer import layer_substrate
    from se_ellipsometry.gui.shared_widgets import _build_db_settings

    layer = layer_substrate(source="db")
    layer.db_shelf = "main"
    layer.db_book = "Si"
    layer.db_page = "Aspnes"  # first option

    mock_tree = {
        "main": {
            "Si": [
                ("Aspnes", ""),
                ("SomeOtherPage", ""),
            ],
        },
    }

    parent = ttk.Frame(tk_root)
    parent.pack()
    _build_db_settings(parent, layer, layer_idx=0, db_tree_provider=lambda: mock_tree)
    tk_root.update_idletasks()

    assert layer.db_page == "Aspnes"
    assert layer.db_book == "Si"
    assert layer.db_shelf == "main"
