"""gui/generator_tab -- Tk tab for synthesizing Psi/Delta spectra.

Phase 4: implements the Generate tab using the new package API.

This is a from-scratch rebuild (not a verbatim copy of the legacy
SE_DataGenerator). It uses the new `se_ellipsometry` package primitives
(Layer, Structure, generate, write_se_csv) directly.

Widget layout (left to right):
    [Layer stack panel]    [Plot tabs (Psi,Delta / n,k / eps)]
    - add/remove layer
    - per-layer source picker
    - per-layer dispersion model card
    - generate button
    - export CSV / diagram buttons
    - layer diagram (canvas)

What's NOT in MVP (post-1.0):
    - Multi-AOI in a single plot (we use one AOI at a time)
    - Per-layer Row hover to show epsilon
    - The "long" layer list (only one substrate + one ambient + N middle)
"""

from __future__ import annotations

import contextlib
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.figure import Figure

from se_ellipsometry.core.dispersion import DISPERSION_PRESETS
from se_ellipsometry.core.layer import DispersionModel, Layer, layer_air, layer_substrate
from se_ellipsometry.core.structure import Range, Structure
from se_ellipsometry.gui.shared_widgets import (
    DispersionModelCard,
    SourcePicker,
    build_source_settings,
    embed_matplotlib,
    make_scrollable_frame,
    pick_save_path,
)
from se_ellipsometry.gui.stack_diagram import draw_stack_diagram, render_diagram_matplotlib
from se_ellipsometry.io.csv_io import write_se_csv
from se_ellipsometry.optics.db_warnings import check_db_ranges
from se_ellipsometry.optics.se_epsilon import layer_epsilon
from se_ellipsometry.optics.se_forward import generate

from .layout import _left_panel_width


class GeneratorTab:
    """Tab 1: build a multi-layer structure, generate Psi/Delta, plot."""

    def __init__(self, parent: tk.Misc, screen_width: int = 1920):
        self.frame = ttk.Frame(parent)
        # Screen width passed in from App so the left control panel
        # sizes adaptively (430 px on normal/large screens, shrinks on
        # small displays). See _left_panel_width() in layout.py.
        self.screen_width = screen_width

        # Default: bare substrate (semi-inf Cauchy) + air. No middle film.
        # User can add layers via "+ Middle layer" button.
        sub = layer_substrate(source="model")
        sub.dispersion_models = [DispersionModel("Cauchy")]
        self.layers: list[Layer] = [sub, layer_air()]
        # Save the Layer objects indexed by widget for trace binding
        self._layer_widgets: list[dict] = []

        # Cache the refractiveindex DB tree (lazy, only when DB picker is shown)
        self._db_tree: dict | None = None

        # Wavelength range + linked energy range + n_points
        self.range = Range()
        self.wl_min_var: tk.StringVar | None = None
        self.wl_max_var: tk.StringVar | None = None
        self.e_min_var: tk.StringVar | None = None
        self.e_max_var: tk.StringVar | None = None
        self.n_points_var = tk.StringVar(value="200")
        self._syncing_range = False
        self.last_wl: np.ndarray | None = None
        self.last_psi: np.ndarray | None = None
        self.last_delta: np.ndarray | None = None
        self.last_aoi: float = 70.0

        # X-axis unit for plots: 'wavelength' (nm) or 'energy' (eV)
        self.x_unit_var = tk.StringVar(value='wavelength')
        self.eps2_yscale_var = tk.StringVar(value='linear')   # 'linear' | 'log'
        # Cache the energy array so toggling unit doesn't re-compute
        self._last_energy = None

        # Debounced auto-regen (re-plot plots when a parameter changes)
        self._auto_regen_after_id = None
        self._auto_regen_delay_ms = 250

        self._build_widgets()

    # ----- widget build -----
    def _build_widgets(self) -> None:
        # Top: range + AOI + buttons
        top = ttk.Frame(self.frame)
        top.pack(side="top", fill="x", padx=4, pady=4)

        # Row 0: wl range + energy range (linked) + n_points + AOI
        ttk.Label(top, text="wl/nm").grid(row=0, column=0, padx=2)
        self.wl_min_var = tk.StringVar(value=str(self.range.wl_min_nm))
        self.wl_max_var = tk.StringVar(value=str(self.range.wl_max_nm))
        ttk.Entry(top, textvariable=self.wl_min_var, width=8).grid(row=0, column=1, padx=2)
        ttk.Entry(top, textvariable=self.wl_max_var, width=8).grid(row=0, column=2, padx=2)

        ttk.Label(top, text="E/eV").grid(row=0, column=3, padx=2)
        self.e_min_var = tk.StringVar(value=f"{self.range.e_max_eV:.4g}")
        self.e_max_var = tk.StringVar(value=f"{self.range.e_min_eV:.4g}")
        ttk.Entry(top, textvariable=self.e_min_var, width=7).grid(row=0, column=4, padx=2)
        ttk.Entry(top, textvariable=self.e_max_var, width=7).grid(row=0, column=5, padx=2)

        ttk.Label(top, text="N pts").grid(row=0, column=6, padx=2)
        ttk.Entry(top, textvariable=self.n_points_var, width=5).grid(row=0, column=7, padx=2)

        ttk.Label(top, text="AOI/deg").grid(row=0, column=8, padx=2)
        self.aoi_var = tk.StringVar(value="70")
        ttk.Entry(top, textvariable=self.aoi_var, width=6).grid(row=0, column=9, padx=2)

        ttk.Button(top, text="Generate", command=self._on_generate).grid(
            row=0, column=10, padx=8
        )
        ttk.Button(top, text="Export CSV", command=self._on_export_csv).grid(
            row=0, column=11, padx=2
        )
        ttk.Button(top, text="Export diagram", command=self._on_export_diagram).grid(
            row=0, column=12, padx=2
        )

        # Link wl <-> energy ranges (mirror of legacy _sync_range_from_*)
        self.wl_min_var.trace_add("write", lambda *_: self._on_wl_or_e_change("wl"))
        self.wl_max_var.trace_add("write", lambda *_: self._on_wl_or_e_change("wl"))
        self.e_min_var.trace_add("write", lambda *_: self._on_wl_or_e_change("e"))
        self.e_max_var.trace_add("write", lambda *_: self._on_wl_or_e_change("e"))

        # Middle: layer list (left) + plot (right)
        middle = ttk.Frame(self.frame)
        middle.pack(side="top", fill="both", expand=True, padx=4, pady=4)

        # Layer stack panel (left) -- set a minimum width so ParamRow
        # value/lb/ub entries don't get truncated. We use a tk.Frame
        # wrapper (which has minsize) around the ttk.Frame content.
        # Match the fit panel's 430 px width so the same row widths fit
        # comfortably across both panels.
        left_outer = tk.Frame(middle, width=_left_panel_width(self.screen_width), height=1)
        left_outer.pack(side="left", fill="y", padx=4, ipadx=4)
        left_outer.pack_propagate(False)  # honour the explicit width
        left = ttk.Frame(left_outer)
        left.pack(side="top", fill="both", expand=True)

        # Diagram canvas
        self.diagram_canvas = tk.Canvas(
            left,
            width=300,
            height=280,
            bg="white",
            highlightthickness=1,
            highlightbackground="gray",
        )
        self.diagram_canvas.pack(side="top", padx=2, pady=2)

        # Add/remove layer buttons
        btns = ttk.Frame(left)
        btns.pack(side="top", fill="x", padx=2, pady=2)
        ttk.Button(btns, text="+ Middle layer", command=self._on_add_layer).pack(
            side="left", padx=2
        )
        ttk.Button(btns, text="- Remove", command=self._on_remove_layer).pack(
            side="left", padx=2
        )
        ttk.Button(
            btns, text="Import oscillators (CSV)",
            command=self._action_import_oscillators_csv,
        ).pack(side="left", padx=2)

        # Layer widgets container (scrollable so many oscillators fit)
        # make_scrollable_frame returns (inner, scrollbar). The inner
        # frame is already packed inside the canvas; we just need to
        # expose its parent container for re-packing at the call site.
        self.layer_panel, self._layer_scrollbar = make_scrollable_frame(left)
        self.layer_panel_container = self._layer_scrollbar.master
        self.layer_panel_container.pack(side="top", fill="both", expand=True, padx=2, pady=2)

        # Plot area (right)
        right = ttk.Frame(middle)
        right.pack(side="left", fill="both", expand=True, padx=4)
        # X-axis unit toggle bar (above plot tabs)
        xbar = ttk.Frame(right)
        xbar.pack(side="top", fill="x", padx=2, pady=2)
        ttk.Label(xbar, text="X axis:").pack(side="left", padx=2)
        ttk.Radiobutton(
            xbar, text="wavelength (nm)", variable=self.x_unit_var,
            value="wavelength", command=self._on_x_unit_change,
        ).pack(side="left", padx=2)
        ttk.Radiobutton(
            xbar, text="energy (eV)", variable=self.x_unit_var,
            value="energy", command=self._on_x_unit_change,
        ).pack(side="left", padx=2)
        # eps2 Y-axis scale toggle (next to x-axis toggle)
        ttk.Label(xbar, text="eps2 Y:").pack(side="left", padx=(12, 2))
        ttk.Radiobutton(
            xbar, text="linear", variable=self.eps2_yscale_var,
            value="linear", command=self._on_x_unit_change,
        ).pack(side="left", padx=2)
        ttk.Radiobutton(
            xbar, text="log", variable=self.eps2_yscale_var,
            value="log", command=self._on_x_unit_change,
        ).pack(side="left", padx=2)
        self.plot_tabs = ttk.Notebook(right)
        self.plot_tabs.pack(fill="both", expand=True)
        self._init_plot_tabs()

        self._render_layer_widgets()
        self._refresh_diagram()

    def _init_plot_tabs(self) -> None:
        # Plot 1: Psi, Delta
        self.plot_pd_frame = ttk.Frame(self.plot_tabs)
        self.plot_tabs.add(self.plot_pd_frame, text="Psi, Delta")
        self.fig_pd = Figure(figsize=(6, 5), dpi=100)
        self.ax_psi = self.fig_pd.add_subplot(211)
        self.ax_delta = self.fig_pd.add_subplot(212, sharex=self.ax_psi)
        self.canvas_pd, _ = embed_matplotlib(self.plot_pd_frame, self.fig_pd)


        # Plot 2: n, k
        self.plot_nk_frame = ttk.Frame(self.plot_tabs)
        self.plot_tabs.add(self.plot_nk_frame, text="n, k")
        self.fig_nk = Figure(figsize=(6, 5), dpi=100)
        self.ax_n = self.fig_nk.add_subplot(211)
        self.ax_k = self.fig_nk.add_subplot(212, sharex=self.ax_n)
        self.canvas_nk, _ = embed_matplotlib(self.plot_nk_frame, self.fig_nk)

        # Plot 3: eps
        self.plot_eps_frame = ttk.Frame(self.plot_tabs)
        self.plot_tabs.add(self.plot_eps_frame, text="epsilon")
        self.fig_eps = Figure(figsize=(6, 5), dpi=100)
        self.ax_eps1 = self.fig_eps.add_subplot(211)
        self.ax_eps2 = self.fig_eps.add_subplot(212, sharex=self.ax_eps1)
        self.canvas_eps, _ = embed_matplotlib(self.plot_eps_frame, self.fig_eps)

    # ----- debounced auto-regen (live plot updates) -----

    def _schedule_auto_regen(self) -> None:
        """Schedule a debounced _do_auto_regen() call.

        Cancels any pending regen; schedules a new one in 250 ms. This
        keeps the GUI responsive while typing in ParamRow entries
        (no regen per keystroke) but still gives live-ish updates.
        """
        if self._auto_regen_after_id is not None:
            with contextlib.suppress(Exception):
                self.frame.after_cancel(self._auto_regen_after_id)
        self._auto_regen_after_id = self.frame.after(
            self._auto_regen_delay_ms, self._do_auto_regen,
        )

    def _do_auto_regen(self) -> None:
        """Called by the debounce timer: regenerate plots (no messagebox)."""
        self._auto_regen_after_id = None
        if self.last_wl is None:
            return  # never generated yet; nothing to refresh
        # Re-run the same logic as _on_generate but with last_wl/last_aoi
        with contextlib.suppress(Exception):
            self._plot_at(self.last_wl, self.last_aoi)

    # ----- x-axis unit helpers -----

    def _x_axis(self) -> tuple:
        """Return (x_array, xlabel) for the current plot-unit setting.

        Uses the cached self.last_wl (nm) and self._last_energy (eV).
        When self.last_wl is None, returns empty arrays + a placeholder label
        (no plot will be drawn in that state).
        """
        import numpy as _np
        if self.last_wl is None:
            return _np.array([]), ""
        if self.x_unit_var.get() == "energy":
            return self._last_energy, "energy (eV)"
        return self.last_wl, "wavelength (nm)"

    def _on_x_unit_change(self) -> None:
        """Called when the user toggles wavelength/energy radio buttons."""
        if self.last_wl is None:
            return  # no data yet; nothing to redraw
        with contextlib.suppress(Exception):
            self._plot_at(self.last_wl, self.last_aoi)

    def _plot_at(self, wl, aoi) -> None:
        """Plot (Psi, Delta), (n, k), (eps) for the given wl / aoi without
        regenerating data. Skips silently on errors (e.g. invalid params
        mid-edit). The structure is rebuilt from self.layers each time.
        """
        try:
            struct = self._build_structure()
        except ValueError:
            return  # structure invalid (e.g. removed substrate); skip
        try:
            wl_out, psi, delta = generate(struct, aoi, wl)
        except Exception:
            return
        # Cache so subsequent _do_auto_regen() uses these
        self.last_wl = wl_out
        self._last_energy = 1240.0 / wl_out  # mirror cache for x-axis toggle
        self.last_psi = psi
        self.last_delta = delta
        # Pick x values per current unit
        x, xlabel = self._x_axis()
        # Psi/Delta
        self.ax_psi.clear()
        self.ax_delta.clear()
        self.ax_psi.plot(x, psi, 'b-')
        self.ax_psi.set_ylabel('Psi (deg)')
        self.ax_psi.grid(True)
        self.ax_delta.plot(x, delta, 'r-')
        self.ax_delta.set_ylabel('Delta (deg)')
        self.ax_delta.set_xlabel(xlabel)
        self.ax_delta.grid(True)
        self.fig_pd.tight_layout()
        self.canvas_pd.draw()
        # n, k (per layer, skip air ambient)
        self.ax_n.clear()
        self.ax_k.clear()
        for layer in self.layers:
            if layer.is_ambient:
                continue
            try:
                eps1, eps2, n, k = layer_epsilon(layer, wl_out)
                self.ax_n.plot(x, np.atleast_1d(n), label=layer.name)
                self.ax_k.plot(x, np.atleast_1d(k), label=layer.name)
            except Exception:
                pass
        if self.ax_n.get_legend_handles_labels()[0]:
            self.ax_n.set_ylabel('n')
            self.ax_n.legend(loc='best', fontsize=8)
            self.ax_n.grid(True)
        else:
            self.ax_n.set_ylabel('n')
            self.ax_n.grid(True)
        if self.ax_k.get_legend_handles_labels()[0]:
            self.ax_k.set_ylabel('k')
            self.ax_k.set_xlabel(xlabel)
            self.ax_k.legend(loc='best', fontsize=8)
            self.ax_k.grid(True)
        else:
            self.ax_k.set_ylabel('k')
            self.ax_k.set_xlabel(xlabel)
            self.ax_k.grid(True)
        self.fig_nk.tight_layout()
        self.canvas_nk.draw()
        # eps (per layer, skip air ambient)
        self.ax_eps1.clear()
        self.ax_eps2.clear()
        for layer in self.layers:
            if layer.is_ambient:
                continue
            try:
                eps1, eps2, _, _ = layer_epsilon(layer, wl_out)
                self.ax_eps1.plot(x, np.atleast_1d(eps1), label=layer.name)
                self.ax_eps2.plot(x, np.atleast_1d(eps2), label=layer.name)
            except Exception:
                pass
        if self.ax_eps1.get_legend_handles_labels()[0]:
            self.ax_eps1.set_ylabel('eps1')
            self.ax_eps1.legend(loc='best', fontsize=8)
            self.ax_eps1.grid(True)
        else:
            self.ax_eps1.set_ylabel('eps1')
            self.ax_eps1.grid(True)
        if self.ax_eps2.get_legend_handles_labels()[0]:
            self.ax_eps2.set_ylabel('eps2')
            self.ax_eps2.set_xlabel(xlabel)
            self.ax_eps2.legend(loc='best', fontsize=8)
            self.ax_eps2.grid(True)
        else:
            self.ax_eps2.set_ylabel('eps2')
            self.ax_eps2.set_xlabel(xlabel)
            self.ax_eps2.grid(True)
        # Apply eps2 Y-axis scale (linear/log) from toggle.
        # `nonpositive='clip'` lets matplotlib handle eps2=0/negative
        # without crashing (clamps to small positive for log).
        try:
            self.ax_eps2.set_yscale(
                self.eps2_yscale_var.get(),
                nonpositive='clip' if self.eps2_yscale_var.get() == 'log' else 'mask',
            )
        except (ValueError, TypeError):
            # Fallback for older matplotlib without nonpositive kwarg
            self.ax_eps2.set_yscale(self.eps2_yscale_var.get())
        self.fig_eps.tight_layout()
        self.canvas_eps.draw()

    # ----- per-layer widgets -----
    def _render_layer_widgets(self) -> None:
        # Clear existing
        for child in list(self.layer_panel.winfo_children()):
            child.destroy()
        self._layer_widgets.clear()

        for idx, layer in enumerate(self.layers):
            frame = ttk.LabelFrame(self.layer_panel, text=f"[{idx}] {layer.name}")
            frame.pack(side="top", fill="x", padx=2, pady=2)

            # Top row: source picker + thickness + name
            row = ttk.Frame(frame)
            row.pack(side="top", fill="x", padx=2, pady=2)

            # Ambient layer (air) is fixed: n=1, k=0. Show but disable the picker.
            if layer.is_ambient:
                ttk.Label(row, text="RI source:").pack(side="left", padx=2)
                ttk.Label(row, text="air (fixed)", foreground="gray").pack(side="left", padx=2)
            else:
                picker = SourcePicker(row, on_change=lambda s, _idx=idx: self._on_source_change(_idx, s))
                picker.pack(side="left", padx=2)
                picker.var.set(layer.source)

            ttk.Label(row, text="  name:").pack(side="left", padx=2)
            name_var = tk.StringVar(value=layer.name)
            ttk.Entry(row, textvariable=name_var, width=10).pack(side="left", padx=2)
            name_var.trace_add("write", lambda *_, _idx=idx, _v=name_var: self._on_name_change(_idx, _v.get()))

            ttk.Label(row, text="  t/A:").pack(side="left", padx=2)
            # Substrate has thickness_param=None (semi-inf). Display "inf" and disable.
            if layer.is_substrate or layer.is_ambient or layer.thickness_param is None:
                thick_var = tk.StringVar(value="inf")
                thick_entry = ttk.Entry(
                    row, textvariable=thick_var, width=8, state="disabled",
                )
                thick_entry.pack(side="left", padx=2)
            else:
                thick_var = tk.StringVar(value=f"{layer.thickness:.0f}")
                thick_entry = ttk.Entry(row, textvariable=thick_var, width=8)
                thick_entry.pack(side="left", padx=2)
                def make_thick_callback(_idx=idx, _var=thick_var):
                    def callback(*_):
                        try:
                            new_t = float(_var.get())
                            if self.layers[_idx].thickness_param is not None:
                                self.layers[_idx].thickness_param.value = new_t
                                self.layers[_idx].thickness = new_t
                                self._refresh_diagram()
                        except ValueError:
                            pass
                    return callback
                thick_var.trace_add("write", make_thick_callback())

            # DispersionModelCard(s) -- for model source AND for csv_osi
            # when its dispersion_models are populated (csv/db/mixed
            # have their own per-source widgets).
            card_frame = ttk.Frame(frame)
            card_frame.pack(side="top", fill="x", padx=2, pady=2)
            cards = []
            if layer.source == "model":
                for dm in layer.dispersion_models:
                    card = self._build_dispersion_card(card_frame, dm, idx, dm_idx=len(cards))
                    cards.append(card)
            elif layer.source == "csv_osi" and layer.dispersion_models:
                # csv_osi: oscillators imported from the CSV are cached
                # into dispersion_models by _on_csv_osi_path_changed.
                # Render them as editable cards so the user can see /
                # tweak what got imported. Until the path is set /
                # readable, dispersion_models is empty and no cards
                # show (consistent with the fitter panel).
                for dm_idx, dm in enumerate(layer.dispersion_models):
                    card = self._build_dispersion_card(card_frame, dm, idx, dm_idx=dm_idx)
                    cards.append(card)

            # Source-specific settings (csv path, db picker, mixed vf_B)
            source_frame = ttk.Frame(frame)
            source_frame.pack(side="top", fill="x", padx=2, pady=2)
            build_source_settings(
                source_frame, layer, idx,
                db_tree_provider=lambda: self._get_db_tree(),
                on_csv_osi_path_changed=self._on_csv_osi_path_changed,
            )

            # "Add dispersion" button
            if layer.source == "model":
                ttk.Button(
                    card_frame,
                    text="+ Dispersion",
                    command=lambda _idx=idx: self._on_add_dispersion(_idx),
                ).pack(side="left", padx=2)

            entry = {
                "frame": frame,
                "name_var": name_var,
                "thick_var": thick_var,
                "cards": cards,
                "card_frame": card_frame,
                "source_frame": source_frame,
            }
            if not layer.is_ambient:
                entry["picker"] = picker
            self._layer_widgets.append(entry)

    def _build_dispersion_card(self, parent, dm: DispersionModel, layer_idx: int, dm_idx: int) -> DispersionModelCard:
        def on_kind_change(new_kind: str):
            dm.kind = new_kind
            # Re-create params from preset
            preset = DISPERSION_PRESETS[new_kind]
            dm.param_dict.clear()
            from refnx.analysis import Parameter
            for pname, (val, bounds) in preset.items():
                dm.param_dict[pname] = Parameter(
                    value=val, vary=True, bounds=bounds, name=f"{new_kind}_{pname}",
                )
            self._render_layer_widgets()
            self._refresh_diagram()
            # Force re-plot so the user sees the updated n/k/eps right away.
            # (ParamRow value traces trigger auto-regen, but switching
            # the kind itself doesn't fire a value trace.)
            if self.last_wl is not None:
                with contextlib.suppress(Exception):
                    self._plot_fit()  # reuses cached last_wl/last_aoi

        def on_remove():
            self.layers[layer_idx].dispersion_models.pop(dm_idx)
            self._render_layer_widgets()
            self._refresh_diagram()

        def on_param_change(pname, value):
            # Write the new value back into the underlying refnx.Parameter
            # so layer_epsilon / forward_psi_delta pick it up.
            if pname in dm.param_dict:
                dm.param_dict[pname].value = float(value)
            # Refresh the layer diagram AND schedule a debounced auto-regen
            # (re-plot Psi/Delta, n/k, eps) so the user sees live updates.
            self._refresh_diagram()
            self._schedule_auto_regen()

        card = DispersionModelCard(
            parent,
            kind=dm.kind,
            on_kind_change=on_kind_change,
            on_remove=on_remove,
            on_param_change=on_param_change,
        )
        # Sync widget values to the current dm.param_dict values. Without
        # this, re-rendering after +Dispersion or on_kind_change shows
        # the DISPERSION_PRESETS defaults in the Entry widgets, even
        # though dm.param_dict holds the real (user-modified) values.
        # set_values uses the v0.4.1 _syncing_to_gui flag, but here we
        # set values DIRECTLY on each ParamRow (bypassing the trace)
        # to avoid the on_param_change callback writing back to dm.
        for pname, param in dm.param_dict.items():
            if pname in card._param_rows:
                card._param_rows[pname].val_var.set(f"{param.value:.6g}")
        card.pack(side="top", fill="x", padx=2, pady=2)
        return card

    def _on_source_change(self, layer_idx: int, new_source: str) -> None:
        if 0 <= layer_idx < len(self.layers):
            layer = self.layers[layer_idx]
            if layer.source == new_source:
                return
            layer.source = new_source
            # Initialize per-source defaults so build_ri() doesn't fail.
            if new_source == "model":
                if not layer.dispersion_models:
                    layer.dispersion_models = [DispersionModel("Cauchy")]
            elif new_source == "csv":
                # csv uses csv_path, not DispersionModel -> clear the list.
                layer.dispersion_models = []
                if not layer.csv_path:
                    layer.csv_path = ""
            elif new_source == "csv_osi":
                # csv_osi loads oscillators from an oscillator-parameter CSV
                # into dispersion_models (via read_osi_csv on first build).
                layer.dispersion_models = []
                if not layer.csv_osi_path:
                    layer.csv_osi_path = ""
                # If a path is already set (e.g. loaded from a YAML stack),
                # populate immediately so the user sees the imported
                # oscillators as cards rather than waiting until the next
                # build / fit. _on_csv_osi_path_changed handles the
                # empty-path case by clearing and falling through below.
                if layer.csv_osi_path:
                    self._on_csv_osi_path_changed(layer)
                    self._refresh_diagram()
                    return
            elif new_source == "db":
                layer.dispersion_models = []
                if not layer.db_shelf:
                    layer.db_shelf = "main"
                if not layer.db_book:
                    layer.db_book = ""
                if not layer.db_page:
                    layer.db_page = ""
            elif new_source == "mixed":
                # mixed uses sub_a / sub_b (each a Layer with DispersionModel);
                # the parent's dispersion_models list is unused.
                layer.dispersion_models = []
                from se_ellipsometry.core.ema import init_mixed

                if layer.sub_a is None or layer.sub_b is None:
                    init_mixed(layer, vf_B=layer.vf_B or 0.30)
            self._render_layer_widgets()
            self._refresh_diagram()

    def _on_csv_osi_path_changed(self, layer: Layer) -> None:
        """Reload oscillators from ``layer.csv_osi_path`` and re-render cards.

        Mirrors ``FitterTab._on_csv_osi_path_changed`` so the two tabs
        stay consistent. See that method's docstring for the full
        behavior contract (empty / valid / invalid path handling, never
        raises). Generator's card re-render uses
        ``_render_layer_widgets`` and then ``_refresh_diagram`` so the
        stack diagram reflects the new oscillator set.

        Note: GeneratorTab has no log surface (unlike FitterTab which
        has ``self.log`` -> an output Text widget). Failures are
        therefore silent here -- the visible signal is "no cards
        appeared". Build_ri will also raise downstream if the path is
        still bad when the user hits Generate, surfacing the issue in
        the spectrum-generation error path.
        """
        from se_ellipsometry.io.csv_io import read_osi_csv

        path = layer.csv_osi_path
        if not path:
            layer.dispersion_models = []
            self._render_layer_widgets()
            return
        try:
            models = read_osi_csv(path)
        except Exception:
            # FileNotFoundError, malformed CSV, missing required columns,
            # etc. Empty list on any failure -- GeneratorTab has no log
            # surface; see docstring above.
            layer.dispersion_models = []
            self._render_layer_widgets()
            return
        layer.dispersion_models = models
        self._render_layer_widgets()

    # ----- source-specific widgets: see build_source_settings() in shared_widgets -----

    def _get_db_tree(self) -> dict:
        if self._db_tree is None:
            from se_ellipsometry.io.refractiveindex_db import scan_database

            self._db_tree = scan_database() or {}
        return self._db_tree

    def _on_name_change(self, layer_idx: int, new_name: str) -> None:
        if 0 <= layer_idx < len(self.layers):
            self.layers[layer_idx].name = new_name
            self._refresh_diagram()

    def _on_add_dispersion(self, layer_idx: int) -> None:
        if 0 <= layer_idx < len(self.layers):
            self.layers[layer_idx].dispersion_models.append(DispersionModel("Lorentz"))
            self._render_layer_widgets()
            self._refresh_diagram()
            # Re-plot so the user sees the new oscillator in n/k/eps.
            if getattr(self, 'last_wl', None) is not None:
                with contextlib.suppress(Exception):
                    self._plot_fit()

    def _on_add_layer(self) -> None:
        # Insert a new middle layer before ambient
        new = Layer(name=f"layer{len(self.layers)}", source="model")
        new.dispersion_models = [DispersionModel("Cauchy")]
        # Insert before the last (ambient) layer
        self.layers.insert(len(self.layers) - 1, new)
        self._render_layer_widgets()
        self._refresh_diagram()

    def _on_remove_layer(self) -> None:
        # Remove the second-to-last (a middle layer) if any
        if len(self.layers) > 2:  # substrate + at least one middle + ambient
            idx = len(self.layers) - 2
            self.layers.pop(idx)
            self._render_layer_widgets()
            self._refresh_diagram()

    def _action_import_oscillators_csv(self) -> None:
        """Load oscillators from a CSV exported by the eps-fit dialog.

        Replaces the substrate's `dispersion_models` after a confirmation
        if existing oscillators are present.
        """
        from se_ellipsometry.gui.shared_widgets import (
            import_oscillators_to_layer,
            pick_oscillator_csv,
        )

        if not self.layers or not self.layers[0].is_substrate:
            messagebox.showwarning("No substrate", "No substrate layer found.")
            return
        sub = self.layers[0]
        if sub.source != "model":
            ok = messagebox.askokcancel(
                "Switch substrate to model source?",
                "The substrate source is not 'model'. Importing oscillators "
                "will switch it to 'model' and replace its dispersion.",
            )
            if not ok:
                return
            sub.source = "model"
        if sub.dispersion_models and any(
            m.param_dict for m in sub.dispersion_models
        ):
            ok = messagebox.askokcancel(
                "Replace substrate oscillators?",
                f"Substrate currently has {len(sub.dispersion_models)} "
                "oscillator(s). Importing from CSV will replace them. "
                "Continue?",
            )
            if not ok:
                return
        path = pick_oscillator_csv(self.frame)
        if not path:
            return
        try:
            n = import_oscillators_to_layer(sub, path)
        except Exception as e:
            messagebox.showerror("Import failed", str(e))
            return
        self._render_layer_widgets()
        self._refresh_diagram()
        messagebox.showinfo(
            "Import complete",
            f"Imported {n} oscillator(s) into substrate from:\n{path}",
        )

    def _refresh_diagram(self) -> None:
        with contextlib.suppress(Exception):
            draw_stack_diagram(self.diagram_canvas, self.layers)

    # ----- wl <-> energy range sync -----

    def _on_wl_or_e_change(self, src: str) -> None:
        """Bidirectional wl <-> energy sync with recursion guard."""
        if self._syncing_range:
            return
        self._syncing_range = True
        try:
            if src == "wl":
                try:
                    wl_min = float(self.wl_min_var.get())
                    wl_max = float(self.wl_max_var.get())
                except ValueError:
                    return
                if wl_min > 0 and wl_max > 0:
                    self.e_max_var.set(f"{1240.0 / wl_min:.4g}")
                    self.e_min_var.set(f"{1240.0 / wl_max:.4g}")
            else:
                try:
                    e_min = float(self.e_min_var.get())
                    e_max = float(self.e_max_var.get())
                except ValueError:
                    return
                if e_min > 0 and e_max > 0:
                    self.wl_max_var.set(f"{1240.0 / e_min:.4g}")
                    self.wl_min_var.set(f"{1240.0 / e_max:.4g}")
        finally:
            self._syncing_range = False

    # ----- generate -----
    def _build_structure(self) -> Structure:
        # Sync widget values to layer.thickness_param before building
        for w in self._layer_widgets:
            try:
                float(w["thick_var"].get())
                if self.layers[w.get("idx", 0)]:
                    pass
            except (ValueError, IndexError):
                pass
        # Build structure: ensure exactly one is_substrate and one is_ambient
        s = Structure(self.layers)
        return s

    def _on_generate(self) -> None:
        try:
            wl_min = float(self.wl_min_var.get())
            wl_max = float(self.wl_max_var.get())
            aoi = float(self.aoi_var.get())
            n_pts = int(float(self.n_points_var.get()))
            if n_pts < 10:
                n_pts = 10
        except ValueError:
            messagebox.showerror("Error", "Wavelength / AOI / N points must be numeric")
            return
        if wl_min >= wl_max:
            messagebox.showerror("Error", "wl_min must be < wl_max")
            return
        try:
            self._build_structure()
        except ValueError as e:
            messagebox.showerror("Error", str(e))
            return

        # Run DB range check (advisory only -- the build_ri path handles out-of-range)
        wl = np.linspace(wl_min, wl_max, n_pts)
        warnings = check_db_ranges(self.layers, wl)
        if warnings:
            messagebox.showwarning(
                "DB range warning",
                "\n\n".join(warnings) + "\n\nProceeding with fallback (n=1, k=0).",
            )

        # Cache AOI for export + live update; _plot_at does the work.
        self.last_aoi = aoi
        self._plot_at(wl, aoi)

    def _on_export_csv(self) -> None:
        if self.last_wl is None:
            messagebox.showwarning("No data", "Run Generate first")
            return
        path = pick_save_path(self.frame, default_name="synth.csv")
        if not path:
            return
        try:
            # Per user request: only the 4 measurement columns
            # (wavelength, AOI, Psi, Delta). The energy column is
            # trivially derived from wavelength and adds noise when
            # downstream tools re-read the file.
            write_se_csv(
                path, self.last_wl,
                np.full_like(self.last_wl, self.last_aoi),
                self.last_psi, self.last_delta,
            )
            messagebox.showinfo("Exported", f"Saved to {path}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))

    def _on_export_diagram(self) -> None:
        path = pick_save_path(self.frame, default_name="stack.png")
        if not path:
            return
        try:
            render_diagram_matplotlib(self.layers, path)
            messagebox.showinfo("Exported", f"Saved diagram to {path}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))


__all__ = ["GeneratorTab"]
