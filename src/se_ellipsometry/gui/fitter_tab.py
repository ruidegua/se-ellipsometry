"""gui/fitter_tab -- Tk tab for fitting Psi/Delta data.

Phase 4: implements the Fit tab using the new package API.

This is a from-scratch rebuild (not a verbatim copy of the legacy
SE_GUIFit). It uses the new `se_ellipsometry` package primitives
(Layer, Structure, fit, fit_de, read_se_csv) directly.

Widget layout (left to right):
    [Layer stack panel]    [Plot + results]
    - load CSV
    - multi-layer model
    - fit button
    - 3-plot panel: data vs fit (Psi, Delta), residuals
    - results table (per-parameter value + 1-sigma)
"""

from __future__ import annotations

import contextlib
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.figure import Figure

from se_ellipsometry.core.layer import DispersionModel, Layer, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import FitResult, fit, fit_de
from se_ellipsometry.gui.shared_widgets import (
    DispersionModelCard,
    SourcePicker,
    build_source_settings,
    embed_matplotlib,
    make_scrollable_frame,
    pick_csv_file,
)
from se_ellipsometry.gui.stack_diagram import draw_stack_diagram
from se_ellipsometry.io.csv_io import read_se_csv
from se_ellipsometry.optics.se_forward import forward_psi_delta


class FitterTab:
    """Tab 2: load Psi/Delta data, build a model, fit, view results."""

    def __init__(self, parent: tk.Misc):
        self.frame = ttk.Frame(parent)

        # Default: bare substrate (semi-inf Cauchy) + air. User can add middle layers.
        sub = layer_substrate(source="model")
        sub.dispersion_models = [DispersionModel("Cauchy")]
        self.layers: list[Layer] = [sub, layer_air()]
        self._layer_widgets: list[dict] = []

        # Cache the refractiveindex DB tree (lazy)
        self._db_tree: dict | None = None

        # Data
        self.wl: np.ndarray | None = None
        self.psi_meas: np.ndarray | None = None
        self.delta_meas: np.ndarray | None = None
        self.aoi: float = 70.0
        self.last_aoi_arr: np.ndarray | None = None
        self.last_struct: Structure | None = None
        self.last_result: FitResult | None = None

        # Debounced live update (re-predict + re-plot on param change)
        self._auto_regen_after_id: str | None = None
        self._auto_regen_delay_ms: int = 250

        self._build_widgets()

    def _get_db_tree(self) -> dict:
        if self._db_tree is None:
            from se_ellipsometry.io.refractiveindex_db import scan_database

            self._db_tree = scan_database() or {}
        return self._db_tree

    def _build_widgets(self) -> None:
        # Top: load + fit + status
        top = ttk.Frame(self.frame)
        top.pack(side="top", fill="x", padx=4, pady=4)

        ttk.Button(top, text="Load CSV", command=self._on_load_csv).grid(row=0, column=0, padx=2)
        ttk.Button(top, text="Fit", command=self._on_fit).grid(row=0, column=1, padx=2)
        ttk.Button(top, text="Fit (DE)", command=self._on_fit_de).grid(row=0, column=2, padx=2)
        ttk.Button(top, text="Invert Psi,Delta", command=self._on_invert_to_nk).grid(row=0, column=3, padx=2)
        ttk.Button(top, text="Fit epsilon", command=self._on_fit_epsilon_analytic).grid(row=0, column=4, padx=2)
        self.status_var = tk.StringVar(value="No data")
        ttk.Label(top, textvariable=self.status_var, foreground="blue").grid(
            row=0, column=5, padx=8, sticky="w"
        )

        # Body: layer panel (left) + plot area (right)
        body = ttk.Frame(self.frame)
        body.pack(side="top", fill="both", expand=True, padx=4, pady=4)

        # Layer panel (left) -- set a minimum width so ParamRow
        # value/lb/ub entries don't get truncated. We use a tk.Frame
        # wrapper (which has minsize) around the ttk.Frame content.
        left_outer = tk.Frame(body, width=380, height=1)
        left_outer.pack(side="left", fill="y", padx=4, ipadx=4)
        left_outer.pack_propagate(False)
        left = ttk.Frame(left_outer)
        left.pack(side="top", fill="both", expand=True)

        self.diagram_canvas = tk.Canvas(
            left, width=220, height=220, bg="white",
            highlightthickness=1, highlightbackground="gray",
        )
        self.diagram_canvas.pack(side="top", padx=2, pady=2)

        btns = ttk.Frame(left)
        btns.pack(side="top", fill="x", padx=2, pady=2)
        ttk.Button(btns, text="+ Middle layer", command=self._on_add_layer).pack(side="left", padx=2)
        ttk.Button(btns, text="- Remove", command=self._on_remove_layer).pack(side="left", padx=2)

        # Layer widgets container (scrollable so many oscillators fit)
        # make_scrollable_frame now uses Text + window_create internally
        # for reliable scrollregion tracking.
        self.layer_panel, _layer_text, _layer_scrollbar = make_scrollable_frame(left)
        # _layer_text.master is the wrapping ttk.Frame (the container)
        self.layer_panel_container = _layer_text.master
        self.layer_panel_container.pack(side="top", fill="both", expand=True, padx=2, pady=2)
        # Re-pack the inner frame inside the canvas (required by scrollable pattern)
        self.layer_panel.pack(fill="x")

        # Plot/results area (right)
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=4)

        # Plot tabs (Psi/Delta, residuals)
        self.plot_tabs = ttk.Notebook(right)
        self.plot_tabs.pack(fill="both", expand=True)
        self._init_plot_tabs()

        # Results table at the bottom
        self.results_tree = ttk.Treeview(
            right, columns=("name", "value", "err", "fixed"), show="headings", height=6,
        )
        self.results_tree.heading("name", text="Parameter")
        self.results_tree.heading("value", text="Value")
        self.results_tree.heading("err", text="1-sigma")
        self.results_tree.heading("fixed", text="Fixed")
        self.results_tree.column("name", width=200)
        self.results_tree.column("value", width=120)
        self.results_tree.column("err", width=120)
        self.results_tree.column("fixed", width=80)
        self.results_tree.pack(side="bottom", fill="x", padx=2, pady=2)

        self._render_layer_widgets()
        self._refresh_diagram()

    def _init_plot_tabs(self) -> None:
        self.plot_pd_frame = ttk.Frame(self.plot_tabs)
        self.plot_tabs.add(self.plot_pd_frame, text="Psi, Delta")
        self.fig_pd = Figure(figsize=(6, 5), dpi=100)
        self.ax_psi = self.fig_pd.add_subplot(211)
        self.ax_delta = self.fig_pd.add_subplot(212, sharex=self.ax_psi)
        self.canvas_pd, _ = embed_matplotlib(self.plot_pd_frame, self.fig_pd)

        # Residuals tab
        self.plot_res_frame = ttk.Frame(self.plot_tabs)
        self.plot_tabs.add(self.plot_res_frame, text="Residuals")
        self.fig_res = Figure(figsize=(6, 5), dpi=100)
        self.ax_rpsi = self.fig_res.add_subplot(211)
        self.ax_rdelta = self.fig_res.add_subplot(212, sharex=self.ax_rpsi)
        self.canvas_res, _ = embed_matplotlib(self.plot_res_frame, self.fig_res)

    # ----- layer widgets (same as GeneratorTab; could share, leaving as MVP) -----
    def _render_layer_widgets(self) -> None:
        for child in list(self.layer_panel.winfo_children()):
            child.destroy()
        self._layer_widgets.clear()

        for idx, layer in enumerate(self.layers):
            frame = ttk.LabelFrame(self.layer_panel, text=f"[{idx}] {layer.name}")
            frame.pack(side="top", fill="x", padx=2, pady=2)

            row = ttk.Frame(frame)
            row.pack(side="top", fill="x", padx=2, pady=2)

            # Ambient (air) is fixed: n=1, k=0. No picker.
            if layer.is_ambient:
                ttk.Label(row, text="RI source:").pack(side="left", padx=2)
                ttk.Label(row, text="air (fixed)", foreground="gray").pack(side="left", padx=2)
            else:
                picker = SourcePicker(
                    row, on_change=lambda s, _idx=idx: self._on_source_change(_idx, s),
                )
                picker.pack(side="left", padx=2)
                picker.var.set(layer.source)

            ttk.Label(row, text="  t/A:").pack(side="left", padx=2)
            if layer.thickness_param is None:
                # Substrate or ambient: semi-inf
                thick_var = tk.StringVar(value="inf")
                ttk.Entry(
                    row, textvariable=thick_var, width=8, state="disabled",
                ).pack(side="left", padx=2)
            else:
                thick_var = tk.StringVar(value=f"{layer.thickness:.0f}")
                ttk.Entry(row, textvariable=thick_var, width=8).pack(side="left", padx=2)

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

            cards = []
            card_frame = ttk.Frame(frame)
            card_frame.pack(side="top", fill="x", padx=2, pady=2)
            if layer.source == "model":
                for dm_idx, dm in enumerate(layer.dispersion_models):
                    card = self._build_dispersion_card(card_frame, dm, idx, dm_idx)
                    cards.append(card)

            # Source-specific settings (csv path, db picker, mixed vf_B)
            source_frame = ttk.Frame(frame)
            source_frame.pack(side="top", fill="x", padx=2, pady=2)
            build_source_settings(
                source_frame, layer, idx,
                db_tree_provider=lambda: self._get_db_tree(),
            )

            if layer.source == "model":
                ttk.Button(
                    card_frame, text="+ Dispersion",
                    command=lambda _idx=idx: self._on_add_dispersion(_idx),
                ).pack(side="left", padx=2)

            entry = {
                "frame": frame, "cards": cards, "card_frame": card_frame,
                "source_frame": source_frame,
            }
            if not layer.is_ambient:
                entry["picker"] = picker if not layer.is_ambient else None
            self._layer_widgets.append(entry)

    def _build_dispersion_card(self, parent, dm: DispersionModel, layer_idx: int, dm_idx: int) -> DispersionModelCard:
        def on_kind_change(new_kind: str):
            dm.kind = new_kind
            from se_ellipsometry.core.dispersion import DISPERSION_PRESETS
            preset = DISPERSION_PRESETS[new_kind]
            dm.param_dict.clear()
            from refnx.analysis import Parameter
            for pname, (val, bounds) in preset.items():
                dm.param_dict[pname] = Parameter(
                    value=val, vary=True, bounds=bounds, name=f"{new_kind}_{pname}",
                )
            self._render_layer_widgets()
            # Re-plot so the user sees updated n/k/eps right away.
            if self.last_wl is not None:
                with contextlib.suppress(Exception):
                    self._plot_fit()

        def on_remove():
            self.layers[layer_idx].dispersion_models.pop(dm_idx)
            self._render_layer_widgets()

        def on_param_change(pname: str, value: float):
            # Write the new value back into the underlying refnx.Parameter
            # so that layer_epsilon / forward_psi_delta pick it up.
            if pname in dm.param_dict:
                dm.param_dict[pname].value = float(value)
            self._refresh_diagram()
            self._schedule_auto_regen()

        card = DispersionModelCard(
            parent, kind=dm.kind, on_kind_change=on_kind_change,
            on_remove=on_remove, on_param_change=on_param_change,
        )
        # Sync widget values to current dm.param_dict (see generator_tab)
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
            if new_source == "model" and not layer.dispersion_models:
                layer.dispersion_models = [DispersionModel("Cauchy")]
            self._render_layer_widgets()

    def _on_add_dispersion(self, layer_idx: int) -> None:
        if 0 <= layer_idx < len(self.layers):
            self.layers[layer_idx].dispersion_models.append(DispersionModel("Lorentz"))
            self._render_layer_widgets()
            # Re-plot so the user sees the new oscillator in n/k/eps.
            if getattr(self, "last_wl", None) is not None:
                with contextlib.suppress(Exception):
                    self._plot_fit()

    def _on_add_layer(self) -> None:
        new = Layer(name=f"layer{len(self.layers)}", source="model")
        new.dispersion_models = [DispersionModel("Cauchy")]
        self.layers.insert(len(self.layers) - 1, new)
        self._render_layer_widgets()
        self._refresh_diagram()

    def _on_remove_layer(self) -> None:
        if len(self.layers) > 2:
            self.layers.pop(len(self.layers) - 2)
            self._render_layer_widgets()
            self._refresh_diagram()

    def _refresh_diagram(self) -> None:
        with contextlib.suppress(Exception):
            draw_stack_diagram(self.diagram_canvas, self.layers)

    # ----- debounced live update (re-predict + re-plot, NO re-fit) -----

    def _schedule_auto_regen(self) -> None:
        """Schedule a debounced re-plot of the current best fit."""
        if self._auto_regen_after_id is not None:
            with contextlib.suppress(Exception):
                self.frame.after_cancel(self._auto_regen_after_id)
        self._auto_regen_after_id = self.frame.after(
            self._auto_regen_delay_ms, self._do_auto_regen,
        )

    def _do_auto_regen(self) -> None:
        self._auto_regen_after_id = None
        if self.wl is None or self.last_struct is None:
            return  # nothing loaded / not fit yet
        with contextlib.suppress(Exception):
            self._plot_fit()  # re-uses current last_struct / params

    def _plot_at(self, wl, aoi) -> None:
        """Fitter-side plot helper: re-predict at current params and re-plot.

        Used by the live-update debounce and by the Fitter tab's initial
        _plot_fit(). Recomputes psi_pred / delta_pred at the current layer
        parameter values (no re-fit) and updates the data-vs-fit + residuals
        plots. Errors are silently swallowed (the user is mid-edit).
        """
        self._plot_fit()

        # ----- invert + epsilon-fit tools (ported from legacy SE_GUIFit) -----

    def _require_data(self) -> bool:
        """Return True if data is loaded; else warn + return False."""
        if self.wl is None or self.psi_meas is None or self.delta_meas is None:
            messagebox.showwarning("No data", "Load CSV first")
            return False
        return True

    def _on_invert_to_nk(self) -> None:
        """(v0.6 legacy) Invert Psi,Delta -> n,k,eps1,eps2.

        Detects the Delta sign convention, inverts the bare-substrate
        spectrum, and shows a table of (n, k, eps1, eps2) + peak eps2.
        """
        if not self._require_data():
            return
        from se_ellipsometry.optics.se_inversion import (
            detect_delta_convention,
            invert_dataframe,
        )
        try:
            info = detect_delta_convention(self.psi_meas, self.delta_meas)
            delta_use = info["suggested_delta"] if not info["sign_correct"] else self.delta_meas
            df = invert_dataframe(
                self.psi_meas, delta_use, self.aoi,
                wavelength_nm=self.wl,
            )
        except Exception as e:
            messagebox.showerror("Invert failed", str(e))
            return
        self._last_inverted_df = df
        # Show a summary + table dialog
        win = tk.Toplevel(self.frame)
        win.title("Inverted n, k, eps")
        win.geometry("640x480")
        # Table
        from tkinter import ttk as _ttk
        tree = _ttk.Treeview(
            win, columns=("wl", "n", "k", "eps1", "eps2"), show="headings", height=16,
        )
        for col, w in [("wl", 90), ("n", 90), ("k", 90), ("eps1", 100), ("eps2", 100)]:
            tree.heading(col, text=col)
            tree.column(col, width=w)
        # Show first 200 rows (or all if fewer)
        step = max(1, len(df) // 200)
        for i in range(0, len(df), step):
            r = df.iloc[i]
            tree.insert(
                "", "end",
                values=(
                    f"{r['wavelength_nm']:.1f}", f"{r['n']:.4f}", f"{r['k']:.4f}",
                    f"{r['eps1']:.3f}", f"{r['eps2']:.3f}",
                ),
            )
        tree.pack(side="top", fill="both", expand=True, padx=4, pady=4)
        # Footer with peak info
        i_max = int(df["eps2"].idxmax())
        peak_wl = df.loc[i_max, "wavelength_nm"]
        peak_eps2 = df.loc[i_max, "eps2"]
        ttk.Label(
            win,
            text=(
                f"n range [{df['n'].min():.3f}, {df['n'].max():.3f}], "
                f"k max {df['k'].max():.3f}, "
                f"eps2 peak {peak_eps2:.3f} at {peak_wl:.1f} nm "
                f"({1240.0 / peak_wl:.3f} eV)\n"
                f"Delta sign: {'auto-corrected' if not info['sign_correct'] else 'OK'}"
            ),
        ).pack(side="top", fill="x", padx=4, pady=2)
        # Export button
        def _export():
            from se_ellipsometry.gui.shared_widgets import pick_save_path
            path = pick_save_path(win, default_name="inverted_nk.csv")
            if not path:
                return
            try:
                df.to_csv(path, index=False)
                messagebox.showinfo("Exported", f"Saved to {path}")
            except Exception as e:
                messagebox.showerror("Export failed", str(e))
        ttk.Button(win, text="Export CSV", command=_export).pack(side="bottom", padx=4, pady=4)
        self.status_var.set(
            f"Inverted {len(df)} pts: n [{df['n'].min():.3f}, {df['n'].max():.3f}], "
            f"eps2 peak {peak_eps2:.3f} at {1240.0 / peak_wl:.3f} eV"
        )

    def _on_fit_epsilon_analytic(self) -> None:
        """(v0.9.2 legacy) Fit oscillator models to inverted epsilon.

        Workflow: require data -> invert to (n,k) -> compute eps1/eps2 ->
        open a dialog to choose target (eps2/eps1/both) + oscillator count
        and kind -> run fit_models_to_epsilon* -> show results.
        """
        if not self._require_data():
            return
        # 1. Invert (unless we already have the inverted DataFrame)
        df = getattr(self, "_last_inverted_df", None)
        if df is None:
            from se_ellipsometry.optics.se_inversion import (
                detect_delta_convention,
                invert_dataframe,
            )
            try:
                info = detect_delta_convention(self.psi_meas, self.delta_meas)
                delta_use = info["suggested_delta"] if not info["sign_correct"] else self.delta_meas
                df = invert_dataframe(
                    self.psi_meas, delta_use, self.aoi, wavelength_nm=self.wl,
                )
                self._last_inverted_df = df
            except Exception as e:
                messagebox.showerror("Invert failed", str(e))
                return

        # 2. Dialog: target + oscillators
        win = tk.Toplevel(self.frame)
        win.title("Fit analytic inverted epsilon")
        win.geometry("420x260")
        ttk.Label(win, text="Fit target:").pack(anchor="w", padx=8, pady=(8, 0))
        target_var = tk.StringVar(value="eps2")
        for text, val in [("eps2", "eps2"), ("eps1", "eps1"), ("joint eps1+eps2", "both")]:
            ttk.Radiobutton(win, text=text, variable=target_var, value=val).pack(anchor="w", padx=16)

        ttk.Label(win, text="Number of oscillators:").pack(anchor="w", padx=8, pady=(8, 0))
        n_osc_var = tk.StringVar(value="1")
        ttk.Spinbox(win, from_=1, to=5, textvariable=n_osc_var, width=5).pack(anchor="w", padx=16)

        ttk.Label(win, text="Oscillator kind:").pack(anchor="w", padx=8, pady=(8, 0))
        kind_var = tk.StringVar(value="Lorentz")
        ttk.Combobox(
            win, textvariable=kind_var,
            values=["Lorentz", "Gauss", "TaucLorentz"], state="readonly", width=12,
        ).pack(anchor="w", padx=16)

        err_var = tk.StringVar()
        ttk.Label(win, textvariable=err_var, foreground="red").pack(anchor="w", padx=8, pady=2)

        def _run():
            from se_ellipsometry.optics.se_epsilon import (
                fit_models_to_epsilon,
                fit_models_to_epsilon_both,
            )
            target = target_var.get()
            kind = kind_var.get()
            n_osc = max(1, int(float(n_osc_var.get())))
            wl_arr = df["wavelength_nm"].to_numpy()
            eps2 = df["eps2"].to_numpy()
            eps1 = df["eps1"].to_numpy()
            models = [{"kind": kind} for _ in range(n_osc)]
            try:
                if target == "both":
                    res = fit_models_to_epsilon_both(wl_arr, eps1, eps2, models=models)
                else:
                    data = eps2 if target == "eps2" else eps1
                    res = fit_models_to_epsilon(
                        wl_arr, eps2_data=data if target == "eps2" else None,
                        eps1_data=data if target == "eps1" else None,
                        models=models, target=target,
                    )
            except Exception as e:
                err_var.set(f"Fit failed: {e}")
                return
            # Summarize
            opt = res.get("result")
            len(opt.x) if opt is not None else 0
            cost = float(opt.cost) if opt is not None else float("nan")
            win.destroy()
            self.status_var.set(
                f"Epsilon fit ({target}, {n_osc}x{kind}): nfev={opt.nfev}, cost={cost:.4e}"
            )
            messagebox.showinfo(
                "Epsilon fit",
                f"Fit {n_osc}x{kind} to inverted {target} done.\n"
                f"  cost = {cost:.4e}\n"
                f"  nfev = {opt.nfev if opt is not None else 'N/A'}\n"
                f"  params = {res.get('param_results', [])}"
            )

        ttk.Button(win, text="Run fit", command=_run).pack(pady=8)

    # ----- data -----
    def _on_load_csv(self) -> None:
        path = pick_csv_file(self.frame)
        if not path:
            return
        try:
            df = read_se_csv(path)
        except Exception as e:
            messagebox.showerror("Load failed", str(e))
            return
        self.wl = df["wavelength_nm"].to_numpy()
        self.psi_meas = df["psi_deg"].to_numpy()
        self.delta_meas = df["delta_deg"].to_numpy()
        # AOI: take from first row, or default 70
        if "aoi_deg" in df.columns:
            self.aoi = float(df["aoi_deg"].iloc[0])
        self.last_aoi_arr = np.full_like(self.wl, self.aoi)
        self.status_var.set(
            f"Loaded {len(self.wl)} points from {path.split('/')[-1]}"
        )
        self._plot_measured()

    def _plot_measured(self) -> None:
        if self.wl is None:
            return
        self.ax_psi.clear()
        self.ax_delta.clear()
        self.ax_psi.plot(self.wl, self.psi_meas, "k.", label="meas")
        self.ax_psi.set_ylabel("Psi (deg)")
        self.ax_psi.legend(fontsize=8)
        self.ax_psi.grid(True)
        self.ax_delta.plot(self.wl, self.delta_meas, "k.", label="meas")
        self.ax_delta.set_ylabel("Delta (deg)")
        self.ax_delta.set_xlabel("wavelength (nm)")
        self.ax_delta.legend(fontsize=8)
        self.ax_delta.grid(True)
        self.fig_pd.tight_layout()
        self.canvas_pd.draw()

    def _build_structure(self) -> Structure:
        return Structure(self.layers)

    # ----- fit -----
    def _on_fit(self) -> None:
        if self.wl is None:
            messagebox.showwarning("No data", "Load CSV first")
            return
        try:
            structure = self._build_structure()
        except ValueError as e:
            messagebox.showerror("Error", str(e))
            return
        self.status_var.set("Fitting...")
        self.frame.update()
        try:
            result = fit(structure, self.wl, self.psi_meas, self.delta_meas, aoi=self.aoi)
        except Exception as e:
            messagebox.showerror("Fit failed", str(e))
            self.status_var.set("Fit failed")
            return
        self.last_result = result
        self.last_struct = structure
        self.status_var.set(
            f"Fit: RMSE Psi={result.rmse_psi:.3e}, Delta={result.rmse_delta:.3e}, "
            f"chi2_red={result.chi2_red:.3e}, {result.verdict}"
        )
        self._plot_fit()
        self._populate_results_table()

    def _on_fit_de(self) -> None:
        if self.wl is None:
            messagebox.showwarning("No data", "Load CSV first")
            return
        try:
            structure = self._build_structure()
        except ValueError as e:
            messagebox.showerror("Error", str(e))
            return
        self.status_var.set("DE fitting...")
        self.frame.update()
        try:
            result = fit_de(structure, self.wl, self.psi_meas, self.delta_meas, aoi=self.aoi,
                           maxiter=50, popsize=10)
        except Exception as e:
            messagebox.showerror("Fit failed", str(e))
            self.status_var.set("Fit failed")
            return
        self.last_result = result
        self.last_struct = structure
        self.status_var.set(
            f"DE Fit: RMSE Psi={result.rmse_psi:.3e}, Delta={result.rmse_delta:.3e}, "
            f"chi2_red={result.chi2_red:.3e}, {result.verdict}"
        )
        self._plot_fit()
        self._populate_results_table()

    def _plot_fit(self) -> None:
        if self.last_struct is None or self.last_result is None:
            return
        try:
            psi_pred, delta_pred = forward_psi_delta(
                self.last_struct, self.wl, self.aoi,
            )
        except Exception as e:
            messagebox.showerror("Predict failed", str(e))
            return

        # Psi/Delta: data + fit
        self.ax_psi.clear()
        self.ax_delta.clear()
        self.ax_psi.plot(self.wl, self.psi_meas, "k.", label="meas", markersize=3)
        self.ax_psi.plot(self.wl, psi_pred, "b-", label="fit")
        self.ax_psi.set_ylabel("Psi (deg)")
        self.ax_psi.legend(fontsize=8)
        self.ax_psi.grid(True)
        self.ax_delta.plot(self.wl, self.delta_meas, "k.", label="meas", markersize=3)
        self.ax_delta.plot(self.wl, delta_pred, "r-", label="fit")
        self.ax_delta.set_ylabel("Delta (deg)")
        self.ax_delta.set_xlabel("wavelength (nm)")
        self.ax_delta.legend(fontsize=8)
        self.ax_delta.grid(True)
        self.fig_pd.tight_layout()
        self.canvas_pd.draw()

        # Residuals
        self.ax_rpsi.clear()
        self.ax_rdelta.clear()
        r_psi = psi_pred - self.psi_meas
        r_delta = (delta_pred - self.delta_meas + 180.0) % 360.0 - 180.0
        self.ax_rpsi.plot(self.wl, r_psi, "b-")
        self.ax_rpsi.axhline(0, color="k", lw=0.5)
        self.ax_rpsi.set_ylabel("delta Psi (deg)")
        self.ax_rpsi.grid(True)
        self.ax_rdelta.plot(self.wl, r_delta, "r-")
        self.ax_rdelta.axhline(0, color="k", lw=0.5)
        self.ax_rdelta.set_ylabel("delta Delta (deg)")
        self.ax_rdelta.set_xlabel("wavelength (nm)")
        self.ax_rdelta.grid(True)
        self.fig_res.tight_layout()
        self.canvas_res.draw()

    def _populate_results_table(self) -> None:
        if self.last_result is None:
            return
        # Clear
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)
        # Populate
        for i, p in enumerate(self.last_result.param_info):
            err = self.last_result.param_err[i] if i < len(self.last_result.param_err) else None
            err_s = f"{err:.3e}" if (err is not None and not np.isnan(err)) else "(fixed)"
            self.results_tree.insert(
                "", "end",
                values=(p["name"], f"{p['value']:.6g}", err_s, "no" if err is not None else "yes"),
            )


__all__ = ["FitterTab"]
