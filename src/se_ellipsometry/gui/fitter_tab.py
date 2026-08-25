"""gui/fitter_tab -- Tk tab for fitting Psi/Delta data.

Phase 19: full feature parity with legacy SE_GUIFit_v0.9.8.py.

Layout (left panel -> right plot):
    [0 Tools]  Invert Psi,Delta -> n,k,eps | Fit analytic inverted eps |
               Show eps(omega) spectrum (model) |
               B-spline inversion (bare substrate)
    [1 Data]   Load CSV + data label + X-axis lambda(nm) <-> E(eV)
    [2 Model]  + Add layer (insert before ambient) | scrollable layer stack
               | 预览曲线 (Generate Curve)
    [3 Fit]    Fit | Fit(DE) | Reset | Cache | Restore | Multi-starts | Fast fit
    [Results]  scrolledtext structured results (bounds / 1-sigma / verdict)
    [Log]      scrolledtext log
    right:     4-subplot figure (Psi / Delta / residuals) + NavigationToolbar

Tools dialogs live in gui/fitter_tools.py (invert / fit epsilon / eps spectrum).
"""

from __future__ import annotations

import contextlib
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import numpy as np

from .layout import _left_panel_width
from matplotlib.figure import Figure

from se_ellipsometry.core.dispersion import DISPERSION_PRESETS
from se_ellipsometry.core.layer import DispersionModel, Layer, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import FitResult, fit, fit_de
from se_ellipsometry.gui.shared_widgets import (
    DispersionModelCard,
    SourcePicker,
    build_source_settings,
    embed_matplotlib,
    make_scrollable_frame,
)
from se_ellipsometry.gui.stack_diagram import draw_stack_diagram
from se_ellipsometry.optics.se_forward import forward_psi_delta


def _parse_param_name(name: str) -> tuple[str, str, int, str]:
    """Parse a fitted-parameter name.

    New format (with osc index): 'sub_Lorentz_0_Am'
        -> ('sub', 'Lorentz', 0, 'Am')

    Old format (no osc index, used when only one oscillator per kind):
    'sub_Lorentz_Am'
        -> ('sub', 'Lorentz', -1, 'Am')

    The `-1` osc_idx is a sentinel meaning "match any oscillator of this
    kind". Callers should fall back to the first matching dm in that case
    (for backward compatibility with single-osc stacks).

    For non-oscillator names (thicknesses) we still return 4 fields:
    'sub_thick' -> ('sub', '', -1, 'thick').
    """
    parts = name.split("_")
    if len(parts) == 4:
        layer, kind, idx_str, pname = parts
        try:
            return layer, kind, int(idx_str), pname
        except ValueError:
            return layer, kind, -1, pname
    if len(parts) == 3:
        # legacy 3-part; osc idx missing -> -1 sentinel
        return parts[0], parts[1], -1, parts[2]
    if len(parts) == 2:
        return parts[0], "", -1, parts[1]
    return name, "", -1, ""


def _fmt_num(v, mode="auto") -> str:
    if mode == "auto":
        if v == 0:
            return "0"
        av = abs(v)
        if av >= 1e4 or av < 1e-3:
            return f"{v:.3e}"
        return f"{v:.6g}"
    return f"{v:.6g}"


def _fmt_bounds(param) -> str:
    try:
        return f"[{param.bounds.lb:.4g}, {param.bounds.ub:.4g}]"
    except Exception:
        return ""


class FitterTab:
    """Tab 2: load Psi/Delta data, build a model, fit, view results."""

    def __init__(self, parent: tk.Misc, screen_width: int = 1920):
        self.frame = ttk.Frame(parent)
        # Screen width passed in from App so the left control panel
        # sizes adaptively (430 px on normal/large screens, shrinks on
        # small displays). See _left_panel_width() in layout.py.
        self.screen_width = screen_width

        # Default: bare substrate (semi-inf Cauchy) + air. User can add middle layers.
        sub = layer_substrate(source="model")
        sub.dispersion_models = [DispersionModel("Cauchy")]
        self.layers: list[Layer] = [sub, layer_air()]
        self._layer_widgets: list[dict] = []

        # Cache the refractiveindex DB tree (lazy)
        self._db_tree: dict | None = None

        # Data (mirror legacy attribute names where convenient)
        self.wavelengths: np.ndarray | None = None
        self.aois: np.ndarray | None = None
        self.psi_meas: np.ndarray | None = None
        self.delta_meas: np.ndarray | None = None
        self.aoi: float = 70.0
        self.last_aoi_arr: np.ndarray | None = None
        self.data_file: str | None = None
        self.last_struct: Structure | None = None
        self.last_result: FitResult | None = None
        self.fit_result: dict | None = None

        # Snapshot / cache
        self.initial_params_snapshot: dict | None = None
        self._suppress_plot_update = False

        # Trim / sub-range cache. Populated by load_data() so the user
        # can revert to the un-trimmed dataset via the Reset button in
        # the Sub-range row of the Data section. _trim_active is True
        # when self.wavelengths etc. differ from the orig_* snapshots.
        self._orig_wavelengths: np.ndarray | None = None
        self._orig_aois: np.ndarray | None = None
        self._orig_psi_meas: np.ndarray | None = None
        self._orig_delta_meas: np.ndarray | None = None
        self._trim_active: bool = False

        # X axis + fit controls (v0.4 / v0.9.7)
        self.xaxis_mode = tk.StringVar(value="wavelength")
        self._n_starts_var = tk.IntVar(value=5)
        self._use_fast_var = tk.BooleanVar(value=True)

        # Debounced live update (re-predict + re-plot on param change)
        self._auto_regen_after_id: str | None = None
        self._auto_regen_delay_ms: int = 250

        # Inversion cache
        self.last_inversion: dict | None = None
        self.last_eps_fit: dict | None = None
        self.last_eps2_fit: dict | None = None

        self._build_widgets()

    # =====================================================================
    # Log
    # =====================================================================

    def log(self, msg: str) -> None:
        if hasattr(self, "output_text"):
            self.output_text.insert(tk.END, msg + "\n")
            self.output_text.see(tk.END)

    # =====================================================================
    # UI
    # =====================================================================

    def _get_db_tree(self) -> dict:
        if self._db_tree is None:
            from se_ellipsometry.io.refractiveindex_db import scan_database

            self._db_tree = scan_database() or {}
        return self._db_tree

    def _build_widgets(self) -> None:
        # Layout:
        #
        #   self.frame
        #   ├── left_outer  (430 px wide, fixed) -- Tools / Data / Model
        #   └── right_outer (expand)              -- Fit + Plot + Results + Log
        #       ├── 3 Fit   (top, fixed height)
        #       ├── Plot    (expand; takes most vertical space)
        #       ├── Results (fixed height; structured fit summary)
        #       └── Log     (fixed height; scrollback)
        #
        # Putting Fit controls next to the plot they drive, and keeping the
        # Results / Log panels next to the plot too, makes the workflow
        # linear left-to-right: edit model (left) -> fit -> inspect (right).

        # ---- Left column: 0 Tools / 1 Data / 2 Model ----
        left_outer = tk.Frame(self.frame, width=_left_panel_width(self.screen_width), height=1)
        left_outer.pack(side="left", fill="y", padx=4, ipadx=4)
        left_outer.pack_propagate(False)
        left = ttk.Frame(left_outer)
        left.pack(side="top", fill="both", expand=True)

        # ---- 0 Tools ----
        tools_frame = ttk.LabelFrame(left, text="0 Tools", padding=4)
        tools_frame.pack(fill="x", pady=2)
        ttk.Button(
            tools_frame, text="Invert Ψ,Δ -> n,k,ε",
            command=self._action_invert_to_nk,
        ).pack(fill="x", padx=2, pady=1)
        ttk.Button(
            tools_frame, text="Fit analytic inverted ε",
            command=self._action_fit_epsilon_analytic,
        ).pack(fill="x", padx=2, pady=1)
        ttk.Button(
            tools_frame, text="Show ε(ω) spectrum (model)",
            command=self._action_show_epsilon2,
        ).pack(fill="x", padx=2, pady=1)
        ttk.Button(
            tools_frame, text="B-spline inversion (bare substrate)",
            command=self._action_bspline_inversion,
        ).pack(fill="x", padx=2, pady=1)

        # ---- Substrate export ----
        # After Apply-to-substrate (or any time the substrate carries a
        # dispersion model), these write the substrate's oscillators and
        # its n/k/eps curves to disk in a format the existing Import-
        # oscillators workflow can re-load. Use case: archive a fitted
        # substrate for a future session, or share with a different
        # sample (import as the new sample's initial substrate guess).
        ttk.Separator(tools_frame, orient="horizontal").pack(
            fill="x", padx=2, pady=(4, 2),
        )
        ttk.Button(
            tools_frame,
            text="📤 Export substrate oscillators (CSV)",
            command=self._action_export_substrate_oscillators,
        ).pack(fill="x", padx=2, pady=1)
        ttk.Button(
            tools_frame,
            text="📤 Export substrate nk (.nk)",
            command=self._action_export_substrate_nk,
        ).pack(fill="x", padx=2, pady=1)

        # ---- 1 Data ----
        data_frame = ttk.LabelFrame(left, text="1 Data", padding=4)
        data_frame.pack(fill="x", pady=2)
        brow = ttk.Frame(data_frame)
        brow.pack(fill="x")
        ttk.Button(brow, text="Load CSV", command=self.load_data).pack(side="left", padx=2)
        self.data_label = ttk.Label(brow, text="(no data)", foreground="gray")
        self.data_label.pack(side="left", padx=4)
        xrow = ttk.Frame(data_frame)
        xrow.pack(fill="x", pady=(4, 0))
        ttk.Label(xrow, text="X-axis:").pack(side="left")
        ttk.Radiobutton(
            xrow, text="λ (nm)", variable=self.xaxis_mode,
            value="wavelength", command=self.update_plot,
        ).pack(side="left", padx=4)
        ttk.Radiobutton(
            xrow, text="E (eV)", variable=self.xaxis_mode,
            value="energy", command=self.update_plot,
        ).pack(side="left", padx=4)

        # ---- Sub-range (λ trim) ----
        # Lets the user restrict the loaded spectrum to a wavelength
        # window (e.g. drop noisy UV < 250 nm or NIR > 1700 nm). Affects
        # every downstream consumer (B-spline dialog, eps-fit dialog,
        # layered Fit) because they all read self.wavelengths /
        # self.psi_meas / self.delta_meas directly. Reset restores the
        # original Load-data arrays (snapshotted in load_data()).
        trim_row = ttk.Frame(data_frame)
        trim_row.pack(fill="x", pady=(4, 0))
        ttk.Label(trim_row, text="Sub-range λ (nm):").pack(side="left", padx=(0, 4))
        self.wl_min_var = tk.DoubleVar(value=0.0)
        self.wl_max_var = tk.DoubleVar(value=0.0)
        ttk.Entry(trim_row, textvariable=self.wl_min_var, width=8).pack(side="left", padx=2)
        ttk.Label(trim_row, text="–").pack(side="left")
        ttk.Entry(trim_row, textvariable=self.wl_max_var, width=8).pack(side="left", padx=2)
        self.trim_apply_btn = ttk.Button(
            trim_row, text="Apply", command=self._action_apply_trim, width=7,
        )
        self.trim_apply_btn.pack(side="left", padx=(6, 2))
        self.trim_reset_btn = ttk.Button(
            trim_row, text="Reset", command=self._action_reset_trim, width=7,
        )
        self.trim_reset_btn.pack(side="left", padx=2)
        self._update_trim_buttons_state()

        # ---- 2 Model ----
        model_frame = ttk.LabelFrame(left, text="2 Model: air | ... | substrate", padding=4)
        model_frame.pack(fill="both", expand=True, pady=2)

        self.diagram_canvas = tk.Canvas(
            model_frame, width=300, height=240, bg="white",
            highlightthickness=1, highlightbackground="gray",
        )
        self.diagram_canvas.pack(side="top", fill="x", padx=2, pady=2)

        add_row = ttk.Frame(model_frame)
        add_row.pack(fill="x", pady=2)
        ttk.Button(
            add_row, text="+ Add layer (insert before ambient)", command=self.add_layer,
        ).pack(side="left", padx=2)
        ttk.Button(add_row, text="- Remove", command=self._on_remove_layer).pack(side="left", padx=2)

        # Scrollable layer stack (Canvas + Frame + Scrollbar with visible border)
        self.layer_panel, _layer_scrollbar = make_scrollable_frame(model_frame)
        # make_scrollable_frame packs its own children; we don't need to
        # pack the returned inner frame -- the function already did it
        # via canvas.pack(side="left", fill="both", expand=True).
        self.layer_panel_container = _layer_scrollbar.master
        self.layer_panel_container.pack(side="top", fill="both", expand=True, padx=2, pady=2)

        gen_row = ttk.Frame(model_frame)
        gen_row.pack(fill="x", pady=(4, 2))
        ttk.Button(
            gen_row, text="预览曲线 (Generate Curve)", command=self._generate_preview,
        ).pack(side="left", padx=2)

        # Import oscillators from a CSV file exported by the
        # 'fit analytic inverted epsilon' dialog. Replaces the substrate's
        # dispersion_models (after confirmation if it already has any).
        ttk.Button(
            gen_row, text="Import oscillators (CSV)", command=self._action_import_oscillators_csv,
        ).pack(side="left", padx=2)

        # ---- Right column: 3 Fit / Plot / Results / Log ----
        right_outer = ttk.Frame(self.frame)
        right_outer.pack(side="left", fill="both", expand=True, padx=4)

        # 3 Fit (top, fixed height)
        fit_frame = ttk.LabelFrame(right_outer, text="3 Fit", padding=4)
        fit_frame.pack(side="top", fill="x", pady=2)
        brow2 = ttk.Frame(fit_frame)
        brow2.pack(fill="x")
        ttk.Button(brow2, text="Fit", command=self._on_fit).pack(side="left", padx=2)
        ttk.Button(brow2, text="Fit (DE)", command=self._on_fit_de).pack(side="left", padx=2)
        ttk.Button(brow2, text="Reset", command=self.reset).pack(side="left", padx=2)
        ttk.Button(brow2, text="📌 Cache", command=self.cache_initial_params).pack(side="left", padx=2)
        ttk.Button(brow2, text="↺ Restore", command=self.restore_initial_params).pack(side="left", padx=2)
        ctrl = ttk.Frame(fit_frame)
        ctrl.pack(fill="x", pady=(2, 0))
        ttk.Label(ctrl, text="Multi-starts:").pack(side="left", padx=2)
        ttk.Spinbox(
            ctrl, from_=1, to=21, increment=2, width=4,
            textvariable=self._n_starts_var,
        ).pack(side="left", padx=2)
        ttk.Checkbutton(
            ctrl, text="Fast fit", variable=self._use_fast_var,
        ).pack(side="left", padx=6)

        # Plot (expand)
        plot_outer = ttk.Frame(right_outer)
        plot_outer.pack(side="top", fill="both", expand=True, pady=2)
        self.fig = Figure(figsize=(7.5, 6.5), dpi=100)
        self.canvas, self.toolbar = embed_matplotlib(plot_outer, self.fig)

        # Results (fixed height ~ 7 lines)
        res_frame = ttk.LabelFrame(right_outer, text="Results", padding=4)
        res_frame.pack(side="top", fill="x", pady=2)
        self.result_text = scrolledtext.ScrolledText(
            res_frame, height=7, font=("Consolas", 9),
        )
        self.result_text.pack(fill="x")

        # Log (fixed height ~ 5 lines)
        log_frame = ttk.LabelFrame(right_outer, text="Log", padding=4)
        log_frame.pack(side="top", fill="x", pady=2)
        self.output_text = scrolledtext.ScrolledText(
            log_frame, height=5, font=("Consolas", 9),
        )
        self.output_text.pack(fill="x")

        self._render_layer_widgets()
        self._refresh_diagram()
        self.log("Ready. Load CSV → build model → Fit.")

    # =====================================================================
    # Data loading (legacy smart reader)
    # =====================================================================

    def load_data(self) -> None:
        path = filedialog.askopenfilename(
            title="选择数据文件",
            filetypes=[("Data files", "*.dat *.csv *.txt"), ("All files", "*.*")],
            parent=self.frame,
        )
        if not path:
            return
        try:
            arr = self._read_data_file(path)
            if arr.shape[1] < 4:
                raise ValueError(
                    f"数据至少需要 4 列 (wl, aoi, psi, delta),当前 {arr.shape[1]} 列"
                )
            self.wavelengths = arr[:, 0]
            self.aois = arr[:, 1]
            self.psi_meas = arr[:, 2]
            self.delta_meas = arr[:, 3]
            self.wl = self.wavelengths
            self.data_file = path
            self.aoi = float(np.median(self.aois))
            self.last_aoi_arr = self.aois.copy()
            # Snapshot the just-loaded arrays so the Sub-range row can
            # restore them via Reset. The previous snapshot (if any) is
            # overwritten -- a fresh Load always resets the trim state.
            self._orig_wavelengths = arr[:, 0].copy()
            self._orig_aois = arr[:, 1].copy()
            self._orig_psi_meas = arr[:, 2].copy()
            self._orig_delta_meas = arr[:, 3].copy()
            self._trim_active = False
            self._update_data_label()
            # Sync the Sub-range entry defaults to the loaded bounds
            try:
                self.wl_min_var.set(float(arr[:, 0].min()))
                self.wl_max_var.set(float(arr[:, 0].max()))
            except (AttributeError, tk.TclError):
                pass
            self._update_trim_buttons_state()
            self.log(f"✓ Loaded {len(arr)} rows from {path}")
            if not any(
                m for layer in self.layers if not layer.is_ambient
                for m in layer.dispersion_models
            ):
                self.log("⚠ 所有非 ambient 层都未配置色散模型, predict() 将使用 n=1.5 占位")
            self.update_plot()
        except Exception as e:
            self.log(f"✗ Load error: {e}")
            messagebox.showerror("Load error", str(e))

    def _read_data_file(self, path: str) -> np.ndarray:
        """智能读取: 跳过 # 注释行; 空格或逗号分隔."""
        rows = []
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.replace(",", " ").split()
                try:
                    vals = [float(p) for p in parts]
                    if len(vals) >= 4:
                        rows.append(vals[:4])
                except ValueError:
                    continue
        if not rows:
            raise ValueError("未读到有效数据")
        return np.array(rows)

    # =====================================================================
    # Layer UI
    # =====================================================================

    def _render_layer_widgets(self) -> None:
        for child in list(self.layer_panel.winfo_children()):
            child.destroy()
        self._layer_widgets.clear()

        for idx, layer in enumerate(self.layers):
            frame = ttk.LabelFrame(self.layer_panel, text=f"[{idx}] {layer.name}")
            frame.pack(side="top", fill="x", padx=2, pady=2)

            row = ttk.Frame(frame)
            row.pack(side="top", fill="x", padx=2, pady=2)

            # Source picker (ambient fixed air)
            if layer.is_ambient:
                ttk.Label(row, text="RI source:").pack(side="left", padx=2)
                ttk.Label(row, text="air (fixed)", foreground="gray").pack(side="left", padx=2)
            else:
                picker = SourcePicker(
                    row, on_change=lambda s, _idx=idx: self._on_source_change(_idx, s),
                )
                picker.pack(side="left", padx=2)
                picker.var.set(layer.source)

            # Thickness
            ttk.Label(row, text="  t/A:").pack(side="left", padx=2)
            if layer.thickness_param is None:
                thick_var = tk.StringVar(value="inf")
                ttk.Entry(
                    row, textvariable=thick_var, width=8, state="disabled",
                ).pack(side="left", padx=2)
            else:
                thick_var = tk.StringVar(value=f"{layer.thickness:.0f}")
                ttk.Entry(row, textvariable=thick_var, width=8).pack(side="left", padx=2)
                thick_vary_var = tk.BooleanVar(value=bool(layer.thickness_param.vary))
                ttk.Checkbutton(
                    row, text="vary", variable=thick_vary_var,
                    command=lambda _idx=idx, _v=thick_vary_var: self._on_thick_vary(_idx, _v),
                ).pack(side="left", padx=2)

                def make_thick_callback(_idx=idx, _var=thick_var):
                    def callback(*_):
                        try:
                            new_t = float(_var.get())
                            if self.layers[_idx].thickness_param is not None:
                                self.layers[_idx].thickness_param.value = new_t
                                self.layers[_idx].thickness = new_t
                                self._refresh_diagram()
                                self.update_plot()
                        except ValueError:
                            pass
                    return callback
                thick_var.trace_add("write", make_thick_callback())

            # Dispersion cards
            cards = []
            card_frame = ttk.Frame(frame)
            card_frame.pack(side="top", fill="x", padx=2, pady=2)
            if layer.source == "model":
                for dm_idx, dm in enumerate(layer.dispersion_models):
                    card = self._build_dispersion_card(card_frame, dm, idx, dm_idx)
                    cards.append(card)
            elif layer.source == "csv_osi" and layer.dispersion_models:
                # csv_osi: oscillators imported from CSV are cached in
                # dispersion_models -- render them as editable cards too.
                for dm_idx, dm in enumerate(layer.dispersion_models):
                    card = self._build_dispersion_card(card_frame, dm, idx, dm_idx)
                    cards.append(card)

            # Source-specific settings (csv path, db picker, mixed vf_B)
            source_frame = ttk.Frame(frame)
            source_frame.pack(side="top", fill="x", padx=2, pady=2)
            build_source_settings(
                source_frame, layer, idx,
                db_tree_provider=lambda: self._get_db_tree(),
                on_csv_osi_path_changed=self._on_csv_osi_path_changed,
            )

            if layer.source in ("model", "csv_osi"):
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

    def _on_thick_vary(self, layer_idx: int, var: tk.BooleanVar) -> None:
        layer = self.layers[layer_idx]
        if layer.thickness_param is not None:
            layer.thickness_param.vary = bool(var.get())

    def _build_dispersion_card(
        self, parent, dm: DispersionModel, layer_idx: int, dm_idx: int,
    ) -> DispersionModelCard:
        def on_kind_change(new_kind: str):
            dm.kind = new_kind
            preset = DISPERSION_PRESETS[new_kind]
            dm.param_dict.clear()
            from refnx.analysis import Parameter

            for pname, (val, bounds) in preset.items():
                dm.param_dict[pname] = Parameter(
                    value=val, vary=True, bounds=bounds, name=f"{new_kind}_{pname}",
                )
            self._render_layer_widgets()
            if self.wl is not None:
                with contextlib.suppress(Exception):
                    self.update_plot()

        def on_remove():
            self.layers[layer_idx].dispersion_models.pop(dm_idx)
            self._render_layer_widgets()
            self.update_plot()

        def on_param_change(pname: str, value: float):
            if pname in dm.param_dict:
                dm.param_dict[pname].value = float(value)
            self._refresh_diagram()
            self._schedule_auto_regen()

        def on_vary_change(pname: str, new_vary: bool) -> None:
            # User toggled the vary checkbox. Push it into the model so
            # the next fit (and any downstream consumer of param.vary)
            # sees the user's intent. Vary doesn't change the model
            # output, so no plot/diagram refresh -- only fit semantics.
            if pname in dm.param_dict:
                dm.param_dict[pname].vary = bool(new_vary)
            self._refresh_diagram()

        def on_bounds_change(pname: str, new_bounds: tuple[float, float]) -> None:
            # User edited the lb / ub Entry. Push it into the model so
            # the next fit (and any downstream consumer of param.bounds)
            # sees the user's intent. Bounds don't change the model
            # output, so no plot/diagram refresh -- only fit semantics.
            if pname in dm.param_dict:
                try:
                    dm.param_dict[pname].bounds = (
                        float(new_bounds[0]), float(new_bounds[1]),
                    )
                except (ValueError, TypeError):
                    # User typed garbage mid-edit; leave previous bounds alone.
                    pass

        def vary_getter(pname: str) -> bool:
            # Used by DispersionModelCard._rebuild_params to seed each
            # ParamRow's vary checkbox from the current model state. If
            # the param was added by a kind-change but the new preset
            # doesn't have this pname (rare), fall back to True so the
            # user sees the default behavior.
            p = dm.param_dict.get(pname)
            if p is None:
                return True
            return bool(p.vary)

        def bounds_getter(pname: str) -> tuple[float, float] | None:
            # Same idea as vary_getter, but for (lb, ub). refnx's
            # Parameter.bounds is either an Interval object (with .lb /
            # .ub attrs) or a plain tuple, so handle both transparently.
            p = dm.param_dict.get(pname)
            if p is None:
                return None
            b = p.bounds
            lb = b.lb if hasattr(b, "lb") else b[0]
            ub = b.ub if hasattr(b, "ub") else b[1]
            return (float(lb), float(ub))

        card = DispersionModelCard(
            parent, kind=dm.kind, on_kind_change=on_kind_change,
            on_remove=on_remove, on_param_change=on_param_change,
            on_vary_change=on_vary_change, on_bounds_change=on_bounds_change,
            vary_getter=vary_getter, bounds_getter=bounds_getter,
        )
        for pname, param in dm.param_dict.items():
            if pname in card._param_rows:
                card._param_rows[pname].val_var.set(f"{param.value:.6g}")
                # vary is already seeded by vary_getter in
                # DispersionModelCard._rebuild_params; this is a
                # belt-and-suspenders in case pname is in dm but not
                # yet present in the preset (shouldn't happen normally,
                # but guards against partial state after a kind-change
                # race).
                card._param_rows[pname].set_vary(bool(param.vary))
                # Same belt-and-suspenders for bounds -- bounds_getter
                # handles the typical path; this covers the rare
                # "pname in dm but not in preset" race.
                b = param.bounds
                lb = b.lb if hasattr(b, "lb") else b[0]
                ub = b.ub if hasattr(b, "ub") else b[1]
                card._param_rows[pname].set_bounds((float(lb), float(ub)))
        card.pack(side="top", fill="x", padx=2, pady=2)
        return card

    def _on_source_change(self, layer_idx: int, new_source: str) -> None:
        if 0 <= layer_idx < len(self.layers):
            layer = self.layers[layer_idx]
            if layer.source == new_source:
                return
            old_source = layer.source
            layer.source = new_source
            if new_source == "model":
                if not layer.dispersion_models:
                    layer.dispersion_models = [DispersionModel("Cauchy")]
                    self.log(f"• {layer.name}: source→model, added default Cauchy")
            elif new_source == "csv_osi":
                # csv_osi: oscillators come from an oscillator-parameter CSV
                # (loaded into dispersion_models on first build/fit).
                if layer.dispersion_models:
                    self.log(
                        f"• {layer.name}: source {old_source}→{new_source}, "
                        f"cleared {len(layer.dispersion_models)} model(s)"
                    )
                layer.dispersion_models = []
                # If a path is already set (e.g. loaded from a YAML stack,
                # or carried over from a previous config), populate
                # immediately so the user sees the imported oscillators
                # as cards rather than waiting until the next Fit.
                # _on_csv_osi_path_changed handles empty / invalid paths
                # gracefully -- in the empty-path case it just clears and
                # falls through to the default render below.
                if layer.csv_osi_path:
                    self._on_csv_osi_path_changed(layer)
                    self.update_plot()
                    return
            else:
                # csv / db: no DispersionModel needed; clear to avoid varying leak
                if layer.dispersion_models:
                    self.log(
                        f"• {layer.name}: source {old_source}→{new_source}, "
                        f"cleared {len(layer.dispersion_models)} model(s)"
                    )
                layer.dispersion_models = []
            self._render_layer_widgets()
            self.update_plot()

    def _on_csv_osi_path_changed(self, layer: Layer) -> None:
        """Reload oscillators from ``layer.csv_osi_path`` and re-render cards.

        Wired into the ``csv_osi`` path Entry via
        ``build_source_settings(on_csv_osi_path_changed=...)``. Called
        whenever the user picks a new file via Browse or commits a
        typed path via FocusOut, AND from ``_on_source_change`` when the
        user picks csv_osi on a layer whose path is already set (e.g.
        loaded from a YAML stack).

        Behavior
        --------
        * ``csv_osi_path`` empty  -> clear ``dispersion_models``, re-render.
        * ``csv_osi_path`` valid  -> read oscillators via ``read_osi_csv``,
                                     populate ``dispersion_models``, log
                                     the count, re-render.
        * ``csv_osi_path`` invalid (missing file / bad CSV) -> log the
                                     failure, clear ``dispersion_models``,
                                     re-render. We clear rather than
                                     preserve stale cards so the user
                                     sees a consistent "this path is
                                     broken" empty state plus the log
                                     message.

        Always returns normally -- never raises. The caller does not
        need a try/except around this method.
        """
        from se_ellipsometry.io.csv_io import read_osi_csv

        path = layer.csv_osi_path
        if not path:
            layer.dispersion_models = []
            self._render_layer_widgets()
            return
        try:
            models = read_osi_csv(path)
        except FileNotFoundError:
            self.log(
                f"✗ csv_osi path not found: {path}"
            )
            layer.dispersion_models = []
            self._render_layer_widgets()
            return
        except Exception as e:
            # Malformed CSV, wrong format, missing required columns, ...
            # Log and show an empty-card state so the user knows the
            # path didn't take.
            self.log(
                f"✗ Failed to load oscillators from {path}: "
                f"{type(e).__name__}: {e}"
            )
            layer.dispersion_models = []
            self._render_layer_widgets()
            return
        layer.dispersion_models = models
        self.log(
            f"✓ Loaded {len(models)} oscillator(s) from {path}"
        )
        self._render_layer_widgets()

    def _on_add_dispersion(self, layer_idx: int) -> None:
        if 0 <= layer_idx < len(self.layers):
            self.layers[layer_idx].dispersion_models.append(DispersionModel("Lorentz"))
            self._render_layer_widgets()
            if getattr(self, "wl", None) is not None:
                with contextlib.suppress(Exception):
                    self.update_plot()

    def add_layer(self) -> None:
        """Insert a new middle layer before ambient (default Cauchy 200 Å, vary)."""
        n_before = len(self.layers)
        num = sum(1 for ly in self.layers if not ly.is_ambient and not ly.is_substrate) + 1
        layer = Layer(f"layer{num}", source="model")
        layer.dispersion_models.append(DispersionModel("Cauchy"))
        layer.thickness_param.value = 200.0
        layer.thickness_param.bounds = (10.0, 10000.0)
        layer.default_thickness = 200.0
        self.layers.insert(-1, layer)
        n_after = len(self.layers)
        assert n_after == n_before + 1
        self._render_layer_widgets()
        self._refresh_diagram()
        self.log(f"• Added: {layer.name} (insert before ambient, {n_before} → {n_after} layers)")

    def _on_remove_layer(self) -> None:
        if len(self.layers) > 2:
            layer = self.layers.pop(len(self.layers) - 2)
            self._render_layer_widgets()
            self._refresh_diagram()
            self.log(f"• Removed: {layer.name}")

    def _refresh_diagram(self) -> None:
        with contextlib.suppress(Exception):
            draw_stack_diagram(self.diagram_canvas, self.layers)

    # =====================================================================
    # Model / predict
    # =====================================================================

    def build_structure(self) -> Structure:
        return Structure(self.layers)

    def predict(self):
        """Predict Psi/Delta at current params; None if no data."""
        if self.wavelengths is None:
            return None, None
        struct = self.build_structure()
        aoi = self.aois if self.aois is not None else np.full_like(self.wavelengths, self.aoi)
        return forward_psi_delta(struct, self.wavelengths, aoi)

    def _can_use_fast_predict(self) -> bool:
        """Fast batched path available: bare substrate + analytic dispersion."""
        if not self._use_fast_var.get():
            return False
        non_amb = [ly for ly in self.layers if not ly.is_ambient]
        if len(non_amb) != 1:
            return False
        sub = non_amb[0]
        if sub.source != "model" or len(sub.dispersion_models) != 1:
            return False
        kind = sub.dispersion_models[0].kind
        return kind in ("Lorentz", "Cauchy", "Sellmeier", "Gauss", "TaucLorentz", "Drude")

    # =====================================================================
    # Fit
    # =====================================================================

    def _sync_gui_to_params(self) -> None:
        for layer in self.layers:
            for m in layer.dispersion_models:
                with contextlib.suppress(Exception):
                    m.sync_from_gui()
            if layer.thickness_param is not None:
                for entry in self._layer_widgets:
                    if entry.get("frame") is not None:
                        pass

    def _on_fit(self) -> None:
        if self.psi_meas is None:
            messagebox.showwarning("No data", "请先导入数据")
            return
        try:
            structure = self.build_structure()
        except ValueError as e:
            messagebox.showerror("Error", str(e))
            return

        # Defense-in-depth: pre-check DB-backed layers against the loaded
        # wavelength range. Generate panel already does this; Fit panel
        # used to skip it, leaving the user with a silently-broken fit
        # (DBRIAdapter falls back to n=1, k=0 outside the DB range with
        # only a one-shot UserWarning that most users never see).
        try:
            from se_ellipsometry.optics.db_warnings import check_db_ranges
            db_warnings = check_db_ranges(self.layers, self.wavelengths)
        except Exception:
            db_warnings = []
        if db_warnings:
            msg = "\n\n".join(db_warnings) + (
                "\n\n这些点会被 fallback 成 air (n=1, k=0) — 拟合结果会偏送。"
                "\n建议：裁剪 measurement 到 DB 覆盖范围，或换 DB page。"
            )
            proceed = messagebox.askokcancel(
                "DB range warning", msg, parent=self.frame,
            )
            if not proceed:
                self.log("  ⊘ Fit aborted: DB range mismatch.")
                return
            self.log(
                f"  ⚠ Proceeding with DB range fallback "
                f"({len(db_warnings)} layer(s) partly out of range)"
            )

        n_starts = max(1, int(self._n_starts_var.get()))
        self.log(f"→ Fitting (n_starts={n_starts}, fast={self._use_fast_var.get()}) ...")
        self.frame.update()
        try:
            result = fit(
                structure, self.wavelengths, self.psi_meas, self.delta_meas,
                aoi=self.aois if self.aois is not None else self.aoi,
                n_starts=n_starts, fast=self._use_fast_var.get(),
            )
        except Exception as e:
            messagebox.showerror("Fit failed", str(e))
            self.log(f"✗ Fit error: {e}")
            return
        self.last_result = result
        self.last_struct = structure
        self.log(
            f"✓ Fit: RMSE Psi={result.rmse_psi:.4e} Delta={result.rmse_delta:.4e}  "
            f"chi2_red={result.chi2_red:.4e}  Nfev={result.nfev}  Nvary={result.n_vary}"
        )
        if result.rmse_psi is not None and result.rmse_psi > 5.0:
            self.log("⚠ RMSE 偏大,建议检查参数 bounds 是否合理。")
        self._sync_fitted_to_gui(result)
        self.update_plot()
        self.update_results_table()

    def _on_fit_de(self) -> None:
        if self.psi_meas is None:
            messagebox.showwarning("No data", "请先导入数据")
            return
        try:
            structure = self.build_structure()
        except ValueError as e:
            messagebox.showerror("Error", str(e))
            return

        # Same DB range guard as _on_fit (see comment there).
        try:
            from se_ellipsometry.optics.db_warnings import check_db_ranges
            db_warnings = check_db_ranges(self.layers, self.wavelengths)
        except Exception:
            db_warnings = []
        if db_warnings:
            msg = "\n\n".join(db_warnings) + (
                "\n\n这些点会被 fallback 成 air (n=1, k=0) — 拟合结果会偏送。"
                "\n建议：裁剪 measurement 到 DB 覆盖范围，或换 DB page。"
            )
            proceed = messagebox.askokcancel(
                "DB range warning", msg, parent=self.frame,
            )
            if not proceed:
                self.log("  ⊘ Fit(DE) aborted: DB range mismatch.")
                return
            self.log(
                f"  ⚠ Proceeding with DB range fallback "
                f"({len(db_warnings)} layer(s) partly out of range)"
            )

        self.log("→ Fitting (DE) ...")
        self.frame.update()
        try:
            result = fit_de(
                structure, self.wavelengths, self.psi_meas, self.delta_meas,
                aoi=self.aois if self.aois is not None else self.aoi,
                maxiter=200, popsize=10,
            )
        except Exception as e:
            messagebox.showerror("Fit(DE) failed", str(e))
            self.log(f"✗ Fit(DE) error: {e}")
            return
        self.last_result = result
        self.last_struct = structure
        self.log(
            f"✓ DE: RMSE Psi={result.rmse_psi:.4e} Delta={result.rmse_delta:.4e}  "
            f"chi2_red={result.chi2_red:.4e}  Nfev={result.nfev}  Nvary={result.n_vary}"
        )
        self._sync_fitted_to_gui(result)
        self.update_plot()
        self.update_results_table()

    def _sync_fitted_to_gui(self, result: FitResult) -> None:
        """Push fitted Parameter values back into GUI widgets.

        Oscillator index awareness: when the same kind appears more than
        once on the same layer, the param name carries an osc_idx segment
        (e.g. 'sub_Lorentz_0_Am' vs 'sub_Lorentz_1_Am'). We must dispatch
        by index, otherwise all matches collapse onto the first dm with
        that kind and the fitted values overwrite each other.

        For legacy names without osc_idx (osc_idx == -1 sentinel) we fall
        back to the first matching dm -- still correct for stacks that
        only ever have one oscillator of each kind.

        Thickness params have ``kind=""`` (e.g. 'film_thick' -> ('film',
        '', -1, 'thick')). They MUST be handled outside the
        ``if kind and pname:`` guard below -- nesting them inside made
        the thickness-sync dead code, so fitted thickness never reached
        ``layer.thickness`` and the Entry kept showing the pre-fit value.
        """
        self._suppress_plot_update = True
        try:
            for _i, p in enumerate(result.param_info):
                param = p.get("param")
                if param is None:
                    continue
                layer_name, kind, osc_idx, pname = _parse_param_name(p["name"])
                for _li, layer in enumerate(self.layers):
                    if layer.name != layer_name:
                        continue
                    # Thickness: kind is empty. Must come first / outside
                    # the dispersion guard so fitted thickness actually
                    # lands in `layer.thickness` (which the Entry reads).
                    if not kind and pname in ("thick", "thickness"):
                        if layer.thickness_param is not None:
                            layer.thickness_param.value = param.value
                            layer.thickness = param.value
                        break
                    # Dispersion params: kind is non-empty (Lorentz, ...)
                    if kind and pname:
                        for _dm_idx, dm in enumerate(layer.dispersion_models):
                            if dm.kind != kind:
                                continue
                            if osc_idx >= 0 and _dm_idx != osc_idx:
                                continue
                            if pname in dm.param_dict:
                                dm.param_dict[pname].value = param.value
                                break  # matched; move to next param
                    break  # matched layer; move to next param
        finally:
            self._suppress_plot_update = False
        # Re-render widgets so entries show fitted values
        self._render_layer_widgets()
        self._refresh_diagram()

    def reset(self) -> None:
        """Reset all layers to DISPERSION_PRESETS defaults."""
        for layer in self.layers:
            for m in layer.dispersion_models:
                for pname, p in list(m.param_dict.items()):
                    if pname in DISPERSION_PRESETS.get(m.kind, {}):
                        default_val, default_bounds = DISPERSION_PRESETS[m.kind][pname]
                        p.value = default_val
                        p.vary = True
                        p.bounds = default_bounds
            if layer.thickness_param is not None:
                layer.thickness_param.value = layer.default_thickness
                layer.thickness_param.vary = True
        self.last_result = None
        self.fit_result = None
        self.log("↺ Reset to defaults")
        self._render_layer_widgets()
        self._refresh_diagram()
        self.update_plot()

    def cache_initial_params(self) -> None:
        """Snapshot all dispersion params + thicknesses (fit starting point)."""
        snap = {}
        for li, layer in enumerate(self.layers):
            layer_entry: dict = {}
            if layer.thickness_param is not None:
                layer_entry["thickness"] = layer.thickness_param.value
            for mi, m in enumerate(layer.dispersion_models):
                layer_entry[mi] = {pname: p.value for pname, p in m.param_dict.items()}
            snap[li] = layer_entry
        self.initial_params_snapshot = snap
        n_models = sum(len(e) - (1 if "thickness" in e else 0) for e in snap.values())
        self.log(f"📌 Cached initial params: {n_models} model(s) + thicknesses")

    def restore_initial_params(self) -> None:
        """Restore snapshot."""
        if self.initial_params_snapshot is None:
            messagebox.showinfo("No cache", "请先点 '📌 Cache' 保存当前参数为起点")
            return
        snap = self.initial_params_snapshot
        self._suppress_plot_update = True
        try:
            for li, layer in enumerate(self.layers):
                if li not in snap:
                    continue
                entry = snap[li]
                if (layer.thickness_param is not None
                        and entry.get("thickness") is not None):
                    layer.thickness_param.value = entry["thickness"]
                    layer.thickness = entry["thickness"]
                for mi, m in enumerate(layer.dispersion_models):
                    if mi not in entry:
                        continue
                    for pname, p in m.param_dict.items():
                        if pname in entry[mi]:
                            p.value = entry[mi][pname]
            self.last_result = None
            self.fit_result = None
        finally:
            self._suppress_plot_update = False
        self.log("↺ Restored initial params from cache")
        self._render_layer_widgets()
        self._refresh_diagram()
        self.update_plot()

    # =====================================================================
    # Plot
    # =====================================================================

    def _x_for(self, wl_nm: np.ndarray) -> tuple[np.ndarray, str, np.ndarray]:
        wl = np.asarray(wl_nm, dtype=float)
        if self.xaxis_mode.get() == "energy":
            x = 1240.0 / wl
            xlabel = "E (eV)"
        else:
            x = wl
            xlabel = "λ (nm)"
        sort_idx = np.argsort(x)
        return x[sort_idx], xlabel, sort_idx

    def update_plot(self, *_args) -> None:
        """Data vs fit (or init) + residuals, 4 subplots, x-axis aware."""
        if self.wavelengths is None:
            return
        try:
            psi_pred, delta_pred = self.predict()
            if psi_pred is None:
                return
            x, xlabel, sort_idx = self._x_for(self.wavelengths)
            psi_m = np.asarray(self.psi_meas)[sort_idx]
            delta_m = np.asarray(self.delta_meas)[sort_idx]
            psi_p = np.asarray(psi_pred)[sort_idx]
            delta_p = np.asarray(delta_pred)[sort_idx]
            psi_r = psi_m - psi_p
            delta_r = (delta_m - delta_p + 180.0) % 360.0 - 180.0

            self.fig.clear()
            ax1 = self.fig.add_subplot(221)
            ax1.plot(x, psi_m, "r.", ms=3, alpha=0.55, label="meas")
            ax1.plot(x, psi_p, "k-", lw=2, label="fit" if self.last_result else "init")
            ax1.set(xlabel=xlabel, ylabel="Ψ (°)")
            ax1.legend(fontsize=9)
            ax1.grid(alpha=0.3)

            ax2 = self.fig.add_subplot(222)
            ax2.plot(x, delta_m, "b.", ms=3, alpha=0.55, label="meas")
            ax2.plot(x, delta_p, "k-", lw=2, label="fit" if self.last_result else "init")
            ax2.set(xlabel=xlabel, ylabel="Δ (°)")
            ax2.legend(fontsize=9)
            ax2.grid(alpha=0.3)

            ax3 = self.fig.add_subplot(223)
            ax3.plot(x, psi_r, "r.-", ms=3)
            ax3.axhline(0, color="k", ls="--", alpha=0.5)
            ax3.set(xlabel=xlabel, ylabel="ΔΨ (°)")
            ax3.grid(alpha=0.3)
            ax3.set_title("Psi residual")

            ax4 = self.fig.add_subplot(224)
            ax4.plot(x, delta_r, "b.-", ms=3)
            ax4.axhline(0, color="k", ls="--", alpha=0.5)
            ax4.set(xlabel=xlabel, ylabel="ΔΔ (°)")
            ax4.grid(alpha=0.3)
            ax4.set_title("Delta residual")

            self.fig.tight_layout()
            self.canvas.draw()
        except Exception as e:
            self.log(f"✗ Plot error: {e}")

    def _generate_preview(self) -> None:
        """Preview curve from current model params.

        - Data loaded: use real wavelengths + AOI
        - No data: default λ=[300,1700] nm step 5, AOI=70°
        """
        try:
            if self.wavelengths is not None:
                wavelengths = self.wavelengths
                aois = self.aois
                self.log(f"→ 使用已导入数据预览: {len(wavelengths)} points")
            else:
                wavelengths = np.arange(300.0, 1700.5, 5.0)
                aois = np.full_like(wavelengths, 70.0)
                self.log(f"→ 无数据，使用默认预览: λ=[300,1700] nm, AOI=70°, N={len(wavelengths)}")  # noqa: RUF001

            orig_wl = self.wavelengths
            orig_aois = self.aois
            orig_psi = self.psi_meas
            orig_delta = self.delta_meas

            self.wavelengths = wavelengths
            self.aois = aois
            self.psi_meas = np.zeros_like(wavelengths)
            self.delta_meas = np.zeros_like(wavelengths)

            psi_pred, delta_pred = self.predict()

            self.wavelengths = orig_wl
            self.aois = orig_aois
            self.psi_meas = orig_psi
            self.delta_meas = orig_delta

            x_pred, xlabel, idx_pred = self._x_for(wavelengths)
            psi_p_sorted = psi_pred[idx_pred]
            delta_p_sorted = delta_pred[idx_pred]

            self.fig.clear()
            ax1 = self.fig.add_subplot(211)
            ax1.plot(x_pred, psi_p_sorted, "b-", lw=2, label="Ψ (model)")
            if orig_wl is not None:
                x_meas, _, idx_meas = self._x_for(orig_wl)
                ax1.plot(x_meas, np.asarray(orig_psi)[idx_meas], "r.", ms=3, alpha=0.55, label="Ψ (meas)")
            ax1.set(xlabel=xlabel, ylabel="Ψ (°)", title="Model Preview")
            ax1.legend(fontsize=9)
            ax1.grid(alpha=0.3)

            ax2 = self.fig.add_subplot(212)
            ax2.plot(x_pred, delta_p_sorted, "g-", lw=2, label="Δ (model)")
            if orig_wl is not None:
                ax2.plot(x_meas, np.asarray(orig_delta)[idx_meas], "r.", ms=3, alpha=0.55, label="Δ (meas)")
            ax2.set(xlabel=xlabel, ylabel="Δ (°)")
            ax2.legend(fontsize=9)
            ax2.grid(alpha=0.3)

            self.fig.tight_layout()
            self.canvas.draw()
            self.log("✓ 曲线已生成")
        except Exception as e:
            self.log(f"✗ Preview error: {e}")

    # =====================================================================
    # Results
    # =====================================================================

    def update_results_table(self) -> None:
        """Structured results text grouped by (layer, osc) (bounds / 1-sigma / quality).

        Same-kind oscillators on the same layer are split into distinct
        groups using the osc_idx from the fitted param name. A single
        oscillator appears as 'sub  (Lorentz)'; multiple oscillators become
        'sub  (Lorentz #0)', 'sub  (Lorentz #1)', etc.
        """
        if self.last_result is None:
            return
        self.result_text.delete("1.0", tk.END)
        self.result_text.tag_configure("header", foreground="#0066cc", font=("Consolas", 9, "bold"))
        self.result_text.tag_configure("subhdr", foreground="#444444")
        self.result_text.tag_configure("fixed", foreground="#888888")
        self.result_text.tag_configure("warn", foreground="#cc6600", font=("Consolas", 9, "bold"))
        self.result_text.tag_configure("ok", foreground="#007733", font=("Consolas", 9, "bold"))

        fr = self.last_result
        param_info = fr.param_info
        errs = fr.param_err

        # Group key: (layer, kind, osc_idx). Thicknesses use kind="".
        groups: dict[tuple[str, str, int], list] = {}
        for i, p in enumerate(param_info):
            layer, kind, osc_idx, pname = _parse_param_name(p["name"])
            param = p.get("param")
            err = errs[i] if errs is not None and i < len(errs) else None
            groups.setdefault((layer, kind, osc_idx), []).append(
                (pname, p["value"], param, err),
            )

        self.result_text.insert(tk.END, "┌─ Fit Results \n", "header")
        # Iterate group keys in encounter order so output is stable.
        seen_order: list[tuple[str, str, int]] = []
        for i, p in enumerate(param_info):
            key = _parse_param_name(p["name"])[:3]
            if key not in seen_order:
                seen_order.append(key)
        for layer_name, kind, osc_idx in seen_order:
            items = groups[(layer_name, kind, osc_idx)]
            if not kind:
                # thickness row(s)
                if len(items) == 1:
                    header = f"  {layer_name}  (thickness)"
                else:
                    header = f"  {layer_name}  (thickness #{osc_idx})"
            else:
                # Count oscillators with this kind on this layer so we can
                # only emit the '#N' suffix when there are multiple.
                same_kind_count = sum(
                    1 for (ly, k, _oi) in seen_order if ly == layer_name and k == kind
                )
                if same_kind_count > 1:
                    header = f"  {layer_name}  ({kind} #{osc_idx})"
                else:
                    header = f"  {layer_name}  ({kind})"
            self.result_text.insert(tk.END, header + "\n", "header")
            for pname, v, param, err in items:
                val_str = _fmt_num(v)
                if param is not None and not param.vary:
                    var_str = "   (fixed)"
                    tag = "fixed"
                else:
                    if err is not None and np.isfinite(err):
                        var_str = f"  +/- {_fmt_num(err)}"
                    else:
                        var_str = "   (vary)"
                    tag = "subhdr"
                bnd_str = "  " + _fmt_bounds(param) if param is not None else ""
                self.result_text.insert(
                    tk.END, f"    {pname:<10} = {val_str:<16}{var_str:<16}{bnd_str}\n", tag,
                )
            self.result_text.insert(tk.END, "\n", "subhdr")

        # Quality
        self.result_text.insert(tk.END, "-------- Quality --------\n", "header")
        n_data = 2 * len(self.wavelengths) if self.wavelengths is not None else 0
        n_vary = fr.n_vary
        dof = max(n_data - n_vary, 1)
        self.result_text.insert(tk.END, f"  RMSE Psi     = {fr.rmse_psi:.4e} deg\n", "subhdr")
        self.result_text.insert(tk.END, f"  RMSE Delta   = {fr.rmse_delta:.4e} deg\n", "subhdr")
        self.result_text.insert(tk.END, f"  chi2_red     = {fr.chi2_red:.4e}   (DOF = {dof})\n", "subhdr")
        self.result_text.insert(tk.END, f"  N data       = {n_data}   (N vary = {n_vary})\n", "subhdr")
        self.result_text.insert(tk.END, f"  Nfev         = {fr.nfev}\n", "subhdr")
        if fr.rmse_psi is not None:
            if fr.rmse_psi > 5.0:
                verdict = "WARN  (RMSE > 5 deg; check bounds)"
                tag = "warn"
            elif fr.rmse_psi > 0.5:
                verdict = "OK    (some residual)"
                tag = "subhdr"
            else:
                verdict = "GOOD  (RMSE < 0.5 deg)"
                tag = "ok"
            self.result_text.insert(tk.END, f"  Verdict      = {verdict}\n", tag)

    # =====================================================================
    # Debounced live update
    # =====================================================================

    def _schedule_auto_regen(self) -> None:
        if self._auto_regen_after_id is not None:
            with contextlib.suppress(Exception):
                self.frame.after_cancel(self._auto_regen_after_id)
        self._auto_regen_after_id = self.frame.after(
            self._auto_regen_delay_ms, self._do_auto_regen,
        )

    def _do_auto_regen(self) -> None:
        self._auto_regen_after_id = None
        if self.wavelengths is None:
            return
        with contextlib.suppress(Exception):
            self.update_plot()

    # =====================================================================
    # Tools (dialogs implemented in gui/fitter_tools.py)
    # =====================================================================

    def _action_invert_to_nk(self) -> None:
        from se_ellipsometry.gui.fitter_tools import show_invert_dialog

        show_invert_dialog(self)

    def _action_fit_epsilon_analytic(self) -> None:
        from se_ellipsometry.gui.fitter_tools import show_fit_epsilon_dialog

        show_fit_epsilon_dialog(self)

    def _action_show_epsilon2(self) -> None:
        from se_ellipsometry.gui.fitter_tools import show_epsilon_spectrum

        show_epsilon_spectrum(self)

    def _action_bspline_inversion(self) -> None:
        """Open the B-spline inversion dialog (bare substrate)."""
        from se_ellipsometry.gui.fitter_tools import show_bspline_dialog

        show_bspline_dialog(self)

    def _action_export_substrate_oscillators(self) -> None:
        """Write the substrate's dispersion models (oscillator params) to CSV.

        Inverse of `_action_import_oscillators_csv`: lets the user archive
        the current substrate (e.g., a Lorentz+TaucLorentz fit from a
        previous B-spline + eps-fit chain) and reload it later in another
        session or as a different sample's initial substrate guess.

        Requires the substrate to actually carry dispersion models -- if it
        is still the default Cauchy placeholder or empty, we abort with
        a clear message.
        """
        from se_ellipsometry.gui.shared_widgets import (
            export_substrate_oscillators_csv,
            pick_save_path,
        )

        if not self.layers or not self.layers[0].is_substrate:
            messagebox.showwarning(
                "No substrate", "No substrate layer found.", parent=self.frame,
            )
            return
        sub = self.layers[0]
        if not sub.dispersion_models:
            messagebox.showwarning(
                "Empty substrate",
                "Substrate has no dispersion models. Run Apply-to-substrate "
                "from the Fit-analytic-ε or B-spline dialog first.",
                parent=self.frame,
            )
            return
        path = pick_save_path(
            self.frame, default_name="substrate_oscillators.csv",
        )
        if not path:
            return
        try:
            n = export_substrate_oscillators_csv(sub, path)
        except Exception as e:
            messagebox.showerror("Export failed", str(e), parent=self.frame)
            self.log(f"  ✗ Export substrate oscillators failed: {e}")
            return
        self.log(
            f"  ✓ Substrate oscillators exported ({n} model(s)) -> {path}"
        )
        messagebox.showinfo(
            "Export complete",
            f"Wrote {n} oscillator(s) to:\n{path}\n\n"
            "Re-import via the 'Import oscillators (CSV)' button in the "
            "Model section.",
            parent=self.frame,
        )

    def _action_export_substrate_nk(self) -> None:
        """Write the substrate's n(λ), k(λ) curves as a standard nk file.

        Format matches the SE industry convention (refractiveindex.info,
        Woollam WVASE, Horiba, etc.): `#`-prefixed header comments +
        `wavelength_nm, n, k` columns on an ascending wavelength grid.

        NB: The exported values reflect whatever is currently in
        `tab.layers[0].dispersion_models`. After Apply-to-substrate
        from the eps-fit / B-spline dialog, those values come from the
        **ε-space** fit (minimising residuals in ε, not Ψ, Δ). For the
        gold-standard Ψ/Δ-refined substrate, click **Fit** in the Fitter
        tab FIRST (this runs the layered fit and refines every varied
        substrate parameter against the measured Ψ, Δ), THEN export.
        For bare-substrate data this is the difference between an
        estimate and a publication-grade result.

        Wavelength grid selection:
          - If measurement data is loaded (and trimmed), use that grid
            so the curves align with the measured Ψ, Δ.
          - Otherwise synthesize a sensible default (250–1700 nm, 200 pts)
            spanning the typical SE range.
        """
        from se_ellipsometry.gui.shared_widgets import (
            export_substrate_nk,
            pick_save_path,
        )

        if not self.layers or not self.layers[0].is_substrate:
            messagebox.showwarning(
                "No substrate", "No substrate layer found.", parent=self.frame,
            )
            return
        sub = self.layers[0]
        if not sub.dispersion_models:
            messagebox.showwarning(
                "Empty substrate",
                "Substrate has no dispersion models. Run Apply-to-substrate "
                "from the Fit-analytic-ε or B-spline dialog first.",
                parent=self.frame,
            )
            return
        if self.wavelengths is not None and len(self.wavelengths) > 0:
            wl = np.asarray(self.wavelengths, dtype=float)
            grid_desc = (
                f"loaded grid ({len(wl)} pts, "
                f"λ∈[{wl.min():.1f}, {wl.max():.1f}] nm)"
            )
        else:
            wl = np.linspace(250.0, 1700.0, 200)
            grid_desc = "default grid (250–1700 nm, 200 pts)"
        path = pick_save_path(
            self.frame, default_name="substrate.nk",
        )
        if not path:
            return
        try:
            n = export_substrate_nk(sub, wl, path)
        except Exception as e:
            messagebox.showerror("Export failed", str(e), parent=self.frame)
            self.log(f"  ✗ Export substrate nk failed: {e}")
            return
        # Reminder that the substrate's params were NOT Ψ/Δ-refined unless
        # the user already ran a layered Fit above. This is the "Option A"
        # documentation: clear log, no silent behaviour change.
        if not self.fit_result:
            self.log(
                f"  ℹ Substrate nk exported ({n} rows, {grid_desc}) "
                f"-> {path}"
            )
            self.log(
                "    NOTE: values are from the ε-space fit. For Ψ/Δ-refined "
                "results, click Fit in the Fitter tab first, then re-export."
            )
        else:
            self.log(
                f"  ✓ Substrate nk exported ({n} rows, {grid_desc}) "
                f"-> {path} (Ψ/Δ-refined: chi2_red={self.fit_result.get('chi2_red', float('nan')):.3e})"
            )
        messagebox.showinfo(
            "Export complete",
            f"Wrote {n} rows to:\n{path}\n\n"
            f"Grid: {grid_desc}\n\n"
            "Format: standard nk (# header + wavelength_nm,n,k).",
            parent=self.frame,
        )

    def _action_import_oscillators_csv(self) -> None:
        """Load oscillators from a CSV exported by the eps-fit dialog.

        Replaces the substrate's `dispersion_models` with the imported
        list (after confirming with the user if the substrate already
        has models). Logs the result so the change is visible in the
        Log panel.
        """
        from se_ellipsometry.gui.shared_widgets import (
            import_oscillators_to_layer,
            pick_oscillator_csv,
        )

        if not self.layers or not self.layers[0].is_substrate:
            messagebox.showwarning(
                "No substrate", "No substrate layer found.",
            )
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
            self.log(f"✗ Import oscillators failed: {e}")
            return
        self.log(f"✓ Imported {n} oscillator(s) into substrate from {path}")
        self._render_layer_widgets()
        self._refresh_diagram()

    def _require_data(self) -> bool:
        if self.psi_meas is None or self.wavelengths is None:
            messagebox.showwarning("No data", "请先导入数据")
            return False
        return True

    # -----------------------------------------------------------------
    # Sub-range (wavelength trim) helpers
    # -----------------------------------------------------------------

    def _update_data_label(self) -> None:
        """Refresh the [1 Data] header label.

        Shows the active (post-trim) wavelength range + point count, and
        when a trim is active, an extra "(of M)" reminder + the original
        range so the user can see at a glance how much was discarded.
        """
        if self.wavelengths is None or len(self.wavelengths) == 0:
            return
        fname = (self.data_file or "").split("/")[-1].split("\\")[-1]
        wl = np.asarray(self.wavelengths, dtype=float)
        ao = np.asarray(self.aois, dtype=float)
        n_active = len(wl)
        trim_suffix = ""
        if self._trim_active and self._orig_wavelengths is not None:
            orig_wl = self._orig_wavelengths
            trim_suffix = (
                f"  (of {len(orig_wl)} originally, "
                f"was λ∈[{orig_wl.min():.1f}, {orig_wl.max():.1f}])"
            )
        self.data_label.configure(
            text=(
                f"{fname}  |  N={n_active}{trim_suffix}  |  "
                f"λ∈[{wl.min():.1f}, {wl.max():.1f}] nm  |  "
                f"AOI∈[{ao.min():.1f}, {ao.max():.1f}]°"
            )
        )

    def _update_trim_buttons_state(self) -> None:
        """Enable Reset only when a trim is currently active; Apply is
        enabled whenever data is loaded."""
        if not hasattr(self, "trim_apply_btn"):
            return  # UI not built yet (called from __init__ order)
        if self.wavelengths is None:
            self.trim_apply_btn.state(["disabled"])
            self.trim_reset_btn.state(["disabled"])
            return
        self.trim_apply_btn.state(["!disabled"])
        if self._trim_active:
            self.trim_reset_btn.state(["!disabled"])
        else:
            self.trim_reset_btn.state(["disabled"])

    def _action_apply_trim(self) -> None:
        """Restrict the active dataset to wl ∈ [wl_min_var, wl_max_var].

        No-op (with a status message) if the requested range covers
        exactly the current data, so the user can spam Apply without
        making things worse. Reverse-range entries (min > max) are
        auto-swapped. We use a boolean mask rather than np.searchsorted
        so the function also handles non-monotonic wl grids (rare but
        observed when measurements from multiple AOI scans are stacked).
        """
        if not self._require_data():
            return
        if self._orig_wavelengths is None:
            messagebox.showwarning(
                "No data", "Load a CSV first.", parent=self.frame,
            )
            return
        try:
            lo = float(self.wl_min_var.get())
            hi = float(self.wl_max_var.get())
        except (ValueError, tk.TclError) as e:
            messagebox.showerror("Bad input", f"Could not parse range: {e}")
            return
        if lo > hi:
            lo, hi = hi, lo
            self.wl_min_var.set(lo)
            self.wl_max_var.set(hi)
        # Inclusive mask (no epsilon -- data are floats with >1 pm spacing,
        # boundary tolerance isn't a real concern at SE resolution).
        mask = (self._orig_wavelengths >= lo) & (self._orig_wavelengths <= hi)
        n_keep = int(mask.sum())
        if n_keep < 3:
            messagebox.showwarning(
                "Too few points",
                f"Range [{lo:.1f}, {hi:.1f}] nm keeps only "
                f"{n_keep} point(s); need at least 3 for fitting.",
                parent=self.frame,
            )
            return
        n_orig = len(self._orig_wavelengths)
        if n_keep == n_orig:
            # User applied the same range again (or the range covers
            # everything). Clear any stale trim state but don't mutate.
            if self._trim_active:
                self._trim_active = False
                self._update_data_label()
                self._update_trim_buttons_state()
                self.log(f"  Sub-range already covers all {n_keep} points; no trim active.")
            else:
                self.log(f"  Sub-range covers all {n_keep} points; nothing to trim.")
            return
        self.wavelengths = self._orig_wavelengths[mask].copy()
        self.aois = self._orig_aois[mask].copy()
        self.psi_meas = self._orig_psi_meas[mask].copy()
        self.delta_meas = self._orig_delta_meas[mask].copy()
        self.wl = self.wavelengths
        self.last_aoi_arr = self.aois.copy()
        self._trim_active = True
        self._update_data_label()
        self._update_trim_buttons_state()
        self.log(
            f"  ✓ Sub-range applied: λ∈[{lo:.1f}, {hi:.1f}] nm "
            f"keeps {n_keep}/{n_orig} points "
            f"({n_orig - n_keep} dropped)"
        )
        # Drop cached inversions -- they were computed on the previous
        # grid and would otherwise desync from the new wavelength grid
        # used by the eps-fit dialog.
        for attr in ("last_inversion", "last_bspline", "last_eps_fit"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        # Re-render the main fit plot with the trimmed dataset.
        try:
            self.update_plot()
        except Exception as e:
            self.log(f"  ! update_plot after trim failed: {e}")

    def _action_reset_trim(self) -> None:
        """Restore the full dataset snapshotted at Load."""
        if self._orig_wavelengths is None:
            return
        self.wavelengths = self._orig_wavelengths.copy()
        self.aois = self._orig_aois.copy()
        self.psi_meas = self._orig_psi_meas.copy()
        self.delta_meas = self._orig_delta_meas.copy()
        self.wl = self.wavelengths
        self.last_aoi_arr = self.aois.copy()
        self._trim_active = False
        # Snap the Sub-range entries back to the original bounds too
        try:
            self.wl_min_var.set(float(self._orig_wavelengths.min()))
            self.wl_max_var.set(float(self._orig_wavelengths.max()))
        except (AttributeError, tk.TclError):
            pass
        self._update_data_label()
        self._update_trim_buttons_state()
        self.log(
            f"  ✓ Sub-range reset: restored all {len(self._orig_wavelengths)} points"
        )
        # Same cache invalidation as Apply
        for attr in ("last_inversion", "last_bspline", "last_eps_fit"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        try:
            self.update_plot()
        except Exception as e:
            self.log(f"  ! update_plot after reset failed: {e}")

    # Backward-compat alias used by tools / tests
    @property
    def wl(self):
        return self.wavelengths

    @wl.setter
    def wl(self, v):
        self.wavelengths = v


__all__ = ["FitterTab"]
