"""gui/shared_widgets -- reusable Tk widgets used by both Generate and Fit tabs.

Phase 4: implements the minimal reusable widget set.

Widgets:
    ParamRow               -- one refnx.Parameter row (value/lb/ub/vary Entry)
    SourcePicker           -- Combobox to pick a Layer's RI source
    DispersionModelCard    -- one analytic dispersion model with ParamRow list
    embed_matplotlib       -- FigureCanvasTkAgg + NavigationToolbar2Tk helper

Design notes:
    These widgets are PURE-PRESENTATION. They display Parameter values and
    emit Tk variable changes via trace callbacks. The owning tab subscribes
    to those traces and writes back into the layer's refnx.Parameter
    objects via sync_from_gui. This keeps the new package's layer model
    ("pure data, no GUI state") invariant intact.

    The legacy v0.4.1 sync-debounce pattern (`_syncing_to_gui` flag) is
    preserved here: when a Tab writes back into widgets (e.g. after a fit),
    the trace handlers should NOT then re-read stale val_var values.
"""

from __future__ import annotations

import contextlib
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from se_ellipsometry.core.dispersion import DISPERSION_KINDS, DISPERSION_PRESETS
from se_ellipsometry.core.layer import Layer

# ---------------------------------------------------------------------------
# ParamRow
# ---------------------------------------------------------------------------


class ParamRow(ttk.Frame):
    """A single refnx.Parameter row: value / lb / ub / vary widgets.

    Provenance: SE_GUIFit_v0.9.8.py:3672-3763 (legacy ParamRow).

    on_change fires when the user edits the value field (a write trace
    on val_var). on_vary_change fires when the user clicks the vary
    checkbox (a Checkbutton ``command=`` callback, NOT a trace -- so
    programmatic ``vary_var.set(...)`` does NOT trigger it; use
    :meth:`set_vary` for programmatic updates). on_bounds_change fires
    when the user edits either lb or ub (write traces on lb_var /
    ub_var; programmatic :meth:`set_bounds` does NOT trigger it).

    Why three callbacks instead of one: a single ``on_change(name, value,
    vary, bounds)`` would be cleaner, but every existing caller already
    passes a 2-arg ``on_change(pname, value)``. Keeping the signature
    stable and adding sibling callbacks is the smallest correct change.
    """

    def __init__(
        self,
        parent: tk.Misc,
        name: str,
        default_value: float,
        bounds: tuple[float, float],
        vary: bool = True,
        compact: bool = False,
        on_change: Callable[[float], None] | None = None,
        on_vary_change: Callable[[bool], None] | None = None,
        on_bounds_change: Callable[[tuple[float, float]], None] | None = None,
    ):
        super().__init__(parent)
        self.name = name
        self._on_change = on_change
        self._on_vary_change = on_vary_change
        self._on_bounds_change = on_bounds_change
        # Tk variables
        self.val_var = tk.StringVar(value=f"{default_value:.6g}")
        self.lb_var = tk.StringVar(value=f"{bounds[0]:.6g}")
        self.ub_var = tk.StringVar(value=f"{bounds[1]:.6g}")
        self.vary_var = tk.BooleanVar(value=bool(vary))

        # Layout -- wider value/lb/ub so values like '0.012345'
        # don't get truncated. Name column is 5-6 chars (Am, Br, En, ...).
        # Width budget for the whole row at natural size:
        #   label 6 + val 11 + lb 9 + ub 9 + vary 5 = 40 chars plus padx.
        # On a narrow left panel this is the floor; on a wide panel the
        # val column stretches (column weight) so longer fitted values
        # stay fully visible instead of clipping at the right edge.
        w_val = 11 if compact else 13
        w_bnd = 9 if compact else 11
        # Column weights: column 1 (val) stretches when parent has extra
        # horizontal space; columns 0/2/3/4 keep their natural width.
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)  # val: stretches
        self.columnconfigure(2, weight=0)
        self.columnconfigure(3, weight=0)
        self.columnconfigure(4, weight=0)
        ttk.Label(self, text=name, width=6).grid(row=0, column=0, sticky="w", padx=2)
        ttk.Entry(
            self, textvariable=self.val_var, width=w_val,
        ).grid(row=0, column=1, padx=2, sticky="ew")
        ttk.Entry(self, textvariable=self.lb_var, width=w_bnd).grid(row=0, column=2, padx=2)
        ttk.Entry(self, textvariable=self.ub_var, width=w_bnd).grid(row=0, column=3, padx=2)
        # Checkbutton uses ``command=`` so user clicks fire the callback,
        # but programmatic ``vary_var.set(...)`` (via set_vary / _sync)
        # does NOT. This avoids feedback loops when the GUI is being
        # refreshed from the model after fit.
        ttk.Checkbutton(
            self, text="vary", variable=self.vary_var,
            command=self._on_vary_toggle,
        ).grid(row=0, column=4, padx=2)

        # Trace: when user changes value, notify via callback
        if on_change is not None:
            self.val_var.trace_add("write", lambda *_: on_change(name, self.value()))
        # Traces: when user edits lb / ub, fire on_bounds_change with
        # the latest (lb, ub) pair. Programmatic set_bounds() bypasses
        # these because we use .set() on the StringVar but also flip a
        # short-lived _suppress_bounds_trace flag (see set_bounds).
        if on_bounds_change is not None:
            self._suppress_bounds_trace = False
            self._make_bounds_trace(on_bounds_change)

    def _make_bounds_trace(self, cb: Callable[[tuple[float, float]], None]) -> None:
        def _trace(*_):
            if self._suppress_bounds_trace:
                return
            # User typed a non-numeric character mid-edit; ignore.
            with contextlib.suppress(ValueError):
                cb(self.name, self.bounds())

        self.lb_var.trace_add("write", _trace)
        self.ub_var.trace_add("write", _trace)

    def value(self) -> float:
        try:
            return float(self.val_var.get())
        except ValueError:
            return 0.0

    def set_value(self, v: float) -> None:
        """Programmatic value update; does NOT fire on_change (string trace
        would re-fire on_change on every set -- intentional for symmetry
        with refnx semantics where the model owns the value, but caller
        is responsible for any model-side updates).
        """
        self.val_var.set(f"{v:.6g}")

    def bounds(self) -> tuple[float, float]:
        try:
            return (float(self.lb_var.get()), float(self.ub_var.get()))
        except ValueError:
            return (0.0, 1.0)

    def vary(self) -> bool:
        return bool(self.vary_var.get())

    def set_vary(self, v: bool) -> None:
        """Programmatic vary update; does NOT fire on_vary_change.

        Use this to sync the checkbox state from the model after a fit
        or other refnx-driven update -- the model is the source of
        truth, so we don't want the sync to bounce back into the model.
        """
        self.vary_var.set(bool(v))

    def set_bounds(self, bounds: tuple[float, float]) -> None:
        """Programmatic bounds update; does NOT fire on_bounds_change.

        Symmetric with :meth:`set_vary`. Use this to seed lb/ub from
        the model after a rebuild (e.g. the post-fit
        ``_render_layer_widgets`` path) so we don't loop the value
        back into the model.
        """
        if not hasattr(self, "_suppress_bounds_trace"):
            # on_bounds_change was never wired; set silently.
            self.lb_var.set(f"{float(bounds[0]):.6g}")
            self.ub_var.set(f"{float(bounds[1]):.6g}")
            return
        self._suppress_bounds_trace = True
        try:
            self.lb_var.set(f"{float(bounds[0]):.6g}")
            self.ub_var.set(f"{float(bounds[1]):.6g}")
        finally:
            self._suppress_bounds_trace = False

    def _on_vary_toggle(self) -> None:
        """User clicked the vary Checkbutton. Fire the change callback."""
        if self._on_vary_change is not None:
            self._on_vary_change(self.name, bool(self.vary_var.get()))


# ---------------------------------------------------------------------------
# SourcePicker
# ---------------------------------------------------------------------------


class SourcePicker(ttk.LabelFrame):
    """Combobox to pick a Layer's RI source: csv | csv_osi | model | db | mixed."""

    SOURCES = ("model", "csv", "csv_osi", "db", "mixed")

    def __init__(self, parent: tk.Misc, on_change: Callable[[str], None]):
        super().__init__(parent, text="RI source")
        self._on_change = on_change
        self.var = tk.StringVar(value="model")
        cb = ttk.Combobox(
            self,
            textvariable=self.var,
            values=list(self.SOURCES),
            state="readonly",
            width=8,
        )
        cb.grid(row=0, column=0, padx=2, pady=2)
        cb.bind("<<ComboboxSelected>>", lambda _: on_change(self.var.get()))


# ---------------------------------------------------------------------------
# DispersionModelCard
# ---------------------------------------------------------------------------


class DispersionModelCard(ttk.LabelFrame):
    """One analytic dispersion model: kind Combobox + ParamRow list + remove button.

    Parameters
    ----------
    vary_getter : callable(pname) -> bool, optional
        If provided, called for each oscillator param when the card
        rebuilds; the returned bool seeds that param's vary checkbox.
        Used by FitterTab to seed ParamRows from ``dm.param_dict[p].vary``
        so the GUI reflects the model state across rebuilds (notably the
        rebuild triggered by ``_sync_fitted_to_gui`` after Fit).
    bounds_getter : callable(pname) -> (lb, ub), optional
        Same idea for bounds: seeds each ParamRow's lb / ub Entry from
        the model at rebuild time. Caller passes ``dm.param_dict[p].bounds``
        (handling refnx Interval vs tuple transparently). Without this,
        rebuilds revert bounds to ``DISPERSION_PRESETS`` values and the
        user's manual narrow bounds are silently lost after Fit.
    on_vary_change : callable(pname, new_vary) -> None, optional
        Forwarded to each ParamRow so user clicks on the vary checkbox
        propagate back to the caller (typically updates
        ``dm.param_dict[pname].vary``).
    on_bounds_change : callable(pname, (lb, ub)) -> None, optional
        Forwarded to each ParamRow so user edits on the lb / ub Entry
        propagate back to the caller (typically updates
        ``dm.param_dict[pname].bounds``).
    """

    def __init__(
        self,
        parent: tk.Misc,
        kind: str,
        on_kind_change: Callable[[str], None],
        on_remove: Callable[[], None],
        on_param_change: Callable | None = None,
        on_vary_change: Callable | None = None,
        on_bounds_change: Callable | None = None,
        vary_getter: Callable | None = None,
        bounds_getter: Callable | None = None,
    ):
        super().__init__(parent, text=f"Dispersion ({kind})")
        self.kind = kind
        self._on_kind_change = on_kind_change
        self._on_remove = on_remove
        self._on_param_change = on_param_change
        self._on_vary_change = on_vary_change
        self._on_bounds_change = on_bounds_change
        self._vary_getter = vary_getter
        self._bounds_getter = bounds_getter
        self._syncing_to_gui = False  # v0.4.1 debounce

        # Top row: kind + remove (kind Combobox stretches, Remove stays fixed)
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew", padx=2, pady=2)
        top.columnconfigure(0, weight=1)  # kind Combobox column stretches
        top.columnconfigure(1, weight=0)  # Remove button column fixed
        self.kind_var = tk.StringVar(value=kind)
        kind_cb = ttk.Combobox(
            top,
            textvariable=self.kind_var,
            values=list(DISPERSION_KINDS),
            state="readonly",
            width=12,
        )
        kind_cb.grid(row=0, column=0, padx=2, sticky="ew")
        kind_cb.bind(
            "<<ComboboxSelected>>",
            lambda *_: on_kind_change(self.kind_var.get()),
        )
        ttk.Button(top, text="Remove", command=on_remove).grid(row=0, column=1, padx=2)

        # Param rows
        self._param_rows: dict[str, ParamRow] = {}
        self._rebuild_params()

    def _rebuild_params(self) -> None:
        # Clear existing
        for child in list(self.winfo_children()):
            if isinstance(child, ParamRow):
                child.destroy()
        self._param_rows.clear()
        # Let the param rows stretch with the card so the val entry gets
        # more room on a wide card (and stays visible end-to-end on a
        # narrow one). The card sits inside a fill="x" container, so we
        # usually get extra horizontal space.
        self.columnconfigure(0, weight=1)
        # Build from preset
        preset = DISPERSION_PRESETS.get(self.kind, {})
        for i, (pname, (val, bounds)) in enumerate(preset.items()):
            # v0.4.1+ (2026-08-08): honor the model-side vary flag so
            # that a post-fit rebuild doesn't snap all checkboxes back
            # to ON. Caller that wants fresh-ON-for-everything (e.g.
            # generator / kind-change) just leaves vary_getter=None.
            vary = bool(self._vary_getter(pname)) if self._vary_getter else True
            # v0.4.2+ (2026-08-08): same idea for bounds -- without
            # this, _render_layer_widgets (post-fit) reverts lb/ub to
            # DISPERSION_PRESETS values and silently overwrites any
            # user-narrowed bounds.
            if self._bounds_getter is not None:
                b = tuple(self._bounds_getter(pname))
                # Sanity: fall back to preset if getter produced garbage
                # (e.g. pname not in dm, weird bounds type).
                if len(b) == 2 and all(isinstance(x, (int, float)) for x in b):
                    bounds = (float(b[0]), float(b[1]))
            row = ParamRow(
                self,
                pname,
                val,
                bounds,
                vary=vary,
                on_change=self._on_param_change,
                on_vary_change=self._on_vary_change,
                on_bounds_change=self._on_bounds_change,
            )
            row.grid(row=i + 1, column=0, sticky="ew", padx=2, pady=1)
            self._param_rows[pname] = row

    def set_kind(self, kind: str) -> None:
        """Re-render param rows when kind changes."""
        if kind == self.kind:
            return
        self.kind = kind
        self.kind_var.set(kind)
        self._rebuild_params()

    def values(self) -> dict[str, float]:
        return {pname: row.value() for pname, row in self._param_rows.items()}

    def set_values(self, **kwargs) -> None:
        """Update multiple param values (used after fit)."""
        self._syncing_to_gui = True
        try:
            for k, v in kwargs.items():
                if k in self._param_rows:
                    self._param_rows[k].set_value(v)
        finally:
            self._syncing_to_gui = False


# ---------------------------------------------------------------------------
# matplotlib embedding helper
# ---------------------------------------------------------------------------


def embed_matplotlib(parent: tk.Misc, figure: Figure) -> tuple[FigureCanvasTkAgg, NavigationToolbar2Tk]:
    """Embed a matplotlib Figure into a Tk widget, return (canvas, toolbar)."""
    canvas = FigureCanvasTkAgg(figure, master=parent)
    canvas.draw()
    toolbar = NavigationToolbar2Tk(canvas, parent)
    toolbar.update()
    canvas.get_tk_widget().pack(fill="both", expand=True)
    return canvas, toolbar


# ---------------------------------------------------------------------------
# Scrollable frame
# ---------------------------------------------------------------------------


def make_scrollable_frame(
    parent: tk.Misc,
) -> tuple[ttk.Frame, ttk.Scrollbar]:
    """Create a vertically-scrollable container inside parent.

    Returns
    -------
    inner : ttk.Frame
        Put your widgets in this frame; they will scroll when the content
        overflows the visible area.
    scrollbar : ttk.Scrollbar
        The vertical scrollbar widget. The caller may pack this however
        they like; typically it's `pack(side="right", fill="y")` next to
        `inner.pack(side="left", fill="both", expand=True)`.

    Implementation
    --------------
    Uses a tk.Canvas + tk.Frame (NOT ttk.Frame) for the viewport. Canvas
    tracks the scrollregion via `bbox('all')`, which we update on every
    `<Configure>` event on the inner frame so the scrollbar reflects the
    current content height. The previous Text+window_create approach
    worked but hid the scrollbar visually (borderless Text widget, 17 px
    default scrollbar -- easy to miss). The Canvas approach gives us a
    visible border around the scroll area and a proper scrollbar that
    we can style.
    """
    container = ttk.Frame(parent)
    # Use a tk.Canvas (not ttk.Canvas) so it accepts the scrollbar
    # border without theming surprises.
    canvas = tk.Canvas(
        container,
        highlightthickness=1,        # 1 px border so the scroll area
                                     # is visually distinct from the
                                     # surrounding widgets
        highlightbackground="#888888",
        borderwidth=0,
        takefocus=0,
    )
    scrollbar = ttk.Scrollbar(
        container, orient="vertical", command=canvas.yview,
    )
    canvas.configure(yscrollcommand=scrollbar.set)
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    # Use tk.Frame (not ttk.Frame) so its child widgets propagate their
    # preferred height correctly when the Canvas recomputes bbox('all').
    inner = tk.Frame(canvas, takefocus=0)
    window_id = canvas.create_window(
        0, 0, window=inner, anchor="nw",
    )

    def _on_inner_configure(_event):
        # Inner frame content changed size -- update scrollregion so the
        # scrollbar reflects the new content extent.
        canvas.configure(scrollregion=canvas.bbox("all"))

    def _on_canvas_configure(event):
        # Canvas resized -- keep the inner frame as wide as the canvas so
        # widgets that want fill="x" actually expand to fill.
        canvas.itemconfigure(window_id, width=event.width)

    inner.bind("<Configure>", _on_inner_configure)
    canvas.bind("<Configure>", _on_canvas_configure)

    # Mouse wheel scrolling (Windows / macOS / Linux)
    def _on_mousewheel(event):
        if event.num == 4:  # Linux scroll up
            delta = -1
        elif event.num == 5:  # Linux scroll down
            delta = 1
        else:
            # Windows / macOS: positive delta = scroll up
            delta = -1 if event.delta > 0 else 1
        canvas.yview_scroll(delta, "units")

    def _bind_wheel(_event):
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        canvas.bind_all("<Button-4>", _on_mousewheel)
        canvas.bind_all("<Button-5>", _on_mousewheel)

    def _unbind_wheel(_event):
        canvas.unbind_all("<MouseWheel>")
        canvas.unbind_all("<Button-4>")
        canvas.unbind_all("<Button-5>")

    canvas.bind("<Enter>", _bind_wheel)
    canvas.bind("<Leave>", _unbind_wheel)

    return inner, scrollbar


__all__ = [
    "DispersionModelCard",
    "ParamRow",
    "SourcePicker",
    "build_source_settings",
    "embed_matplotlib",
    "make_scrollable_frame",
    "pick_csv_file",
    "pick_save_path",
]


# ---------------------------------------------------------------------------
# File picker
# ---------------------------------------------------------------------------


def pick_csv_file(parent: tk.Misc) -> str | None:
    """File dialog for CSV input."""
    path = filedialog.askopenfilename(
        parent=parent,
        title="Select CSV file",
        filetypes=[("CSV files", "*.csv"), ("DAT files", "*.dat"), ("All files", "*.*")],
    )
    return path if path else None


def pick_save_path(parent: tk.Misc, default_name: str = "out.csv") -> str | None:
    """File dialog for save target."""
    path = filedialog.asksaveasfilename(
        parent=parent,
        title="Save as",
        defaultextension=Path(default_name).suffix,
        initialfile=default_name,
        filetypes=[("CSV files", "*.csv"), ("DAT files", "*.dat"), ("All files", "*.*")],
    )
    return path if path else None


def pick_oscillator_csv(parent: tk.Misc) -> str | None:
    """File dialog for selecting an oscillator CSV to import.

    Returns the chosen path, or None if the user cancelled.
    """
    path = filedialog.askopenfilename(
        parent=parent,
        title="Import oscillators from CSV",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
    )
    return path if path else None


def import_oscillators_to_layer(layer: Layer, csv_path: str | Path) -> int:
    """Replace a layer's dispersion_models with oscillators from a CSV file.

    The CSV (long format: model_idx,kind,pname,value,vary,lb,ub) is read by
    `se_ellipsometry.io.csv_oscillators.read_oscillators_csv`. Each
    returned model becomes a new DispersionModel on the layer, with
    values / vary / bounds populated from the CSV.

    Designed to be called from the main fit/generator panels to copy
    oscillators from the epsilon-fit dialog back into a stack layer.

    Returns the number of oscillators imported.
    """
    from se_ellipsometry.core.layer import DispersionModel
    from se_ellipsometry.io.csv_oscillators import read_oscillators_csv

    models = read_oscillators_csv(csv_path)
    new_dms: list[DispersionModel] = []
    for m in models:
        dm = DispersionModel(m["kind"])
        for pname, val in m["params"].items():
            if pname in dm.param_dict:
                dm.param_dict[pname].value = float(val)
            if pname in m["vary"] and pname in dm.param_dict:
                dm.param_dict[pname].vary = bool(m["vary"][pname])
            if pname in m["bounds"] and pname in dm.param_dict:
                # refnx Parameter.bounds may be an Interval object or a
                # plain (lb, ub) tuple -- coerce to a tuple.
                bnd = m["bounds"][pname]
                if hasattr(bnd, "lb") and hasattr(bnd, "ub"):
                    lb, ub = float(bnd.lb), float(bnd.ub)
                else:
                    lb, ub = float(bnd[0]), float(bnd[1])
                dm.param_dict[pname].bounds = (lb, ub)
        new_dms.append(dm)
    layer.dispersion_models = new_dms
    return len(new_dms)


def import_oscillators_csv_into_substrate(
    layer: Layer | None, parent: tk.Misc
) -> tuple[int, str] | None:
    """Ask for an oscillator CSV and import it into the given layer.

    Asks the user before switching a non-model substrate to the model
    source and before replacing oscillators that are already there.

    Returns (count, path) after a successful import, or None when the
    user cancelled. Reader errors are raised to the caller.
    """
    if layer is None or not layer.is_substrate:
        messagebox.showwarning("No substrate", "No substrate layer found.")
        return None
    if layer.source != "model":
        if not messagebox.askokcancel(
            "Switch substrate to model source?",
            "The substrate source is not 'model'. Importing oscillators "
            "will switch it to 'model' and replace its dispersion.",
        ):
            return None
        layer.source = "model"
    if layer.dispersion_models and any(
        m.param_dict for m in layer.dispersion_models
    ) and not messagebox.askokcancel(
        "Replace substrate oscillators?",
        f"Substrate currently has {len(layer.dispersion_models)} "
        "oscillator(s). Importing from CSV will replace them. "
        "Continue?",
    ):
        return None
    path = pick_oscillator_csv(parent)
    if not path:
        return None
    return import_oscillators_to_layer(layer, path), path


def export_substrate_oscillators_csv(layer: Layer, path: str | Path) -> int:
    """Write a populated substrate layer's dispersion models to an
    oscillator-importable CSV file (long format used by the rest of
    the package).

    Inverse of `import_oscillators_to_layer`. After Apply-to-substrate
    has populated `layer.dispersion_models` (typically with one or
    more Lorentz / TaucLorentz / Drude / ... models), the user can
    call this to save the current state to disk and reload it via
    Import oscillators (CSV) in a future session / different sample.

    Returns the number of oscillators written.
    """
    from se_ellipsometry.io.csv_oscillators import (
        dispersion_models_to_dicts,
        write_oscillators_csv,
    )

    dicts = dispersion_models_to_dicts(layer.dispersion_models)
    if not dicts:
        raise ValueError(
            "Substrate has no dispersion models to export. "
            "Apply an oscillator fit first."
        )
    return write_oscillators_csv(dicts, path)


def export_substrate_nk(
    layer: Layer,
    wavelength_nm: np.ndarray,
    path: str | Path,
    *,
    material_name: str | None = None,
    include_eps: bool = False,
) -> int:
    """Write the substrate's optical constants as a standard nk file.

    Format (matches the de-facto SE convention used by refractiveindex.info,
    refellips.RI, Woollam WVASE, Horiba, CompleteEASE, etc.):

        # Material: <name>             (only if material_name is provided)
        # Source: se-ellipsometry substrate fit
        # Generated: <UTC ISO timestamp>
        # Wavelength unit: um
        # wavelength_um,n,k[,eps1,eps2]
        <rows, sorted by ascending wavelength>

    **Wavelength is in micrometres (um)**, not nanometres. This matches
    the convention used by refractiveindex.info and refellips.RI --
    the file is directly loadable by `Layer(source="csv")` which calls
    `refellips.RI(path)` under the hood:

        np.loadtxt(path, skiprows=1, delimiter=",")
        _wav = vals[0] * 1000   # refellips converts um -> nm internally

    The "#" prefix on every line (including the column header) is
    deliberate: refellips.RI uses `np.loadtxt(skiprows=1)`, and numpy
    silently skips any line that begins with "#". The header line
    still has to be a comment so the data rows start on what
    loadtxt considers row 0.

    Default 3 columns (`wavelength_um, n, k`). Pass `include_eps=True`
    to append `eps1, eps2` columns after n/k (5-column variant kept
    for plotting / parity with the B-spline / eps-fit dialog CSV
    exports). refellips.RI ignores extra columns beyond the third, so
    `include_eps=True` is still loadable.

    Parameters
    ----------
    layer : Layer
        Substrate layer (with dispersion_models populated).
    wavelength_nm : ndarray
        Wavelength grid in **nanometres** (the convention used
        throughout se-ellipsometry). Will be converted to um before
        writing. Can be in any order; will be sorted ascending.
    path : path-like
        Destination CSV. Recommended extension is `.nk` but any
        text-file suffix works (we just write plain text).
    material_name : str, optional
        If given, written as `# Material: <name>` header comment.
    include_eps : bool
        Append `eps1, eps2` columns after `n, k`.

    Returns
    -------
    n_rows : int
        Number of data rows written (excluding header comments).
    """
    from se_ellipsometry.optics.se_epsilon import layer_epsilon

    wl = np.asarray(wavelength_nm, dtype=float)
    if wl.ndim != 1 or wl.size == 0:
        raise ValueError("wavelength_nm must be a non-empty 1D array")

    # Sort ascending by wavelength (industry-standard order) and
    # convert nm -> um (the file format expected by refellips.RI).
    order = np.argsort(wl, kind="mergesort")
    wl_sorted_nm = wl[order]
    wl_sorted_um = wl_sorted_nm / 1000.0
    eps1, eps2, n_arr, k_arr = layer_epsilon(layer, wl_sorted_nm)

    n_rows = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        # Every line starts with "#" so refellips.RI's
        # `np.loadtxt(skiprows=1)` correctly skips the header rows and
        # lands on data.
        if material_name:
            f.write(f"# Material: {material_name}\n")
        f.write("# Source: se-ellipsometry substrate fit\n")
        f.write("# Generated: " + _utc_now_iso() + "\n")
        f.write("# Wavelength unit: um\n")

        # Column header (commented so refellips skips it)
        header = ["wavelength_um", "n", "k"]
        if include_eps:
            header += ["eps1", "eps2"]
        f.write("# " + ",".join(header) + "\n")

        # Data rows
        for i in range(len(wl_sorted_um)):
            row = [
                f"{float(wl_sorted_um[i]):.6f}",
                f"{float(n_arr[i]):.6f}",
                f"{float(k_arr[i]):.6f}",
            ]
            if include_eps:
                row += [
                    f"{float(eps1[i]):.6f}",
                    f"{float(eps2[i]):.6f}",
                ]
            f.write(",".join(row) + "\n")
            n_rows += 1
    return n_rows


def _utc_now_iso() -> str:
    """ISO-8601 UTC timestamp for nk-file header comments."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Source-specific settings (csv / db / mixed)
# ---------------------------------------------------------------------------


def build_source_settings(
    parent: ttk.Frame,
    layer: Layer,
    layer_idx: int,
    db_tree_provider: Callable[[], dict] | None = None,
    on_csv_osi_path_changed: Callable[[Layer], None] | None = None,
) -> None:
    """Build per-source widgets inside `parent`.

    Dispatches based on layer.source:
        model:  no extra widgets
        csv:    file path Entry + Browse button
        csv_osi: file path Entry + Browse button (reloads oscillators on change)
        db:     shelf / book / page Comboboxes (populated from scan_database)
        mixed:  vf_B Spinbox + helper note

    Parameters
    ----------
    on_csv_osi_path_changed : callable(Layer), optional
        Only used when ``layer.source == "csv_osi"``. Called when the
        user picks a new file via Browse or finishes editing the path
        Entry (FocusOut). Caller is expected to read the CSV via
        ``io.csv_io.read_osi_csv`` into ``layer.dispersion_models`` and
        re-render the layer widgets so the imported oscillators become
        visible as DispersionModelCards. Failure modes (missing file,
        malformed CSV) should be logged and tolerated -- a typo in the
        Entry should NOT crash the tab.
    """
    if layer.source == "csv":
        _build_csv_settings(parent, layer, layer_idx)
    elif layer.source == "csv_osi":
        _build_csv_osi_settings(
            parent, layer, layer_idx,
            on_path_changed=on_csv_osi_path_changed,
        )
    elif layer.source == "db":
        _build_db_settings(parent, layer, layer_idx, db_tree_provider)
    elif layer.source == "mixed":
        _build_mixed_settings(parent, layer, layer_idx)
    # model: nothing


def _build_csv_settings(parent: ttk.Frame, layer: Layer, layer_idx: int) -> None:
    row = ttk.Frame(parent)
    row.pack(side="top", fill="x", padx=2, pady=2)
    ttk.Label(row, text="path:").pack(side="left", padx=2)
    path_var = tk.StringVar(value=layer.csv_path)
    ttk.Entry(row, textvariable=path_var, width=40).pack(
        side="left", padx=2, fill="x", expand=True,
    )

    def on_pick():
        p = filedialog.askopenfilename(
            parent=parent.winfo_toplevel(),
            title="Select n/k CSV file (wav_um, n [, k])",
            filetypes=[("CSV files", "*.csv"), ("DAT files", "*.dat"), ("All files", "*.*")],
        )
        if p:
            layer.csv_path = p
            path_var.set(p)

    def on_text(*_):
        layer.csv_path = path_var.get()

    path_var.trace_add("write", on_text)
    ttk.Button(row, text="Browse...", command=on_pick).pack(side="left", padx=2)


def _build_csv_osi_settings(
    parent: ttk.Frame,
    layer: Layer,
    layer_idx: int,
    on_path_changed: Callable[[Layer], None] | None = None,
) -> None:
    """Oscillator-parameter CSV source: path Entry + Browse button.

    The selected file holds oscillator params in the format
    ``model_idx,kind,pname,value,vary,lb,ub`` (see io.csv_io.read_osi_csv).
    Selecting / editing the path stores it on ``layer.csv_osi_path``.

    When ``on_path_changed`` is provided, it is invoked:
      * immediately after Browse picks a new file (definite user intent),
      * on ``<FocusOut>`` of the path Entry (so editing-then-tabbing-away
        commits the typed path without firing on every keystroke).

    The callback should reload ``layer.dispersion_models`` from the CSV
    and re-render the layer widgets so the imported oscillators become
    visible as DispersionModelCards. Failure modes (missing file,
    malformed CSV) should be logged and tolerated -- a typo in the
    Entry should NOT crash the tab.
    """
    row = ttk.Frame(parent)
    row.pack(side="top", fill="x", padx=2, pady=2)
    ttk.Label(row, text="osi path:").pack(side="left", padx=2)
    path_var = tk.StringVar(value=layer.csv_osi_path)
    path_entry = ttk.Entry(row, textvariable=path_var, width=40)
    path_entry.pack(side="left", padx=2, fill="x", expand=True)

    def on_pick():
        p = filedialog.askopenfilename(
            parent=parent.winfo_toplevel(),
            title="Select oscillator-parameters CSV (model_idx,kind,pname,value,vary,lb,ub)",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not p:
            return
        layer.csv_osi_path = p
        path_var.set(p)
        # Browse = definite user intent; reload immediately. Also
        # collapses a stale "user typed then Browse" path on the model
        # so the model always reflects the actual file picked.
        if on_path_changed is not None:
            on_path_changed(layer)

    def on_text(*_):
        layer.csv_osi_path = path_var.get()
        # Intentionally NOT calling on_path_changed here -- the trace
        # fires on every keystroke (including intermediate partial
        # paths while the user is still typing). The <FocusOut> handler
        # below commits the typed value once the user is done.

    def on_focusout(_event):
        # Commit the final typed value (which on_text already wrote to
        # the model) and reload the cards. Wrapped in try/except so a
        # bad path doesn't crash the tab; the caller is expected to
        # log failures internally.
        if on_path_changed is None:
            return
        on_path_changed(layer)

    path_var.trace_add("write", on_text)
    path_entry.bind("<FocusOut>", on_focusout)
    ttk.Button(row, text="Browse...", command=on_pick).pack(side="left", padx=2)


def _build_db_settings(
    parent: ttk.Frame,
    layer: Layer,
    layer_idx: int,
    db_tree_provider: Callable[[], dict] | None = None,
) -> None:
    from se_ellipsometry.io.refractiveindex_db import scan_database

    cached: dict = {}

    def provider():
        if not cached:
            cached.update(scan_database() or {})
        return cached

    if db_tree_provider is not None:
        provider = db_tree_provider

    shelves = sorted(provider().keys())

    row = ttk.Frame(parent)
    row.pack(side="top", fill="x", padx=2, pady=2)
    ttk.Label(row, text="shelf:").pack(side="left", padx=2)
    shelf_var = tk.StringVar(value=layer.db_shelf)
    shelf_cb = ttk.Combobox(
        row, textvariable=shelf_var, values=shelves, state="readonly", width=12,
    )
    shelf_cb.pack(side="left", padx=2)
    # Wavelength range of the selected page, shown on the right side of
    # the shelf row. Lives next to the shelf combobox (uses the leftover
    # horizontal space).
    lambda_var = tk.StringVar(value="")
    ttk.Label(row, textvariable=lambda_var, foreground="gray").pack(
        side="right", padx=4,
    )

    row2 = ttk.Frame(parent)
    row2.pack(side="top", fill="x", padx=2, pady=2)
    ttk.Label(row2, text="book:").pack(side="left", padx=2)
    book_var = tk.StringVar(value=layer.db_book)
    book_cb = ttk.Combobox(row2, textvariable=book_var, width=20)
    book_cb.pack(side="left", padx=2)
    # Energy range of the selected page, shown on the right side of the
    # book row.
    energy_var = tk.StringVar(value="")
    ttk.Label(row2, textvariable=energy_var, foreground="gray").pack(
        side="right", padx=4,
    )

    row3 = ttk.Frame(parent)
    row3.pack(side="top", fill="x", padx=2, pady=2)
    ttk.Label(row3, text="page:").pack(side="left", padx=2)
    page_var = tk.StringVar(value=layer.db_page)
    page_cb = ttk.Combobox(row3, textvariable=page_var, width=20)
    page_cb.pack(side="left", padx=2)

    def _update_range_display(*_):
        """Query the page's wavelength range via refractiveindex and render
        into two labels: wavelength on the shelf row, energy on the book
        row. Both come from the same source (the page's data range).

        The refractiveindex package exposes `get_wl_range(unit=...)`
        (default 'nm'; also supports 'um' and 'eV'). We use the 'nm'
        variant and convert to eV via E(eV) = 1.23984193 / lambda_um --
        avoids depending on the package's eV-output ordering.
        """
        shelf = shelf_var.get()
        book = book_var.get()
        page = layer.db_page
        if not (shelf and book and page):
            lambda_var.set("")
            energy_var.set("")
            return
        try:
            from refractiveindex import RefractiveIndexMaterial
            mat = RefractiveIndexMaterial(
                shelf=shelf, book=book, page=page,
            )
            wl_min_nm, wl_max_nm = mat.get_wl_range(unit="nm")
        except Exception as ex:
            lambda_var.set(f"\u03bb: n/a ({type(ex).__name__})")
            energy_var.set("")
            return
        wl_min_um = wl_min_nm / 1000.0
        wl_max_um = wl_max_nm / 1000.0
        # 1 eV = 1.23984193 um. Longest wavelength -> lowest energy.
        e_min = 1.23984193 / wl_max_um
        e_max = 1.23984193 / wl_min_um
        lambda_var.set(
            f"\u03bb: {wl_min_nm:.0f}\u2013{wl_max_nm:.0f} nm"
            f"  ({wl_min_um:.3f}\u2013{wl_max_um:.3f} \u00b5m)"
        )
        energy_var.set(f"E: {e_min:.2f}\u2013{e_max:.2f} eV")

    def update_books(*_):
        shelf = shelf_var.get()
        books = sorted(provider().get(shelf, {}).keys())
        book_cb["values"] = books
        if book_var.get() not in books:
            book_var.set(books[0] if books else "")
        layer.db_shelf = shelf
        update_pages()

    def update_pages(*_):
        shelf = shelf_var.get()
        book = book_var.get()
        pages = [(p, sub) for p, sub in provider().get(shelf, {}).get(book, [])]
        options = [f"{p} ({sub})" for p, sub in pages]
        page_cb["values"] = options
        if pages:
            # Restore the user's previous selection by bare page name.
            # Before this fix, page_var stored the bare name (e.g.
            # "Aspnes") while options stored the formatted display
            # (e.g. "Aspnes ()"), so the `not in options` check always
            # returned True and silently reset page_var to options[0].
            # Net effect: if the user had picked a non-first page (e.g.
            # "Green-2017"), the rebuild after Fit (or any
            # _render_layer_widgets) reset their selection to the first
            # option of the shelf/book, and layer.db_page silently
            # became that first option's bare name. Comparing against
            # the bare-name list fixes this without changing the
            # formatted display.
            prev = layer.db_page
            match = None
            for opt, (p, _sub) in zip(options, pages, strict=False):
                if p == prev:
                    match = opt
                    break
            if match is None:
                # No match -- user changed shelf/book to a context where
                # their old page no longer exists. Fall back to first.
                match = options[0]
            page_var.set(match)
        layer.db_book = book
        layer.db_page = page_var.get().split(" ")[0] if page_var.get() else ""
        _update_range_display()

    shelf_var.trace_add("write", update_books)
    book_var.trace_add("write", update_pages)

    def _on_page_change(*_):
        layer.db_page = page_var.get().split(" ")[0] if page_var.get() else ""
        _update_range_display()

    page_var.trace_add("write", _on_page_change)
    update_books()


def _build_mixed_settings(parent: ttk.Frame, layer: Layer, layer_idx: int) -> None:
    row = ttk.Frame(parent)
    row.pack(side="top", fill="x", padx=2, pady=2)
    ttk.Label(row, text="vf_B:").pack(side="left", padx=2)
    vf_var = tk.StringVar(value=f"{layer.vf_B:.3f}")
    ttk.Spinbox(
        row, from_=0.01, to=0.99, increment=0.01, textvariable=vf_var, width=8,
    ).pack(side="left", padx=2)

    def on_vf(*_):
        try:
            v = float(vf_var.get())
            if 0 < v < 1:
                layer.vf_B = v
        except ValueError:
            pass

    vf_var.trace_add("write", on_vf)
    ttk.Label(
        row,
        text="(sub_a, sub_b: default Cauchy 1.5; advanced editing in CLI)",
        foreground="gray",
    ).pack(side="left", padx=4)


__all__ = [
    "DispersionModelCard",
    "ParamRow",
    "SourcePicker",
    "build_source_settings",
    "embed_matplotlib",
    "make_scrollable_frame",
    "pick_csv_file",
    "pick_save_path",
]
