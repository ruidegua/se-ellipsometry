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

import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from se_ellipsometry.core.dispersion import DISPERSION_KINDS, DISPERSION_PRESETS

# ---------------------------------------------------------------------------
# ParamRow
# ---------------------------------------------------------------------------


class ParamRow(ttk.Frame):
    """A single refnx.Parameter row: value / lb / ub / vary widgets.

    Provenance: SE_GUIFit_v0.9.8.py:3672-3763 (legacy ParamRow).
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
    ):
        super().__init__(parent)
        self.name = name
        self._on_change = on_change
        # Tk variables
        self.val_var = tk.StringVar(value=f"{default_value:.6g}")
        self.lb_var = tk.StringVar(value=f"{bounds[0]:.6g}")
        self.ub_var = tk.StringVar(value=f"{bounds[1]:.6g}")
        self.vary_var = tk.BooleanVar(value=bool(vary))

        # Layout
        w_val = 9 if compact else 11
        w_bnd = 7 if compact else 9
        ttk.Label(self, text=name, width=8).grid(row=0, column=0, sticky="w", padx=2)
        ttk.Entry(self, textvariable=self.val_var, width=w_val).grid(row=0, column=1, padx=2)
        ttk.Entry(self, textvariable=self.lb_var, width=w_bnd).grid(row=0, column=2, padx=2)
        ttk.Entry(self, textvariable=self.ub_var, width=w_bnd).grid(row=0, column=3, padx=2)
        ttk.Checkbutton(self, text="vary", variable=self.vary_var).grid(row=0, column=4, padx=2)

        # Trace: when user changes value, notify via callback
        if on_change is not None:
            self.val_var.trace_add("write", lambda *_: on_change(self.value()))

    def value(self) -> float:
        try:
            return float(self.val_var.get())
        except ValueError:
            return 0.0

    def set_value(self, v: float) -> None:
        self.val_var.set(f"{v:.6g}")

    def bounds(self) -> tuple[float, float]:
        try:
            return (float(self.lb_var.get()), float(self.ub_var.get()))
        except ValueError:
            return (0.0, 1.0)

    def vary(self) -> bool:
        return bool(self.vary_var.get())


# ---------------------------------------------------------------------------
# SourcePicker
# ---------------------------------------------------------------------------


class SourcePicker(ttk.LabelFrame):
    """Combobox to pick a Layer's RI source: csv | model | db | mixed."""

    SOURCES = ("model", "csv", "db", "mixed")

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
    """One analytic dispersion model: kind Combobox + ParamRow list + remove button."""

    def __init__(
        self,
        parent: tk.Misc,
        kind: str,
        on_kind_change: Callable[[str], None],
        on_remove: Callable[[], None],
        on_param_change: Callable | None = None,
    ):
        super().__init__(parent, text=f"Dispersion ({kind})")
        self.kind = kind
        self._on_kind_change = on_kind_change
        self._on_remove = on_remove
        self._on_param_change = on_param_change
        self._syncing_to_gui = False  # v0.4.1 debounce

        # Top row: kind + remove
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew", padx=2, pady=2)
        self.kind_var = tk.StringVar(value=kind)
        ttk.Combobox(
            top,
            textvariable=self.kind_var,
            values=list(DISPERSION_KINDS),
            state="readonly",
            width=12,
        ).grid(row=0, column=0, padx=2)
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
        # Build from preset
        preset = DISPERSION_PRESETS.get(self.kind, {})
        for i, (pname, (val, bounds)) in enumerate(preset.items()):
            row = ParamRow(
                self,
                pname,
                val,
                bounds,
                vary=True,
                on_change=self._on_param_change,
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


__all__ = [
    "DispersionModelCard",
    "ParamRow",
    "SourcePicker",
    "embed_matplotlib",
    "pick_csv_file",
    "pick_save_path",
]
