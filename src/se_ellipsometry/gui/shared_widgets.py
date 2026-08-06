"""gui/shared_widgets -- widgets used by both Generate and Fit tabs.

Phase 0 stub. Contains:
    - DispersionModelCard      (per-model value/lb/ub/vary widget group)
    - SourcePicker             (csv/model/db/mixed combobox)
    - DbPicker                 (shelf/book/page Combobox + range warning)
    - MixedSubPicker           (sub-A / sub-B UI)
    - ParamRow                 (single refnx.Parameter widget)
    - embed_matplotlib         (FigureCanvasTkAgg + NavigationToolbar2Tk glue)
"""

from __future__ import annotations

import tkinter as tk  # noqa: F401  -- used in Phase 4
from tkinter import ttk


# TODO[Phase 4]: extract ParamRow from SE_GUIFit_v0.9.8.py:3672-3763.
class ParamRow:  # pragma: no cover - stub
    """A single refnx.Parameter row: value / lb / ub / vary widgets."""

    def __init__(self, parent, name, default_value, bounds, vary=True, compact=False):
        raise NotImplementedError("Phase 4: extract from SE_GUIFit_v0.9.8.py")

    def param(self):
        """Return the current refnx.Parameter (built from widget values)."""
        raise NotImplementedError

    def sync_param(self):
        raise NotImplementedError

    def value(self) -> float:
        raise NotImplementedError

    def set_value(self, v: float) -> None:
        raise NotImplementedError


# TODO[Phase 4]: merge SE_DataGenerator_v0.9.py:881-895 (SourcePicker) + SE_GUIFit_v0.9.8.py:917-928.
class SourcePicker(ttk.Frame):  # pragma: no cover - stub
    """Combobox to pick a layer's RI source: csv | model | db | mixed."""

    def __init__(self, parent, on_change):
        raise NotImplementedError("Phase 4: merge from both legacy scripts")


# TODO[Phase 4]: merge SE_DataGenerator_v0.9.py:1025-1097 + SE_GUIFit_v0.9.8.py:872-916.
class DbPicker(ttk.Frame):  # pragma: no cover - stub
    """Three-level Combobox (shelf/book/page) + optional range warning."""

    def __init__(self, parent, on_shelf_change, on_book_change, on_page_change):
        raise NotImplementedError("Phase 4: merge from both legacy scripts")


# TODO[Phase 4]: merge SE_DataGenerator_v0.9.py:950-991 + SE_GUIFit_v0.9.8.py:798-852.
class DispersionModelCard(ttk.LabelFrame):  # pragma: no cover - stub
    """One analytic dispersion model: kind Combobox + ParamRow list + remove button."""

    def __init__(self, parent, kind, on_kind_change, on_remove):
        raise NotImplementedError("Phase 4: merge from both legacy scripts")


# TODO[Phase 4]: extract from SE_DataGenerator_v0.9.py:1099-1285.
class MixedSubPicker(ttk.LabelFrame):  # pragma: no cover - stub
    """Sub-A and Sub-B sources for an EMA mixed layer."""

    def __init__(self, parent):
        raise NotImplementedError("Phase 4: extract from SE_DataGenerator_v0.9.py")


# TODO[Phase 4]: helper, used by both tabs.
def embed_matplotlib(parent, figure) -> tuple:  # pragma: no cover - stub
    """Embed a matplotlib Figure into a Tk widget, return (canvas, toolbar)."""
    raise NotImplementedError("Phase 4: helper")


__all__ = [
    "DbPicker",
    "DispersionModelCard",
    "MixedSubPicker",
    "ParamRow",
    "SourcePicker",
    "embed_matplotlib",
]
