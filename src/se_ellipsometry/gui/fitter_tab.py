"""gui/fitter_tab -- Tk tab for fitting Psi, Delta data + inversion + eps2 fit.

Phase 0 stub. Replaces SE_GUIFit_v0.9.8.py:570-3671 (EllipsFitterGUI) + ParamRow.

What's in (kept):
    - Load 4-col CSV (via io.csv_io)
    - Multi-layer model widget (substrate + N middle + ambient)
    - Multi-start fit button + progress
    - Cache/Restore initial params
    - Fit results table (Treeview)
    - Multi-oscillator preview dialog
    - 0 Tools panel: Invert Psi,Delta / Show eps2 / Fit eps2 (bare-sub) / Fit eps1 / Joint / Analytic

What's out (moved to package):
    - DispersionModel class -> core.dispersion
    - DBRIAdapter -> io.refractiveindex_db
    - read_data_file -> io.csv_io
    - All eps2/eps1/joint/analytic code -> optics.se_epsilon
    - fit / fit_de / multi_start -> fitting.optimizer
    - _predict_fast_bare_substrate -> fitting.batched_residuals
    - update_results_table Treeview -> fitting.results.format_results_table (with Tk wrapper here)
    - ParamRow -> gui.shared_widgets.ParamRow
"""

from __future__ import annotations

import tkinter as tk  # noqa: F401  -- used in Phase 4
from tkinter import ttk


# TODO[Phase 4]: extract SE_GUIFit_v0.9.8.py:570-3671 as a ttk.Frame subclass.
class FitterTab:  # pragma: no cover - stub
    """Tab 2: load Psi, Delta data + fit a model + inversion tools."""

    def __init__(self, parent):
        self.frame = ttk.Frame(parent)
        # self._build_widgets()  # TODO
        raise NotImplementedError(
            "Phase 4: extract from SE_GUIFit_v0.9.8.py:570-3671"
        )


__all__ = ["FitterTab"]
