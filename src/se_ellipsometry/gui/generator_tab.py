"""gui/generator_tab -- Tk tab for synthesizing Psi, Delta spectra.

Phase 0 stub. Replaces SE_DataGenerator_v0.9.py:445-1770.

What's in (kept):
    - Multi-layer widget stack (substrate + N middle + ambient)
    - Per-layer source picker (csv/model/db/mixed)
    - Per-layer DispersionModel cards
    - Global wl <-> E sync (now in core.structure)
    - Generate button + 3-tab Notebook (Psi,Delta / n,k / eps)
    - Export CSV / DAT / figure / diagram
    - DB range warnings

What's out (moved to package):
    - Layer widget state -> generator_tab owns it; core.Layer is pure data
    - DispersionModel class -> core.dispersion
    - DBRIAdapter -> io.refractiveindex_db
    - Drude / CombinedDispersion -> core.dispersion
    - Global wl<->E sync -> core.structure
    - DB range warnings -> optics.db_warnings
"""

from __future__ import annotations

import tkinter as tk  # noqa: F401  -- used in Phase 4
from tkinter import ttk


# TODO[Phase 4]: extract SE_DataGenerator_v0.9.py:445-1770 as a ttk.Frame subclass.
class GeneratorTab:  # pragma: no cover - stub
    """Tab 1: synthesize Psi, Delta spectra from a multi-layer model."""

    def __init__(self, parent):
        self.frame = ttk.Frame(parent)
        # self._build_widgets()  # TODO
        # self._wire_traces()
        raise NotImplementedError(
            "Phase 4: extract from SE_DataGenerator_v0.9.py:445-1770"
        )


__all__ = ["GeneratorTab"]
