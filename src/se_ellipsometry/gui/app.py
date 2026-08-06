
"""gui/app �?Tk root with a Notebook holding Generate + Fit tabs.

Phase 0 stub.

This is the single GUI entry point. The legacy two-file workflow
(launch SE_DataGenerator or SE_GUIFit separately) gets replaced by one window
with two tabs. Switching tabs preserves state per-tab (each tab has its own
Structure, dataset, fit history).
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk


# TODO[Phase 4]: instantiate GeneratorTab + FitterTab under a single Notebook.
class App:  # pragma: no cover - stub
    """Single-window GUI with Generate + Fit tabs."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("se-ellipsometry")
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True)

        # Lazy-imported to avoid circular imports and to keep startup fast
        # (a user wanting only the fitter doesn't pay generator init cost).
        from .fitter_tab import FitterTab
        from .generator_tab import GeneratorTab

        self.gen_tab = GeneratorTab(self.notebook)
        self.fit_tab = FitterTab(self.notebook)
        self.notebook.add(self.gen_tab.frame, text="Generate")
        self.notebook.add(self.fit_tab.frame, text="Fit")


__all__ = ["App"]
