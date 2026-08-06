"""gui/app -- Tk root with a Notebook holding Generate + Fit tabs.

Phase 4: minimal viable GUI shell.

Launch via:
    python -m se_ellipsometry          # preferred
    se-ellipsometry                   # entry point from pyproject.toml
    python -c "from se_ellipsometry.gui.app import App; import tkinter; r=tkinter.Tk(); App(r); r.mainloop()"
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk


class App:
    """Single-window GUI with Generate + Fit tabs."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("se-ellipsometry")
        self.root.geometry("1400x900")

        # Lazy import to avoid Tk init at package import time
        from .fitter_tab import FitterTab
        from .generator_tab import GeneratorTab

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True)

        self.gen_tab = GeneratorTab(self.notebook)
        self.fit_tab = FitterTab(self.notebook)
        self.notebook.add(self.gen_tab.frame, text="Generate")
        self.notebook.add(self.fit_tab.frame, text="Fit")


__all__ = ["App"]
