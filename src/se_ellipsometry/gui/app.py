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

from .layout import _adaptive_geometry, _maximize_window


class App:
    """Single-window GUI with Generate + Fit tabs."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("se-ellipsometry")
        # Adapt default size + minsize to the actual screen so the
        # window never opens larger than the display and never below a
        # usable floor. See _adaptive_geometry() in layout.py for the
        # math. Replaces the old hard-coded "1400x900" default.
        screen_w, _screen_h = _adaptive_geometry(root)
        # Start maximized so users see all panels (Tools / Data / Model /
        # Fit / Plot / Results / Log) on first launch. The helper
        # handles Win32 (state('zoomed')), macOS (no-op), and Linux
        # (state('zoomed') then wm_attributes('-zoomed', True) then a
        # final geometry fallback for Wayland / Cinnamon / MATE WMs
        # that silently drop the maximized hint).
        _maximize_window(root)

        # Lazy import to avoid Tk init at package import time
        from .fitter_tab import FitterTab
        from .generator_tab import GeneratorTab

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True)

        # Pass screen width so each tab can size its left control panel
        # adaptively (430 px on normal/large screens, shrinks on small).
        self.gen_tab = GeneratorTab(self.notebook, screen_width=screen_w)
        self.fit_tab = FitterTab(self.notebook, screen_width=screen_w)
        self.notebook.add(self.gen_tab.frame, text="Generate")
        self.notebook.add(self.fit_tab.frame, text="Fit")


__all__ = ["App"]
