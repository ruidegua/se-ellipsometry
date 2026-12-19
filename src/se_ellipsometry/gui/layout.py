"""Cross-platform window layout helpers.

Adaptive geometry + maximize-with-fallback for the se-ellipsometry
GUI. Same approach as nk_GUI v0.5.6 / v0.5.7: read
``winfo_screenwidth/height`` and pick a sensible default size and
minsize, plus a ``_maximize_window(root)`` helper that handles Linux
Mint / Wayland WMs that silently drop the maximized hint.

Pure helpers are unit-testable without a Tk display:

    _compute_geometry(sw, sh) -> (w, h, min_w, min_h)
    _left_panel_width(sw) -> int

Side-effect helpers apply to a real root:

    _adaptive_geometry(root) -> (sw, sh)
    _maximize_window(root)
"""

from __future__ import annotations

import contextlib
import sys
import tkinter as tk


def _left_panel_width(sw: int) -> int:
    """Pure: given screen width (px), return the suggested width for the
    left control panel. 430 px on normal / large screens, scales down on
    small displays with a 280 px floor.

    Same rule as nk_GUI v0.5.7 so the two apps behave consistently.
    """
    return min(430, max(280, int(sw * 0.32)))


def _compute_geometry(sw: int, sh: int) -> tuple[int, int, int, int]:
    """Pure: given screen size (px), return
    (default_w, default_h, min_w, min_h) for the main window.

    Rules:
      - Leave ~40 px horizontal / ~60 px vertical slack for window
        decorations (title bar, borders, Mint Cinnamon panel).
      - Default size = 85% of usable screen, clamped to a comfortable
        range ``[720, 1800] x [500, 1100]`` and capped at the usable
        size so the window is never larger than the display.
      - Minsize = 85% of default, with hard floor ``[640, 440]`` AND a
        layout-aware floor (left pane + sash + right pane minsize +
        20 px slack) so the panes always fit when the window is at
        its minsize.

    Pure (no Tk calls, no side effects) so it can be unit-tested
    without a display.
    """
    screen_w = max(640, sw - 40)
    screen_h = max(440, sh - 60)
    w = min(screen_w, max(720, min(1800, int(screen_w * 0.85))))
    h = min(screen_h, max(500, min(1100, int(screen_h * 0.85))))
    # Layout-aware minsize: left + sash + right minsize + 20 px slack
    left_w = _left_panel_width(sw)
    layout_min_w = left_w + 4 + 400 + 20  # 4 = sash, 400 = right minsize
    min_w = max(640, min(int(w * 0.85), screen_w), layout_min_w)
    min_h = max(440, min(int(h * 0.85), screen_h))
    return w, h, min_w, min_h


def _adaptive_geometry(root: tk.Tk) -> tuple[int, int]:
    """Set window default size + minsize based on the actual screen.
    Returns ``(screen_w, screen_h)`` so callers can scale other
    layout constants (e.g. left pane width) consistently.
    """
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    w, h, min_w, min_h = _compute_geometry(sw, sh)
    root.geometry(f"{w}x{h}")
    root.minsize(min_w, min_h)
    return sw, sh


def _maximize_window(root: tk.Tk) -> None:
    """Maximize root window across platforms.

    - ``win32``: ``state("zoomed")`` works.
    - ``darwin`` (macOS): no-op; macOS Tk doesn't recognize
      ``"zoomed"``. The adaptive default geometry is large enough to
      be usable; the user can use the green maximize button.
    - ``linux`` (X11 / Wayland / Cinnamon / MATE / Xfce): try
      ``state("zoomed")`` first; if the WM doesn't apply it (some
      Wayland sessions and certain Cinnamon/MATE configs on Linux
      Mint silently drop the request), fall back to
      ``wm_attributes("-zoomed", True)`` and finally to setting
      ``geometry(sw x sh + 0 + 0)`` directly.
    """
    if sys.platform == "win32":
        with contextlib.suppress(tk.TclError):
            root.state("zoomed")
        return

    if sys.platform == "darwin":
        return  # macOS Tk doesn't recognize 'zoomed'

    # Linux: try state('zoomed'), then wm_attributes, then geometry
    zoomed = False
    try:
        root.state("zoomed")
        root.update_idletasks()
        if root.state() == ("zoomed",):
            zoomed = True
    except tk.TclError:
        pass

    if not zoomed:
        try:
            root.wm_attributes("-zoomed", True)
            root.update_idletasks()
            # wm_attributes is hard to verify; fall through to geometry
            # if subsequent check shows the window isn't actually full.
            geom = root.geometry()
            if "x" in geom:
                _, _, xs = geom.partition("x")
                w_str, _, _ = xs.partition("+")
                try:
                    if int(w_str) >= root.winfo_screenwidth() - 10:
                        zoomed = True
                except ValueError:
                    pass
        except tk.TclError:
            pass

    if not zoomed:
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        root.geometry(f"{sw}x{sh}+0+0")


__all__ = [
    "_adaptive_geometry",
    "_compute_geometry",
    "_left_panel_width",
    "_maximize_window",
]
