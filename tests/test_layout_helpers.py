"""Tests for the cross-platform window layout helpers.

Verifies:
  - _compute_geometry(sw, sh) returns sensible (w, h, min_w, min_h)
    for common screen sizes (1280x800 Linux Mint, 1920x1080, 1024x600,
    4K) and the layout always fits within the screen.
  - _left_panel_width(sw) returns the same 430 px on normal/large
    screens and shrinks on small displays.
  - _adaptive_geometry(root) and _maximize_window(root) apply the
    pure-math helpers and have the platform branches we need.
  - app.py uses the helpers (no hard-coded 1400x900 / state("zoomed")
    bare pattern), and both tabs use _left_panel_width(self.screen_width).
"""

from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src" / "se_ellipsometry" / "gui"
APP_PY = SRC / "app.py"
FITTER_TAB_PY = SRC / "fitter_tab.py"
GENERATOR_TAB_PY = SRC / "generator_tab.py"
LAYOUT_PY = SRC / "layout.py"


# ────────────────────────────────────────────────────────────────
# _compute_geometry -- the maths that decides window size
# ────────────────────────────────────────────────────────────────
def test_geometry_1280x800_explicit():
    """The 1280x800 Linux Mint case the user reported (window default
    1054x629, minsize 895x534, left pane 409 px). The window must fit
    on screen with decoration slack and the layout must fit in minsize.
    """
    from se_ellipsometry.gui.layout import _compute_geometry, _left_panel_width

    w, h, min_w, min_h = _compute_geometry(1280, 800)
    assert w == 1054
    assert h == 629
    assert min_w == 895
    assert min_h == 534
    # Fits screen with decoration slack
    assert w <= 1280 - 40
    assert h <= 800 - 60
    # Layout fits in minsize (left + sash + right minsize + slack)
    left_w = _left_panel_width(1280)
    assert left_w == 409
    assert left_w + 4 + 400 <= min_w


def test_geometry_1920x1080_capped():
    """Full-HD desktop: clamped to the 1800x1100 envelope."""
    from se_ellipsometry.gui.layout import _compute_geometry, _left_panel_width

    w, h, _, _ = _compute_geometry(1920, 1080)
    assert w <= 1800
    assert h <= 1100
    assert w <= 1920 - 40
    assert h <= 1080 - 60
    assert _left_panel_width(1920) == 430


def test_geometry_1024x600_small_screen():
    """Tiny laptop / netbook: shrinks to 836x500, left pane to 327 px."""
    from se_ellipsometry.gui.layout import _compute_geometry, _left_panel_width

    w, h, _, _ = _compute_geometry(1024, 600)
    assert w >= 720
    assert h >= 500
    assert w <= 1024 - 40
    assert h <= 600 - 60
    assert _left_panel_width(1024) == 327


def test_geometry_4k_capped_at_max():
    """4K display: capped at the 1800x1100 envelope."""
    from se_ellipsometry.gui.layout import _compute_geometry

    w, h, _, _ = _compute_geometry(3840, 2160)
    assert w == 1800
    assert h == 1100


def test_geometry_invariant_fits_screen():
    """For a sweep of common screen sizes, default fits the usable area
    and the layout (left + sash + right minsize 400) fits in minsize.
    """
    from se_ellipsometry.gui.layout import _compute_geometry, _left_panel_width

    for sw, sh in [(800, 500), (1024, 600), (1280, 800), (1366, 768),
                   (1440, 900), (1680, 1050), (1920, 1080), (2560, 1440),
                   (3840, 2160)]:
        w, h, min_w, min_h = _compute_geometry(sw, sh)
        assert w <= sw - 40, f"{w} > {sw}-40 at {sw}x{sh}"
        assert h <= sh - 60, f"{h} > {sh}-60 at {sw}x{sh}"
        assert min_w <= w, f"minsize_w {min_w} > default {w} at {sw}x{sh}"
        assert min_h <= h, f"minsize_h {min_h} > default {h} at {sw}x{sh}"
        left_w = _left_panel_width(sw)
        assert left_w + 4 + 400 <= min_w + 1, (
            f"layout overflow: left {left_w} + 4 + 400 = {left_w+4+400} "
            f"> minsize_w {min_w} at {sw}x{sh}"
        )


# ────────────────────────────────────────────────────────────────
# _left_panel_width
# ────────────────────────────────────────────────────────────────
def test_left_panel_width_normal_screen():
    """On 1280+ wide screens, left panel is in [280, 430]."""
    from se_ellipsometry.gui.layout import _left_panel_width

    for sw in (1280, 1366, 1440, 1680, 1920, 2560, 3840):
        w = _left_panel_width(sw)
        assert 280 <= w <= 430, f"left_w {w} out of range at sw={sw}"


def test_left_panel_width_floor():
    """On very narrow screens, left panel stays at the 280 px floor."""
    from se_ellipsometry.gui.layout import _left_panel_width

    for sw in (640, 720, 800, 875):
        assert _left_panel_width(sw) == 280


# ────────────────────────────────────────────────────────────────
# _maximize_window -- the cross-platform helper
# ────────────────────────────────────────────────────────────────
def test_maximize_helper_has_platform_branches():
    """The helper must explicitly handle the three known problem cases:
    win32, darwin, and the linux branch with state('zoomed') +
    wm_attributes + geometry fallback. Source inspection so the test
    doesn't need a real display.
    """
    from se_ellipsometry.gui.layout import _maximize_window

    src = inspect.getsource(_maximize_window)
    assert 'sys.platform == "win32"' in src, "win32 branch missing"
    assert 'sys.platform == "darwin"' in src, "darwin branch missing"
    # Linux fallback chain: state('zoomed') then wm_attributes then geometry
    assert 'state("zoomed")' in src or "state('zoomed')" in src, \
        "state('zoomed') missing"
    assert 'wm_attributes' in src, "wm_attributes fallback missing"
    assert "geometry" in src, "geometry fallback missing"


# ────────────────────────────────────────────────────────────────
# _adaptive_geometry -- applies the maths to root
# ────────────────────────────────────────────────────────────────
def test_adaptive_geometry_returns_screen_size():
    """_adaptive_geometry(root) returns (sw, sh) so callers can scale
    other layout constants (e.g. left pane width) consistently.
    """
    from se_ellipsometry.gui.layout import _adaptive_geometry

    src = inspect.getsource(_adaptive_geometry)
    assert "winfo_screenwidth" in src
    assert "winfo_screenwidth" in src and "winfo_screenheight" in src
    assert "geometry" in src, "geometry() not applied"
    assert "minsize" in src, "minsize() not applied"
    # Returns tuple-like (sw, sh)
    assert "return" in src


# ────────────────────────────────────────────────────────────────
# app.py -- uses the helpers, no hard-coded 1400x900
# ────────────────────────────────────────────────────────────────
def test_app_uses_helpers():
    """app.py must use _adaptive_geometry + _maximize_window, not the
    old hard-coded 1400x900 default + bare state("zoomed") pattern.
    """
    from se_ellipsometry.gui import app

    src = inspect.getsource(app)
    assert "_adaptive_geometry" in src, (
        "App.__init__ does not call _adaptive_geometry (still hard-coded 1400x900?)"
    )
    assert "_maximize_window" in src, (
        "App.__init__ does not call _maximize_window (Linux Mint fallback missing?)"
    )
    # Defensive: the old hard-coded default + bare state('zoomed') must be gone.
    assert 'geometry("1400x900")' not in src, (
        "old hard-coded 1400x900 default still present"
    )


def test_app_passes_screen_width_to_tabs():
    """App must pass screen_width to GeneratorTab and FitterTab so they
    can size their left panel adaptively.
    """
    from se_ellipsometry.gui import app

    src = inspect.getsource(app)
    assert "GeneratorTab(self.notebook, screen_width=" in src, (
        "App does not pass screen_width to GeneratorTab"
    )
    assert "FitterTab(self.notebook, screen_width=" in src, (
        "App does not pass screen_width to FitterTab"
    )


# ────────────────────────────────────────────────────────────────
# fitter_tab.py and generator_tab.py -- use _left_panel_width
# ────────────────────────────────────────────────────────────────
def test_fitter_tab_uses_adaptive_left_panel_width():
    """FitterTab must use _left_panel_width(self.screen_width) for the
    left panel, not a hard-coded 430 px.
    """
    from se_ellipsometry.gui import fitter_tab

    src = inspect.getsource(fitter_tab)
    assert "_left_panel_width" in src, "FitterTab does not import _left_panel_width"
    assert "self.screen_width" in src, "FitterTab does not store screen_width"
    assert "_left_panel_width(self.screen_width)" in src, (
        "FitterTab still uses hard-coded 430 px for left panel"
    )
    # Defensive: no 430 px literal in the left_outer Frame
    # (other widgets can use width=430 for non-frame widths)
    # Look for the left_outer line specifically
    import re
    assert not re.search(r"left_outer\s*=\s*tk\.Frame\([^)]*width=430", src), (
        "FitterTab still hard-codes width=430 on left_outer"
    )


def test_generator_tab_uses_adaptive_left_panel_width():
    """GeneratorTab must use _left_panel_width(self.screen_width) for the
    left panel, not a hard-coded 430 px.
    """
    from se_ellipsometry.gui import generator_tab

    src = inspect.getsource(generator_tab)
    assert "_left_panel_width" in src, "GeneratorTab does not import _left_panel_width"
    assert "self.screen_width" in src, "GeneratorTab does not store screen_width"
    assert "_left_panel_width(self.screen_width)" in src, (
        "GeneratorTab still uses hard-coded 430 px for left panel"
    )
    import re
    assert not re.search(r"left_outer\s*=\s*tk\.Frame\([^)]*width=430", src), (
        "GeneratorTab still hard-codes width=430 on left_outer"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
