"""gui/stack_diagram -- Tk Canvas layer-stack diagram + matplotlib export.

Phase 4: implements the layer diagram for the GUI.

Provenance:
    SE_DataGenerator_v0.9.py:675-794 (_draw_stack_diagram)
    SE_DataGenerator_v0.9.py:1661-1761 (export_diagram)

Render conventions:
    - Top of canvas = ambient (light gray)
    - Middle layers = colored by source
        csv = green (#90c890)
        model = blue (#6fa8dc)
        db = orange (#e8a04c)
        mixed = purple (#c4a4d4)
    - Bottom = substrate (gray + hatch, "semi-inf" label)
    - Heights scaled by thickness (soft cap, MIN_H floor)
    - Red arrow at top = incoming light
"""

from __future__ import annotations

import contextlib
import tkinter as tk
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")  # headless; safe to call before pyplot import
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from se_ellipsometry.core.layer import Layer

if TYPE_CHECKING:
    pass

SOURCE_COLORS = {
    "ambient": "#d9d9d9",
    "substrate": "#9a9a9a",
    "csv": "#90c890",
    "model": "#6fa8dc",
    "db": "#e8a04c",
    "mixed": "#c4a4d4",
}

DEFAULT_CANVAS = {
    "width": 260,
    "height": 220,
    "top_pad": 18,
    "bot_pad": 18,
    "min_h": 6,
    "max_h": 80,
    "side_pad": 6,
    "font": ("TkDefaultFont", 8),
}


def draw_stack_diagram(canvas: tk.Canvas, layers: list[Layer]) -> None:
    """Render a layer-stack diagram on a Tk Canvas.

    Layers MUST be in [bottom..top] order (substrate first, ambient last).
    """
    canvas.delete("all")
    w = int(canvas["width"])
    h = int(canvas["height"])
    top_pad = DEFAULT_CANVAS["top_pad"]
    bot_pad = DEFAULT_CANVAS["bot_pad"]
    min_h = DEFAULT_CANVAS["min_h"]
    max_h = DEFAULT_CANVAS["max_h"]
    side_pad = DEFAULT_CANVAS["side_pad"]

    # Stack order for rendering: top->bottom = ambient, middle..., substrate.
    # `layers` is internally bottom->top, so reverse for visual stacking.
    render_order = list(reversed(layers))
    len(render_order)
    avail_h = h - top_pad - bot_pad
    avail_w = w - 2 * side_pad

    # Compute heights: middle proportional to thickness; ambient/substrate
    # use MIN_H. Cap at max_h.
    middle = [L for L in render_order if not L.is_substrate and not L.is_ambient]
    if middle:
        max_thick = max((L.thickness or 1.0) for L in middle)
        if max_thick <= 0:
            max_thick = 1.0
    else:
        max_thick = 1.0
    # Available height for middle layers
    middle_h_total = avail_h - 2 * min_h  # reserve min_h for ambient + substrate
    # Soft cap: each middle layer gets proportional height, capped at max_h.
    heights = []
    for L in render_order:
        if L.is_ambient or L.is_substrate:
            heights.append(min_h)
        else:
            t = float(L.thickness or 1.0)
            h_pix = t / max_thick * middle_h_total * 0.9  # 0.9 to leave some slack
            heights.append(max(min_h, min(h_pix, max_h)))
    # If sum > avail_h, scale down proportionally
    total = sum(heights)
    if total > avail_h:
        scale = avail_h / total
        heights = [hs * scale for hs in heights]

    # Render top->bottom
    y = top_pad
    for L, layer_h in zip(render_order, heights, strict=False):
        color = SOURCE_COLORS.get(L.source, "#cccccc")
        if L.is_ambient:
            color = SOURCE_COLORS["ambient"]
        if L.is_substrate:
            color = SOURCE_COLORS["substrate"]
        x0 = side_pad
        y0 = y
        x1 = side_pad + avail_w
        y1 = y + layer_h
        # Substrate hatch
        if L.is_substrate:
            canvas.create_rectangle(
                x0, y0, x1, y1,
                fill=color, outline="black",
                stipple="gray50",
            )
            canvas.create_text(
                (x0 + x1) / 2, (y0 + y1) / 2,
                text="semi-inf",
                font=DEFAULT_CANVAS["font"],
            )
        else:
            canvas.create_rectangle(
                x0, y0, x1, y1,
                fill=color, outline="black",
            )
            label = f"{L.name}"
            if not L.is_ambient:
                label += f"\n{L.thickness:.0f} A"
            canvas.create_text(
                (x0 + x1) / 2, (y0 + y1) / 2,
                text=label,
                font=DEFAULT_CANVAS["font"],
            )
        y += layer_h

    # Top: incoming light arrow (oblique incidence, 45 deg from vertical).
    # Read AOI from the topmost layer parameter (default 70 deg).
    # tk Canvas arrows are vertical; emulate oblique by drawing
    # a short diagonal line and a vertical stem so the result
    # visually reads as 'light at an angle'.
    cx = side_pad + avail_w / 2
    _aoi_deg = 70.0  # default if no topbar info
    with contextlib.suppress(Exception):
        # If a topbar exists, use its AOI (set by GeneratorTab / FitterTab)
        _aoi_deg = float(canvas.master.master.master.aoi_var.get())
    import math
    # Theta is measured from the substrate normal. The arrow points
    # down into the stack. dx = sin(theta) * length, dy = cos(theta) * length.
    _aoi_rad = math.radians(_aoi_deg)
    _length = 18.0
    _dx = math.sin(_aoi_rad) * _length
    _dy = math.cos(_aoi_rad) * _length
    # Vertical stem from above the canvas down to where the
    # diagonal 'rays' enter the stack, then the diagonal arrow
    # travels that final segment at the chosen angle.
    stem_top_y = top_pad - 18
    cx - _dx * 0.5  # entry point is half-way through
    entry_y = top_pad - 4
    canvas.create_line(cx, stem_top_y, cx, entry_y, fill='red', width=2)
    canvas.create_line(
        cx, entry_y,
        cx + _dx, entry_y + _dy,
        arrow="last",
        fill='red',
        width=2,
    )
    canvas.create_text(
        cx + 12,
        stem_top_y + 2,
        text=f"light ({_aoi_deg:.0f}°)",
        anchor='w',
        font=DEFAULT_CANVAS['font'],
        fill='red',
    )


def render_diagram_matplotlib(layers: list[Layer], fig_path: str) -> None:
    """High-resolution PNG/PDF export via matplotlib. (Phase 4 simplified.)"""
    fig, ax = plt.subplots(figsize=(4, 5))
    render_order = list(reversed(layers))
    if not render_order:
        return
    # Use the same colour scheme as the canvas version
    middle = [L for L in render_order if not L.is_substrate and not L.is_ambient]
    max_thick = max(L.thickness or 1.0 for L in middle) if middle else 1.0
    # Build stacked rectangles
    y = 0.0
    ax_h = 10.0
    for L in render_order:
        if L.is_ambient or L.is_substrate:
            h = 0.5
        else:
            t = float(L.thickness or 1.0)
            h = 0.5 + (t / max_thick) * (ax_h - 1.0)
        color = SOURCE_COLORS.get(L.source, "#cccccc")
        if L.is_substrate:
            color = SOURCE_COLORS["substrate"]
        rect = mpatches.Rectangle(
            (0, y), 1, h,
            facecolor=color, edgecolor="black",
            hatch="//" if L.is_substrate else None,
        )
        ax.add_patch(rect)
        label = L.name
        if not L.is_ambient and not L.is_substrate:
            label += f"\n{L.thickness:.0f} A"
        ax.text(0.5, y + h / 2, label, ha="center", va="center", fontsize=8)
        y += h
    ax.set_xlim(0, 1)
    ax.set_ylim(0, y + 1)
    ax.set_aspect("auto")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


__all__ = ["SOURCE_COLORS", "draw_stack_diagram", "render_diagram_matplotlib"]
