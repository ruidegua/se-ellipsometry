"""gui/stack_diagram -- Tk Canvas layer-stack diagram + matplotlib export.

Phase 0 stub.

Provenance:
    StackDiagramCanvas (Tk live render)
        <- SE_DataGenerator_v0.9.py:675-794 (_draw_stack_diagram)
    export_diagram_png / export_diagram_pdf (high-res)
        <- SE_DataGenerator_v0.9.py:1661-1761 (export_diagram)

Render conventions:
    - Top of canvas = ambient (light)
    - Middle layers = colored by source (csv=green, model=blue, db=orange, mixed=purple)
    - Bottom = substrate (gray + hatch, 'semi-inf' label)
    - Heights scaled by thickness (soft cap, MIN_H floor)
    - Red arrow at top = incoming light
"""

from __future__ import annotations


# TODO[Phase 4]: extract from SE_DataGenerator_v0.9.py:675-794 + 1661-1761.
def draw_stack_diagram(canvas, layers) -> None:  # pragma: no cover - stub
    """Render a layer-stack diagram on a Tk Canvas."""
    raise NotImplementedError("Phase 4: extract from SE_DataGenerator_v0.9.py")


def export_diagram_png(layers, path: str) -> None:  # pragma: no cover - stub
    """High-resolution PNG export via matplotlib (300 dpi)."""
    raise NotImplementedError


def export_diagram_pdf(layers, path: str) -> None:  # pragma: no cover - stub
    raise NotImplementedError


__all__ = ["draw_stack_diagram", "export_diagram_pdf", "export_diagram_png"]
