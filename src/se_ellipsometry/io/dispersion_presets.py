"""io/dispersion_presets -- backward-compat re-export of DISPERSION_PRESETS.

Phase 1: the canonical DISPERSION_PRESETS now lives in core.dispersion.
This module keeps the historical location (se_ellipsometry.io.dispersion_presets)
for legacy code that imports from there.

Provenance:
    Original DISPERSION_PRESETS lived in both legacy scripts:
        D:\\xiaorui_macOS\\scripts\\refellips\\SE_DataGenerator_v0.9.py   lines 218-258
        D:\\xiaorui_macOS\\scripts\\refellips\\SE_GUIFit_v0.9.8.py        lines 339-440
    Merged into core.dispersion (Phase 1.2); this module re-exports.

For new code, prefer:
    from se_ellipsometry.core.dispersion import DISPERSION_PRESETS
"""

from __future__ import annotations

from se_ellipsometry.core.dispersion import (
    DISPERSION_KINDS,
    DISPERSION_PRESETS,
)

# MODEL_PARAM_SPECS will be relocated from se_epsilon2.py in Phase 2.
# Stub for now.
MODEL_PARAM_SPECS: dict = {}  # type: ignore[var-annotated]

__all__ = ["DISPERSION_KINDS", "DISPERSION_PRESETS", "MODEL_PARAM_SPECS"]
