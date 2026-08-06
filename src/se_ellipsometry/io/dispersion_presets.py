"""io/dispersion_presets -- default param values + spec metadata per dispersion model.

Phase 0 stub.

Provenance:
    DISPERSION_PRESETS     <- SE_DataGenerator_v0.9.py:262-268 + SE_GUIFit_v0.9.8.py (merge)
    MODEL_PARAM_SPECS      <- se_epsilon2.py (relocate as part of package private data)
"""

from __future__ import annotations

# TODO[Phase 1]: merge DISPERSION_PRESETS from both legacy scripts.
DISPERSION_PRESETS: dict[str, dict[str, tuple[float, float, float]]] = {}  # pragma: no cover

# TODO[Phase 1]: relocate MODEL_PARAM_SPECS from se_epsilon2.py.
# Schema (per model):
#   {
#     "init":   {param_name: default_value, ...},
#     "bounds": {param_name: (lo, hi), ...},
#     "vary":   {param_name: bool, ...},
#   }
MODEL_PARAM_SPECS: dict[str, dict[str, dict[str, dict]]] = {}  # pragma: no cover

__all__ = ["DISPERSION_PRESETS", "MODEL_PARAM_SPECS"]
