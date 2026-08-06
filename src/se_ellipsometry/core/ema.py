"""core/ema -- equivalent-medium approximation mixers.

Phase 0 stub.

Provenance:
    D:\\xiaorui_macOS\\scripts\\refellips\\SE_DataGenerator_v0.9.py    lines 326-337 (init_mixed), 367-396 (mixed build_slab), 1099-1285 (sub UI)

We use refellips.structureSE.MixedSlabSE underneath (already does the
heavy lifting -- refnx provides MG / Bruggeman / linear with rough support).
Our job here is just to wrap two child Layer objects into a parent mixed
layer, validate vf_B in [0, 1], and expose the global EMA-method picker.

Supported methods (refellips + manual linear fallback):
    'linear'           -- arithmetic mean of eps_A, eps_B (fast, non-physical)
    'maxwell-garnett'  -- A matrix with B inclusions; refellips default
    'bruggeman'        -- symmetric; refellips default for symmetric mixtures
"""

from __future__ import annotations

# TODO[Phase 1]: lift from SE_DataGenerator_v0.9.py `SEDataGenerator._ema_combo`
# and the GUI plumbing around it. The pure helpers we want:
#
#   EMA_METHODS = ('linear', 'maxwell-garnett', 'bruggeman')
#   def make_mixed_layer(sub_a, sub_b, vf_b, rough=0.0, method='maxwell-garnett', name='Mixed') -> Layer
#       # returns a Layer with source='mixed', children sub_a, sub_b
#       # vf_b validated to (0, 1) exclusive
EMA_METHODS = ("linear", "maxwell-garnett", "bruggeman")  # pragma: no cover - stub


def make_mixed_layer(sub_a, sub_b, vf_b, rough=0.0, method="maxwell-garnett", name="Mixed"):  # pragma: no cover - stub
    raise NotImplementedError("Phase 1: extract from SE_DataGenerator_v0.9.py")


__all__ = ["EMA_METHODS", "make_mixed_layer"]
