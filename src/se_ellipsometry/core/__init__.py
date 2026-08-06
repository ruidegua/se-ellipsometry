"""core -- layer / dispersion / structure / EMA primitives.

Re-exports after Phase 1:

    from se_ellipsometry.core import (
        # dispersion.py
        Drude, CombinedDispersion, possibly_create, build_dispersion,
        DISPERSION_PRESETS, DISPERSION_KINDS,
        # layer.py
        Layer, DispersionModel,
        layer_air, layer_csv, layer_model, layer_substrate,
        # ema.py
        EMA_METHODS, init_mixed, build_mixed_slab,
        compute_nk_mixed, make_mixed_layer,
    )
"""

from se_ellipsometry.core.dispersion import (
    DISPERSION_KINDS,
    DISPERSION_PRESETS,
    CombinedDispersion,
    Drude,
    build_dispersion,
    default_params_for,
    possibly_create,
)
from se_ellipsometry.core.ema import (
    EMA_METHODS,
    build_mixed_slab,
    compute_nk_mixed,
    init_mixed,
    make_mixed_layer,
)
from se_ellipsometry.core.layer import (
    DispersionModel,
    Layer,
    layer_air,
    layer_csv,
    layer_model,
    layer_substrate,
)

__all__ = [
    "DISPERSION_KINDS",
    "DISPERSION_PRESETS",
    # ema
    "EMA_METHODS",
    # dispersion
    "CombinedDispersion",
    # layer
    "DispersionModel",
    "Drude",
    "Layer",
    "build_dispersion",
    "build_mixed_slab",
    "compute_nk_mixed",
    "default_params_for",
    "init_mixed",
    "layer_air",
    "layer_csv",
    "layer_model",
    "layer_substrate",
    "make_mixed_layer",
    "possibly_create",
]
