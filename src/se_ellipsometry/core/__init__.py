"""core -- layer / dispersion / structure / EMA primitives."""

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
from se_ellipsometry.core.structure import (
    Range,
    Structure,
    energy_to_wavelength,
    wavelength_to_energy,
)

__all__ = [
    "DISPERSION_KINDS",
    "DISPERSION_PRESETS",
    "EMA_METHODS",
    "CombinedDispersion",
    "DispersionModel",
    "Drude",
    "Layer",
    "Range",
    "Structure",
    "build_dispersion",
    "build_mixed_slab",
    "compute_nk_mixed",
    "default_params_for",
    "energy_to_wavelength",
    "init_mixed",
    "layer_air",
    "layer_csv",
    "layer_model",
    "layer_substrate",
    "make_mixed_layer",
    "possibly_create",
    "wavelength_to_energy",
]
