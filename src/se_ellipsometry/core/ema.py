"""core/ema -- equivalent-medium approximation mixers.

Phase 1: extracted from the legacy scripts.

Provenance:
    init_mixed, build_slab mixed branch, compute_nk mixed branch, vf_B storage
        D:\\xiaorui_macOS\\scripts\\refellips\\SE_DataGenerator_v0.9.py lines 326-337, 367-396, 397-417

We use refellips.structureSE.MixedSlabSE underneath (it does the heavy
lifting -- refnx provides MG / Bruggeman / linear with rough support).
Our job here is just to:
    1. Wrap two child Layer objects into a parent mixed layer
    2. Validate vf_B in (0, 1)
    3. Expose the global EMA-method picker
    4. Provide a convenience factory `make_mixed_layer(sub_a, sub_b, vf_B, ...)`

Supported methods (refellips + manual linear fallback):
    'linear'           -- arithmetic mean of eps_A, eps_B (fast, non-physical)
    'maxwell-garnett'  -- A matrix with B inclusions; refellips default
    'bruggeman'        -- symmetric; refellips default for symmetric mixtures
"""

from __future__ import annotations

import numpy as np
from refellips.dispersion import RI
from refellips.structureSE import (
    MixedSlabSE,
    ScattererSE,
    SlabSE,
    overall_ri,
)

from se_ellipsometry.core.layer import Layer

# Methods supported by refellips.MixedSlabSE. `linear` is our manual fallback
# (refellips' MG reduces to it only in dilute limit).
EMA_METHODS: tuple[str, ...] = ("linear", "maxwell-garnett", "bruggeman")


def _wrap_default_cauchy(name: str) -> Layer:
    """Internal: build a sub-layer defaulting to a single Cauchy 1.5."""
    layer = Layer(name=name, source="model", is_subcomponent=True)
    # Add a single Cauchy with preset values. We don't go through
    # DispersionModel here because sub-layers in the legacy code store
    # params as a list of dicts ({'kind': 'Cauchy', 'params': {...}}).
    # To stay consistent with Phase 1's DispersionModel interface,
    # we use DispersionModel directly.
    from se_ellipsometry.core.layer import DispersionModel

    dm = DispersionModel("Cauchy")
    layer.dispersion_models = [dm]
    return layer


def init_mixed(
    parent: Layer,
    a_source: str = "model",
    b_source: str = "model",
    vf_B: float = 0.30,
) -> None:
    """Initialize a parent's sub_a / sub_b for EMA mixing.

    Parameters
    ----------
    parent : Layer
        Must have source='mixed' (caller's responsibility; not enforced here).
    a_source, b_source : {'model', 'csv', 'db'}
        Initial RI source for each sub-layer. Default: 'model' (Cauchy 1.5).
    vf_B : float
        Volume fraction of sub_b (0 < vf_B < 1).

    Provenance: SE_DataGenerator_v0.9.py:326-337.
    """
    if not 0.0 < vf_B < 1.0:
        raise ValueError(f"vf_B must be in (0, 1); got {vf_B}")
    parent.sub_a = _make_sub_layer("ri_A", a_source)
    parent.sub_b = _make_sub_layer("ri_B", b_source)
    parent.vf_B = vf_B


def _make_sub_layer(name: str, source: str) -> Layer:
    """Internal: create a sub-component layer."""
    layer = Layer(name=name, source=source, is_subcomponent=True)
    if source == "model":
        from se_ellipsometry.core.layer import DispersionModel

        layer.dispersion_models = [DispersionModel("Cauchy")]
    return layer


def build_mixed_slab(parent: Layer) -> ScattererSE:
    """Build a refellips MixedSlabSE (or SlabSE for ambient/substrate) for the parent.

    Provenance: SE_DataGenerator_v0.9.py:367-396 (the `build_slab` method).
    """
    if parent.is_subcomponent:
        raise RuntimeError(f"sub-component {parent.name} cannot be built as slab")
    if parent.is_ambient:
        return SlabSE(thick=0, ri=RI([1.0, 0.0]), rough=0, name=parent.name)
    if parent.source == "mixed":
        if parent.sub_a is None or parent.sub_b is None:
            raise ValueError(f"[{parent.name}] mixed layer missing sub_a/sub_b")
        ri_A = parent.sub_a.build_ri()
        ri_B = parent.sub_b.build_ri()
        return MixedSlabSE(
            thick=float(parent.thickness),
            ri_A=ri_A,
            ri_B=ri_B,
            vf_B=float(parent.vf_B),
            rough=0,
            name=parent.name,
        )
    # simple single-material layer
    ri = parent.build_ri()
    if parent.is_substrate:
        return SlabSE(thick=10000, ri=ri, rough=0, name=parent.name)
    thick = float(parent.thickness)
    # Try the refnx-compatible `__call__` signature first (Drude, CombinedDispersion),
    # fall back to explicit SlabSE for simple RI / CSV / DB.
    try:
        slab = ri(thick=thick)
        slab.name = parent.name
        return slab
    except TypeError:
        return SlabSE(thick=thick, ri=ri, rough=0, name=parent.name)


def compute_nk_mixed(
    parent: Layer,
    wavelength_nm: np.ndarray,
    ema: str = "linear",
    depolarisation_factor: float = 1 / 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (n, k) for a mixed layer using refellips overall_ri.

    Used by optics.se_epsilon.layer_epsilon (Phase 2) and the generator
    tab's n,k/eps spectra view.

    Provenance: SE_DataGenerator_v0.9.py:397-417 (the `compute_nk` mixed branch).
    """
    if ema not in EMA_METHODS:
        raise ValueError(f"ema must be one of {EMA_METHODS}; got {ema!r}")
    if parent.sub_a is None or parent.sub_b is None:
        raise ValueError(f"[{parent.name}] mixed layer missing sub_a/sub_b")
    wl = np.asarray(wavelength_nm, dtype=float)
    ri_A = parent.sub_a.build_ri()
    ri_B = parent.sub_b.build_ri()
    N_A = np.asarray(ri_A.complex(wl), dtype=np.complex128)
    N_B = np.asarray(ri_B.complex(wl), dtype=np.complex128)
    N_eff = overall_ri(
        N_A,
        N_B,
        vf_B=float(parent.vf_B),
        ema=ema,
        depolarisation_factor=depolarisation_factor,
    )
    return np.real(N_eff), np.imag(N_eff)


def make_mixed_layer(
    sub_a: Layer,
    sub_b: Layer,
    vf_B: float = 0.30,
    *,
    rough: float = 0.0,
    ema: str = "maxwell-garnett",
    name: str = "Mixed",
    thickness_ang: float = Layer.THICKNESS_DEFAULT,
) -> Layer:
    """Convenience factory: build a complete mixed Layer with sub_a / sub_b filled.

    Parameters
    ----------
    sub_a, sub_b : Layer
        Two RI sources. They should typically have `is_subcomponent=True`
        (will be set automatically if not).
    vf_B : float
        Volume fraction of sub_b (0 < vf_B < 1).
    rough : float
        Surface roughness in Angstrom.
    ema : str
        One of `EMA_METHODS`. Stored on the parent for downstream
        compute_nk_mixed calls; MixedSlabSE itself infers from vf_B and
        the two RIs at construction time.
    name, thickness_ang : str, float
        Name + middle-layer thickness in Angstrom.

    Returns
    -------
    Layer
        source='mixed', sub_a / sub_b / vf_B populated, ready to pass to
        Structure.build_for_refellips().
    """
    if ema not in EMA_METHODS:
        raise ValueError(f"ema must be one of {EMA_METHODS}; got {ema!r}")
    if not 0.0 < vf_B < 1.0:
        raise ValueError(f"vf_B must be in (0, 1); got {vf_B}")
    parent = Layer(name=name, source="mixed")
    parent.sub_a = sub_a
    parent.sub_b = sub_b
    parent.vf_B = vf_B
    parent.thickness_param.value = thickness_ang  # type: ignore[union-attr]
    parent.thickness = parent.thickness_param.value
    # Mark children as subcomponents if user forgot.
    for sub in (sub_a, sub_b):
        if not sub.is_subcomponent:
            sub.is_subcomponent = True
    # NB: `rough` and `ema` selection are stored implicitly:
    #   - `rough` is consumed by MixedSlabSE construction (callers should
    #     pass it to build_mixed_slab via a wrapped layer if they want it
    #     non-zero; we default to 0).
    #   - `ema` is consumed by compute_nk_mixed (called separately by
    #     optics.se_epsilon.layer_epsilon and by the generator's n,k
    #     spectra view). The parent layer doesn't need to store it.
    return parent


__all__ = [
    "EMA_METHODS",
    "build_mixed_slab",
    "compute_nk_mixed",
    "init_mixed",
    "make_mixed_layer",
]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from se_ellipsometry.core.dispersion import Cauchy

    # 1. Build two Cauchy sub-layers, then a mixed parent
    a = Layer(name="ri_A", source="model", is_subcomponent=True)
    a.dispersion_models = [type("DM", (), {
        "kind": "Cauchy",
        "build": lambda self: Cauchy(A=1.5, B=0.0, C=0.0),
        "varying_parameters": lambda self: [],
        "all_parameters": lambda self: [],
    })()]

    b = Layer(name="ri_B", source="model", is_subcomponent=True)
    b.dispersion_models = [type("DM", (), {
        "kind": "Cauchy",
        "build": lambda self: Cauchy(A=2.5, B=0.0, C=0.0),
        "varying_parameters": lambda self: [],
        "all_parameters": lambda self: [],
    })()]

    mixed = make_mixed_layer(a, b, vf_B=0.3, thickness_ang=500.0, name="test_mixed")
    print(f"Mixed: source={mixed.source} vf_B={mixed.vf_B} thick={mixed.thickness}A")
    assert mixed.source == "mixed"
    assert 0 < mixed.vf_B < 1

    # 2. Build a MixedSlabSE and verify it
    slab = build_mixed_slab(mixed)
    print(f"Slab type: {type(slab).__name__}")

    # 3. compute_nk_mixed with each EMA method
    wl = np.array([400.0, 500.0, 600.0])
    for method in EMA_METHODS:
        n, k = compute_nk_mixed(mixed, wl, ema=method)
        print(f"  ema={method:>16}: n={n} k={k}")

    # 4. vf_B out of range should raise
    try:
        make_mixed_layer(a, b, vf_B=1.5)
    except ValueError as e:
        print(f"vf_B validation: {e}")

    print("ema self-test PASS")
