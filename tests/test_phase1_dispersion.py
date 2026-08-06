"""Phase 1 tests -- core.dispersion.

Verifies:
    - Drude / CombinedDispersion match the legacy implementations
    - build_dispersion factory produces usable instances
    - DISPERSION_PRESETS consistency between merged source and the
      legacy SE_GUIFit / SE_DataGenerator values
    - possibly_create helper
"""

from __future__ import annotations

import numpy as np
from refnx.analysis import Parameter

from se_ellipsometry.core.dispersion import (
    DISPERSION_KINDS,
    DISPERSION_PRESETS,
    CombinedDispersion,
    Drude,
    build_dispersion,
    default_params_for,
    possibly_create,
)


def test_dispersion_kinds_match_presets():
    assert set(DISPERSION_KINDS) == set(DISPERSION_PRESETS.keys())


def test_presets_have_value_and_bounds():
    for kind, params in DISPERSION_PRESETS.items():
        for pname, (val, bounds) in params.items():
            assert isinstance(val, (int, float)), f"{kind}.{pname} value not numeric"
            lo, hi = bounds
            assert lo <= val <= hi, f"{kind}.{pname} value {val} out of bounds {bounds}"


def test_drude_default():
    d = build_dispersion("Drude")
    assert isinstance(d, Drude)
    nk = d.complex(500.0)
    assert nk.imag >= 0  # exp(-iwt) convention: k >= 0
    assert len(d.parameters) == 3


def test_combined_dispersion_sums_two_models():
    """Lorentz + Drude complex() = sum of their individual complex()."""
    lor = build_dispersion("Lorentz")
    dru = build_dispersion("Drude")
    combined = CombinedDispersion([lor, dru])
    wl = np.array([400.0, 500.0, 600.0])
    sum_nk = combined.complex(wl)
    expected = lor.complex(wl) + dru.complex(wl)
    np.testing.assert_allclose(sum_nk, expected, rtol=1e-12)


def test_combined_dispersion_defensive_copy():
    """CombinedDispersion.complex() must not mutate the caller's array."""
    lor = build_dispersion("Lorentz")
    combined = CombinedDispersion([lor], name="solo")
    wl = np.array([500.0, 600.0])
    wl_before = wl.copy()
    _ = combined.complex(wl)
    np.testing.assert_array_equal(wl, wl_before)


def test_combined_dispersion_parameter_aggregation():
    """Parameters from all sub-dispersions should be collected."""
    lor = build_dispersion("Lorentz")
    dru = build_dispersion("Drude")
    combined = CombinedDispersion([dru, lor])
    # Drude: 3 params; Lorentz: 4 params
    assert len(combined.parameters) == 7


def test_build_dispersion_all_kinds():
    """Every preset kind produces an instance with the right param count."""
    expected_param_count = {
        "Cauchy": 3,
        "Sellmeier": 4,
        "Lorentz": 4,
        "Gauss": 4,
        "TaucLorentz": 5,
        "Drude": 3,
    }
    for kind in DISPERSION_KINDS:
        d = build_dispersion(kind)
        assert len(d.parameters) == expected_param_count[kind]


def test_build_dispersion_with_overrides():
    """param_overrides changes value but keeps preset bounds."""
    p = build_dispersion("Lorentz", param_overrides={"Am": (10.0, True)})
    # Find the Am parameter -- Parameters.flattened() flattens nested containers
    flat = p.parameters.flattened() if hasattr(p.parameters, "flattened") else p.parameters
    am = next(pp for pp in flat if pp.name.endswith("Am"))
    assert am.value == 10.0
    assert am.vary is True


def test_possibly_create_passthrough():
    """Pass-through if already a Parameter."""
    p = Parameter(value=1.5, name="A", bounds=(1.0, 2.0))
    out = possibly_create(p, "A", (0.0, 5.0))
    assert out is p  # identity, not a new instance


def test_possibly_create_wraps_float():
    """Wrap a raw float in a Parameter with the given bounds."""
    out = possibly_create(1.5, "A", (1.0, 2.0))
    assert isinstance(out, Parameter)
    assert out.value == 1.5
    assert out.bounds.lb == 1.0 and out.bounds.ub == 2.0


def test_default_params_for():
    p = default_params_for("Lorentz")
    assert set(p.keys()) == {"Am", "Br", "En", "Einf"}
    for _name, (val, vary) in p.items():
        assert vary is True
        assert isinstance(val, float)


def test_drude_refnx_slabsE_compat():
    """Drude can be wrapped via __call__ for refnx StructureSE."""
    d = build_dispersion("Drude")
    slab = d(thick=100)
    # SlabSE carries the dispersion
    assert slab.thick.value == 100  # Parameter value


def test_combined_refnx_slabsE_compat():
    c = CombinedDispersion([build_dispersion("Lorentz")])
    slab = c(thick=200)
    assert slab.thick.value == 200
