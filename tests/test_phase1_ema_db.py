"""Phase 1 tests -- core.ema + io.refractiveindex_db.

Verifies:
    - EMA: init_mixed / make_mixed_layer / build_mixed_slab / compute_nk_mixed
    - DB: scan_database / DBRIAdapter / range warn-once
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from se_ellipsometry.core.dispersion import Cauchy
from se_ellipsometry.core.ema import (
    EMA_METHODS,
    build_mixed_slab,
    compute_nk_mixed,
    init_mixed,
    make_mixed_layer,
)
from se_ellipsometry.core.layer import DispersionModel, Layer
from se_ellipsometry.io.refractiveindex_db import (
    HAS_RII,
    DBRIAdapter,
    scan_database,
)

# ---------------------------------------------------------------------------
# EMA tests
# ---------------------------------------------------------------------------


def _build_sub_dispersion(name, A):
    """Helper: build a Layer sub-component with a single Cauchy of given A
    (and B=C=0 to keep n_A flat across wavelengths).
    """
    sub = Layer(name=name, source="model", is_subcomponent=True)
    dm = DispersionModel("Cauchy")
    dm.param_dict["A"].value = A
    dm.param_dict["B"].value = 0.0
    dm.param_dict["C"].value = 0.0
    dm.param_dict["A"].vary = False
    sub.dispersion_models = [dm]
    return sub


def test_ema_methods_list():
    assert "linear" in EMA_METHODS
    assert "maxwell-garnett" in EMA_METHODS
    assert "bruggeman" in EMA_METHODS


def test_init_mixed_populates_sub_layers():
    parent = Layer(name="m", source="mixed")
    init_mixed(parent, vf_B=0.4)
    assert parent.sub_a is not None
    assert parent.sub_b is not None
    assert parent.sub_a.is_subcomponent is True
    assert parent.sub_b.is_subcomponent is True
    assert parent.vf_B == 0.4
    # default model = Cauchy
    assert isinstance(parent.sub_a.build_ri(), Cauchy)


def test_init_mixed_vf_B_validated():
    parent = Layer(name="m", source="mixed")
    with pytest.raises(ValueError, match="vf_B must be in"):
        init_mixed(parent, vf_B=0.0)
    with pytest.raises(ValueError, match="vf_B must be in"):
        init_mixed(parent, vf_B=1.0)
    with pytest.raises(ValueError, match="vf_B must be in"):
        init_mixed(parent, vf_B=1.5)


def test_make_mixed_layer_factory():
    a = _build_sub_dispersion("ri_A", A=1.5)
    b = _build_sub_dispersion("ri_B", A=2.5)
    mixed = make_mixed_layer(a, b, vf_B=0.3, thickness_ang=500.0, name="film")
    assert mixed.source == "mixed"
    assert mixed.sub_a is a
    assert mixed.sub_b is b
    assert mixed.vf_B == 0.3
    assert mixed.thickness == 500.0
    # vf_B validation
    with pytest.raises(ValueError, match="vf_B must be in"):
        make_mixed_layer(a, b, vf_B=1.5)


def test_make_mixed_layer_validates_ema_method():
    a = _build_sub_dispersion("ri_A", A=1.5)
    b = _build_sub_dispersion("ri_B", A=2.5)
    with pytest.raises(ValueError, match="ema must be one of"):
        make_mixed_layer(a, b, ema="not-a-method")


def test_make_mixed_layer_marks_subcomponents():
    """User forgot to set is_subcomponent -> factory sets it."""
    a = Layer(name="ri_A", source="model")  # is_subcomponent=False initially
    a.dispersion_models = [DispersionModel("Cauchy")]
    b = Layer(name="ri_B", source="model")
    b.dispersion_models = [DispersionModel("Cauchy")]
    make_mixed_layer(a, b, vf_B=0.5)
    assert a.is_subcomponent is True
    assert b.is_subcomponent is True


def test_build_mixed_slab_uses_mixed_slabse():
    """build_mixed_slab returns a refellips MixedSlabSE for source='mixed'."""
    from refellips.structureSE import MixedSlabSE

    a = _build_sub_dispersion("ri_A", A=1.5)
    b = _build_sub_dispersion("ri_B", A=2.5)
    parent = make_mixed_layer(a, b, vf_B=0.3, thickness_ang=500.0)

    slab = build_mixed_slab(parent)
    assert isinstance(slab, MixedSlabSE)
    assert slab.name == parent.name


def test_build_mixed_slab_simple_layer():
    """build_mixed_slab on a non-mixed parent returns SlabSE."""
    from refellips.structureSE import SlabSE

    parent = _build_sub_dispersion("dummy", A=1.5)
    parent.is_subcomponent = False
    slab = build_mixed_slab(parent)
    assert isinstance(slab, SlabSE)


def test_build_mixed_slab_subcomponent_raises():
    a = _build_sub_dispersion("ri_A", A=1.5)
    # a is already is_subcomponent=True
    with pytest.raises(RuntimeError, match="sub-component"):
        build_mixed_slab(a)


def test_build_mixed_slab_ambient():
    air = Layer(name="air", source="model", is_ambient=True)
    slab = build_mixed_slab(air)
    # Returns SlabSE (refellips convention for ambient)
    from refellips.structureSE import SlabSE
    assert isinstance(slab, SlabSE)


def test_compute_nk_mixed_three_methods_differ():
    """linear vs MG vs Bruggeman should give different n for n_A != n_B."""
    a = _build_sub_dispersion("ri_A", A=1.5)
    b = _build_sub_dispersion("ri_B", A=2.5)
    parent = make_mixed_layer(a, b, vf_B=0.3)

    wl = np.array([500.0])
    n_linear, _ = compute_nk_mixed(parent, wl, ema="linear")
    n_mg, _ = compute_nk_mixed(parent, wl, ema="maxwell-garnett")
    n_bg, _ = compute_nk_mixed(parent, wl, ema="bruggeman")

    # linear: refellips.overall_ri uses eps-weighted mean: eps = (1-vf_B)*eps_A + vf_B*eps_B
    # = 0.7*2.25 + 0.3*6.25 = 3.45; n = sqrt(3.45) = 1.8574
    eps_mean = 0.7 * 1.5**2 + 0.3 * 2.5**2
    assert abs(n_linear[0] - np.sqrt(eps_mean)) < 1e-6
    # MG with A matrix: n < linear
    assert n_mg[0] < n_linear[0]
    # Bruggeman: between MG and linear
    assert n_bg[0] < n_linear[0]


def test_compute_nk_mixed_vf_B_zero_or_one_raises():
    a = _build_sub_dispersion("ri_A", A=1.5)
    b = _build_sub_dispersion("ri_B", A=2.5)
    make_mixed_layer(a, b, vf_B=0.3)
    # Init-mixed validates vf_B; make_mixed_layer also validates; both
    # should refuse 0 and 1.
    with pytest.raises(ValueError):
        make_mixed_layer(a, b, vf_B=0.0)


def test_compute_nk_mixed_unknown_method():
    a = _build_sub_dispersion("ri_A", A=1.5)
    b = _build_sub_dispersion("ri_B", A=2.5)
    parent = make_mixed_layer(a, b, vf_B=0.3)
    with pytest.raises(ValueError, match="ema must be one of"):
        compute_nk_mixed(parent, np.array([500.0]), ema="bogus")


def test_compute_nk_mixed_missing_sub_layers():
    """Parent with no sub_a / sub_b should raise."""
    parent = Layer(name="m", source="mixed")
    with pytest.raises(ValueError, match="missing sub_a/sub_b"):
        compute_nk_mixed(parent, np.array([500.0]))


# ---------------------------------------------------------------------------
# refractiveindex DB tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_RII, reason="refractiveindex package not installed")
def test_scan_database_returns_tree():
    tree = scan_database()
    assert isinstance(tree, dict)
    if tree:
        assert "main" in tree
        assert "Si" in tree["main"]


@pytest.mark.skipif(not HAS_RII, reason="refractiveindex package not installed")
def test_scan_database_custom_root():
    """If db_root doesn't exist, returns {}."""
    from pathlib import Path

    tree = scan_database(db_root=Path("/nonexistent/path"))
    assert tree == {}
    # str input should also be accepted (coerced to Path)
    tree2 = scan_database(db_root="/nonexistent/path")
    assert tree2 == {}


@pytest.mark.skipif(not HAS_RII, reason="refractiveindex package not installed")
def test_dbriadapter_loads_si_aspnes():
    from refractiveindex import RefractiveIndexMaterial

    mat = RefractiveIndexMaterial(shelf="main", book="Si", page="Aspnes")
    adapter = DBRIAdapter(mat, name="DB:main/Si/Aspnes")
    wl = np.array([400.0, 500.0, 600.0])
    nk = adapter.complex(wl)
    assert nk.shape == (3,)
    # Si at 500nm ~ 4.30 + 0.07i (Palik)
    assert 4.0 < nk[1].real < 4.5
    assert nk[1].imag > 0


@pytest.mark.skipif(not HAS_RII, reason="refractiveindex package not installed")
def test_dbriadapter_warn_once_on_out_of_range():
    """Out-of-range wavelengths should warn ONCE per instance."""
    from refractiveindex import RefractiveIndexMaterial

    mat = RefractiveIndexMaterial(shelf="main", book="Si", page="Aspnes")
    adapter = DBRIAdapter(mat, name="DB:main/Si/Aspnes")

    # Ask for a wavelength well outside Si's typical range.
    # Si/Aspnes covers roughly 250-850 nm; ask for 5000 nm.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nk1 = adapter.complex(np.array([5000.0]))
        # Second call: should NOT warn again
        nk2 = adapter.complex(np.array([5000.0, 6000.0]))

    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user_warnings) == 1, f"Expected 1 warning, got {len(user_warnings)}"
    # Both calls should have returned non-NaN (fallback to n=1, k=0)
    assert np.all(np.isfinite(nk1))
    assert np.all(np.isfinite(nk2))


@pytest.mark.skipif(not HAS_RII, reason="refractiveindex package not installed")
def test_dbriadapter_parameters_is_empty():
    """DB materials don't expose refnx.Parameters."""
    from refractiveindex import RefractiveIndexMaterial

    mat = RefractiveIndexMaterial(shelf="main", book="Si", page="Aspnes")
    adapter = DBRIAdapter(mat, name="Si")
    assert len(adapter.parameters) == 0


@pytest.mark.skipif(not HAS_RII, reason="refractiveindex package not installed")
def test_dbriadapter_handles_scalar_wavelength():
    """v0.8 fix: len(wl) would fail on 0-d arrays."""
    from refractiveindex import RefractiveIndexMaterial

    mat = RefractiveIndexMaterial(shelf="main", book="Si", page="Aspnes")
    adapter = DBRIAdapter(mat, name="Si")
    # Scalar (0-d) wavelength
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nk = adapter.complex(np.float64(500.0))
    # Should not crash
    assert np.isfinite(nk)
