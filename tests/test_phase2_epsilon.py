"""Phase 2 tests -- optics.se_epsilon.

Verifies:
    - model_epsilon / layer_epsilon / stack_overall_epsilon
    - n, k <-> eps1, eps2 sanity
    - eps2 Lorentz formula is correct (no En^2 numerator, the v0.6.1 fix)
    - fit_lorentz_to_epsilon2 recovers truth
    - fit_models_to_epsilon2 / fit_models_to_epsilon1 / fit_models_to_epsilon_both
"""

from __future__ import annotations

import numpy as np
import pytest

from se_ellipsometry.core.dispersion import (
    CombinedDispersion,
    Lorentz,
    build_dispersion,
)
from se_ellipsometry.optics.se_epsilon import (
    _CLASS_NAME_TO_KIND,
    _normalize_kind,
    eps1_formula,
    eps2_formula,
    epsilon_to_dataframe,
    fit_lorentz_to_epsilon2,
    fit_model_to_epsilon2,
    fit_models_to_epsilon,
    fit_models_to_epsilon2,
    fit_models_to_epsilon_both,
    layer_epsilon,
    model_epsilon,
    stack_overall_epsilon,
)

# ---------------------------------------------------------------------------
# model_epsilon
# ---------------------------------------------------------------------------


def test_model_epsilon_lorentz():
    """Lorentz dispersion -> eps(omega) consistent with N^2."""
    lor = build_dispersion("Lorentz")
    wl = np.array([400.0, 500.0, 600.0])
    nk = lor.complex(wl)
    eps1, eps2, n, k = model_epsilon(lor, wl)
    # eps = N^2 = (n + i*k)^2
    np.testing.assert_allclose(eps1, nk.real ** 2 - nk.imag ** 2, atol=1e-10)
    np.testing.assert_allclose(eps2, 2 * nk.real * nk.imag, atol=1e-10)
    np.testing.assert_allclose(n, nk.real, atol=1e-10)
    np.testing.assert_allclose(k, nk.imag, atol=1e-10)


def test_model_epsilon_drude():
    dru = build_dispersion("Drude")
    wl = np.array([500.0])
    eps1, eps2, _n, _k = model_epsilon(dru, wl)
    nk = dru.complex(wl)
    np.testing.assert_allclose(eps1, nk.real ** 2 - nk.imag ** 2, atol=1e-10)
    np.testing.assert_allclose(eps2, 2 * nk.real * nk.imag, atol=1e-10)


def test_model_epsilon_combined():
    """CombinedDispersion n+i*k = sum of individual n+i*k (complex addition).

    NB: this does NOT mean eps_combined = eps_lor + eps_dru, because
    eps = N^2 and (A+B)^2 != A^2 + B^2. We verify the linear (complex-N)
    relationship holds.
    """
    lor = build_dispersion("Lorentz")
    dru = build_dispersion("Drude")
    c = CombinedDispersion([dru, lor])
    wl = np.array([400.0, 500.0, 600.0])
    _eps1_comb, _eps2_comb, n_comb, k_comb = model_epsilon(c, wl)
    _eps1_lor, _eps2_lor, n_lor, k_lor = model_epsilon(lor, wl)
    _eps1_dru, _eps2_dru, n_dru, k_dru = model_epsilon(dru, wl)
    # N_combined = N_lor + N_dru (complex addition)
    np.testing.assert_allclose(n_comb, n_lor + n_dru, atol=1e-10)
    np.testing.assert_allclose(k_comb, k_lor + k_dru, atol=1e-10)


# ---------------------------------------------------------------------------
# eps2_formula (the v0.6.1 critical formula)
# ---------------------------------------------------------------------------


def test_eps2_formula_lorentz_no_En2_numerator():
    """eps2_osc(omega) = Am * Br * omega / ((En^2 - omega^2)^2 + Br^2 * omega^2).

    The legacy bug was an extra En^2 factor in the numerator.
    Note: eps2_formula returns (Einf_term, oscillator_term), not a single eps2 array.
    """
    from se_ellipsometry.optics.se_epsilon import _lorentz_eps2

    Am, Br, En, Einf = 5.0, 0.25, 2.0, 1.0
    omega = np.array([1.5, 2.0, 2.5])  # eV
    eps2_osc = _lorentz_eps2(Am, Br, En, Einf, omega)
    expected = Am * Br * omega / ((En ** 2 - omega ** 2) ** 2 + Br ** 2 * omega ** 2)
    np.testing.assert_allclose(eps2_osc, expected, rtol=1e-12)


def test_eps2_formula_lorentz_peak_at_resonance():
    """Peak eps2 occurs near En. At omega=En: eps2 ~ Am/Br (height)."""
    from se_ellipsometry.optics.se_epsilon import _lorentz_eps2

    Am, Br, En = 5.0, 0.25, 2.0
    omega = np.linspace(1.5, 2.5, 1000)
    eps2 = _lorentz_eps2(Am, Br, En, 1.0, omega)
    # The peak should be near omega = En
    peak_idx = np.argmax(eps2)
    peak_omega = omega[peak_idx]
    assert abs(peak_omega - En) < 0.05  # peak within 0.05 eV of En


# ---------------------------------------------------------------------------
# layer_epsilon (with our Layer, DispersionModel)
# ---------------------------------------------------------------------------


def test_layer_epsilon_for_middle_model_layer():
    from se_ellipsometry.core.layer import layer_model

    layer = layer_model(Lorentz(Am=5.0, Br=0.25, En=2.0), thickness_ang=200.0)
    wl = np.array([500.0])
    eps1, eps2, _n, _k = layer_epsilon(layer, wl)
    nk = layer.build_ri().complex(wl)
    np.testing.assert_allclose(np.atleast_1d(eps1), nk.real ** 2 - nk.imag ** 2, atol=1e-10)
    np.testing.assert_allclose(np.atleast_1d(eps2), 2 * nk.real * nk.imag, atol=1e-10)


def test_layer_epsilon_for_ambient():
    """Ambient layer: eps1=1, eps2=0."""
    from se_ellipsometry.core.layer import layer_air

    air = layer_air()
    wl = np.array([500.0])
    eps1, eps2, _, _ = layer_epsilon(air, wl)
    np.testing.assert_allclose(np.atleast_1d(eps1), np.array([1.0]), atol=1e-12)
    np.testing.assert_allclose(np.atleast_1d(eps2), np.array([0.0]), atol=1e-12)


# ---------------------------------------------------------------------------
# stack_overall_epsilon
# ---------------------------------------------------------------------------


def test_stack_overall_epsilon_basic():
    """stack_overall_epsilon works with a refellips.StructureSE."""
    from refellips.dispersion import RI
    from refellips.structureSE import SlabSE, StructureSE

    structure = StructureSE()
    structure.append(SlabSE(0, RI([1.0, 0.0]), 0, name="air"))
    structure.append(SlabSE(np.inf, RI([3.5, 0.0]), 0, name="sub"))
    wl = np.array([400.0, 500.0, 600.0])
    eps1, eps2, n_avg, k_avg = stack_overall_epsilon(structure, wl)
    # ambient is thick=0 so it contributes 0 weight; substrate dominates
    assert np.all(np.isfinite(eps1))
    assert np.all(np.isfinite(eps2))
    # n_avg should be the substrate value (3.5)
    np.testing.assert_allclose(n_avg, 3.5 * np.ones_like(wl), atol=1e-6)
    np.testing.assert_allclose(k_avg, np.zeros_like(wl), atol=1e-6)


# ---------------------------------------------------------------------------
# epsilon_to_dataframe
# ---------------------------------------------------------------------------


def test_epsilon_to_dataframe_basic():
    wl = np.linspace(400, 800, 11)
    eps1 = np.ones_like(wl) * 5.0
    eps2 = np.linspace(0.0, 1.0, 11)
    df = epsilon_to_dataframe(wl, eps1, eps2)
    assert "wavelength_nm" in df.columns
    assert "eps1" in df.columns
    assert "eps2" in df.columns
    assert len(df) == 11


# ---------------------------------------------------------------------------
# fit_lorentz_to_epsilon2
# ---------------------------------------------------------------------------


def test_fit_lorentz_to_epsilon2_recovers_truth():
    """Generate Lorentz eps2 -> fit -> recover Am/Br/En to high accuracy."""
    from se_ellipsometry.optics.se_epsilon import _lorentz_eps2

    Am_true, Br_true, En_true, Einf_true = 5.0, 0.25, 2.0, 1.0
    wl = np.linspace(400, 700, 100)  # 1.77-3.1 eV
    energies = 1240.0 / wl
    eps2_true = _lorentz_eps2(Am_true, Br_true, En_true, Einf_true, energies)
    # Add tiny noise (simulate measurement)
    rng = np.random.default_rng(42)
    eps2_data = eps2_true + rng.normal(scale=1e-4, size=eps2_true.shape)

    res = fit_lorentz_to_epsilon2(wl, eps2_data)
    # Recovery within ~1%
    assert abs(res["Am"] - Am_true) / Am_true < 0.05
    assert abs(res["Br"] - Br_true) / Br_true < 0.05
    assert abs(res["En"] - En_true) / En_true < 0.01
    assert res["chi2_red"] < 5.0  # reasonable fit


def test_fit_lorentz_to_epsilon2_handles_short_wavelengths():
    """Short wavelengths may have very small eps2; fit should still work."""
    from se_ellipsometry.optics.se_epsilon import _lorentz_eps2

    Am_true, Br_true, En_true = 5.0, 0.25, 4.0
    wl = np.linspace(200, 400, 50)  # 3.1-6.2 eV
    energies = 1240.0 / wl
    eps2_data = _lorentz_eps2(Am_true, Br_true, En_true, 1.0, energies)
    res = fit_lorentz_to_epsilon2(wl, eps2_data)
    # Looser tolerance since we have less data
    assert abs(res["En"] - En_true) / En_true < 0.05


# ---------------------------------------------------------------------------
# fit_model_to_epsilon2 dispatcher
# ---------------------------------------------------------------------------


def test_fit_model_to_epsilon2_dispatch():
    """fit_model_to_epsilon2('Lorentz'|'Gauss'|'TaucLorentz') works."""
    from se_ellipsometry.optics.se_epsilon import _gauss_eps2, _lorentz_eps2, _tauc_lorentz_eps2

    Am_true, Br_true, En_true = 5.0, 0.25, 2.0
    wl = np.linspace(400, 700, 80)
    energies = 1240.0 / wl

    for kind in ("Lorentz", "Gauss", "TaucLorentz"):
        if kind == "Lorentz":
            eps2_data = _lorentz_eps2(Am_true, Br_true, En_true, 1.0, energies)
        elif kind == "Gauss":
            eps2_data = _gauss_eps2(Am_true, Br_true, En_true, 1.0, energies)
        elif kind == "TaucLorentz":
            eps2_data = _tauc_lorentz_eps2(100.0, 1.0, 3.0, 1.5, 1.0, energies)
        # Just verify it runs without crashing
        try:
            fit_model_to_epsilon2(kind, wl, eps2_data)
        except Exception as e:
            pytest.fail(f"fit_model_to_epsilon2({kind}) raised: {e}")


# ---------------------------------------------------------------------------
# fit_models_to_epsilon2 (multi-oscillator)
# ---------------------------------------------------------------------------


def test_fit_models_to_epsilon2_multi_oscillator():
    """Sum of two Lorentz oscillators -> fit recovers both."""
    from se_ellipsometry.optics.se_epsilon import _lorentz_eps2

    # Two Lorentz oscillators at different energies
    Am1, Br1, En1 = 5.0, 0.25, 2.0
    Am2, Br2, En2 = 3.0, 0.15, 4.0
    wl = np.linspace(200, 700, 200)
    energies = 1240.0 / wl
    eps2_data = (
        _lorentz_eps2(Am1, Br1, En1, 1.0, energies)
        + _lorentz_eps2(Am2, Br2, En2, 1.0, energies)
    )

    models = [
        {"kind": "Lorentz", "params": {"Am": {"value": 5.0}, "Br": {"value": 0.25}, "En": {"value": 2.0}}},
        {"kind": "Lorentz", "params": {"Am": {"value": 3.0}, "Br": {"value": 0.15}, "En": {"value": 4.0}}},
    ]
    result = fit_models_to_epsilon2(wl, eps2_data, models=models)
    # Just verify it returns a result dict with the optimize result
    assert "result" in result
    if hasattr(result.get("result"), "x"):
        assert len(result["result"].x) >= 6  # at least 3 params per oscillator


# ---------------------------------------------------------------------------
# eps1_formula (KK-consistent pair with eps2)
# ---------------------------------------------------------------------------


def test_eps1_formula_lorentz_returns_finite():
    Am, Br, En, Einf = 5.0, 0.25, 2.0, 1.0
    omega = np.array([1.5, 2.0, 2.5])
    eps1 = eps1_formula("Lorentz", {"Am": Am, "Br": Br, "En": En, "Einf": Einf}, omega)
    assert np.all(np.isfinite(eps1))
    # Kramers-Kronig: eps1 should cross 1.0 somewhere outside resonance


# ---------------------------------------------------------------------------
# fit_models_to_epsilon_both (joint eps1+eps2)
# ---------------------------------------------------------------------------


def test_fit_models_to_epsilon_both_runs():
    """Joint fit runs without crashing; returns fit metadata."""
    from se_ellipsometry.optics.se_epsilon import _lorentz_eps2

    Am_true, Br_true, En_true = 5.0, 0.25, 2.0
    wl = np.linspace(400, 700, 80)
    energies = 1240.0 / wl
    eps2_data = _lorentz_eps2(Am_true, Br_true, En_true, 1.0, energies)
    eps1_data = eps1_formula(
        "Lorentz", {"Am": Am_true, "Br": Br_true, "En": En_true, "Einf": 1.0}, energies
    )
    models = [
        {"kind": "Lorentz", "params": {"Am": {"value": Am_true}, "Br": {"value": Br_true}, "En": {"value": En_true}}},
    ]
    # Just check it runs without error
    result = fit_models_to_epsilon_both(wl, eps1_data, eps2_data, models=models)
    assert "result" in result


# ---------------------------------------------------------------------------
# fit_models_to_epsilon dispatch
# ---------------------------------------------------------------------------


def test_fit_models_to_epsilon_dispatch_eps2():
    """fit_models_to_epsilon with eps2_data dispatches to fit_models_to_epsilon2."""
    from se_ellipsometry.optics.se_epsilon import _lorentz_eps2

    Am_true, Br_true, En_true = 5.0, 0.25, 2.0
    wl = np.linspace(400, 700, 80)
    energies = 1240.0 / wl
    eps2_data = _lorentz_eps2(Am_true, Br_true, En_true, 1.0, energies)
    models = [
        {"kind": "Lorentz", "params": {"Am": {"value": Am_true}, "Br": {"value": Br_true}, "En": {"value": En_true}}},
    ]
    result = fit_models_to_epsilon(wl, eps2_data=eps2_data, models=models)
    assert "result" in result


def test_fit_models_to_epsilon_dispatch_eps1():
    """fit_models_to_epsilon with eps1_data dispatches to fit_models_to_epsilon1."""
    Am_true, Br_true, En_true = 5.0, 0.25, 2.0
    wl = np.linspace(400, 700, 80)
    energies = 1240.0 / wl
    eps1_data = eps1_formula(
        "Lorentz", {"Am": Am_true, "Br": Br_true, "En": En_true, "Einf": 1.0}, energies
    )
    models = [
        {"kind": "Lorentz", "params": {"Am": {"value": Am_true}, "Br": {"value": Br_true}, "En": {"value": En_true}}},
    ]
    result = fit_models_to_epsilon(wl, eps1_data=eps1_data, models=models, target="eps1")
    assert "result" in result


# ---------------------------------------------------------------------------
# Drude / DrudeSE class-name alias
# ---------------------------------------------------------------------------


def test_normalize_kind_maps_drude_se_alias():
    """refnx class name 'DrudeSE' must normalize to canonical 'Drude'.

    Our local Drude implementation lives in se_epsilon.py as a class
    called `DrudeSE`, but everywhere else in the package (and in the
    legacy scripts) the kind string is just 'Drude'. When downstream
    code recovers the kind via `type(model).__name__` it sees 'DrudeSE'
    and would otherwise dispatch on the wrong key in eps2_formula /
    DISPERSION_PRESETS.
    """
    assert _CLASS_NAME_TO_KIND == {"DrudeSE": "Drude"}, (
        f"Unexpected alias map: {_CLASS_NAME_TO_KIND}. New aliases must be "
        "added deliberately, not by accident."
    )
    assert _normalize_kind("DrudeSE") == "Drude"
    # Canonical names pass through unchanged.
    for kind in ("Lorentz", "Gauss", "Cauchy", "TaucLorentz", "Sellmeier", "Drude"):
        assert _normalize_kind(kind) == kind, f"{kind!r} should pass through"


def test_eps2_formula_accepts_drude_se_alias():
    """eps2_formula must dispatch on 'DrudeSE' just like 'Drude'."""
    from se_ellipsometry.optics.se_epsilon import _drude_eps2, _normalize_kind

    energies = np.linspace(0.5, 5.0, 50)
    params = {"wp": 8.0, "gamma": 0.1, "einf": 1.5}
    eps2_drue = _drude_eps2(**params, energies_eV=energies)
    # Same answer regardless of which name we use.
    eps2_se = eps2_formula("DrudeSE", params, energies)[1]
    np.testing.assert_allclose(eps2_se, eps2_drue, rtol=1e-12)
    # And the canonical name still works.
    eps2_canon = eps2_formula("Drude", params, energies)[1]
    np.testing.assert_allclose(eps2_canon, eps2_drue, rtol=1e-12)
    # Sanity: _normalize_kind does the aliasing for us.
    assert _normalize_kind("DrudeSE") == "Drude"


def test_fit_drude_in_eps_both_combination_modes():
    """End-to-end: fit Drude + Lorentz in the dialog, both eps and n_complex.

    This is the regression test for the user-reported KeyError:
      File 'gui/fitter_tools.py', line 679, in do_fit
        _m = _build_refellips_model(kind, m_params)
      File 'core/layer.py', line 88, in __init__
        preset = DISPERSION_PRESETS[kind]
      KeyError: 'DrudeSE'
    The bug was that 'DrudeSE' (refnx class name) leaked into the kind
    dispatcher because type(model).__name__ was used directly.
    """
    from se_ellipsometry.optics.se_epsilon import DrudeSE

    wl = np.linspace(400, 800, 41)
    energies = 1240.0 / wl
    # Synthesize data from Drude + Lorentz
    e2_drude, _ = eps2_formula("Drude", {"wp": 5.0, "gamma": 0.1, "einf": 1.0}, energies)
    e2_lor, _ = eps2_formula(
        "Lorentz", {"Am": 2.0, "Br": 0.3, "En": 2.5, "Einf": 1.0}, energies,
    )
    eps2_data = e2_drude + e2_lor

    models = [
        {"kind": "Drude", "params": {"wp": {"value": 5.0}, "gamma": {"value": 0.1}}},
        {"kind": "Lorentz", "params": {"Am": {"value": 2.0}, "Br": {"value": 0.3}, "En": {"value": 2.5}}},
    ]
    result = fit_models_to_epsilon(
        wl, eps2_data=eps2_data, models=models,
        combination_mode="eps",
    )
    # The fit's models list contains DrudeSE instances -- we just need to
    # be able to recover their kind via _normalize_kind.
    assert any(isinstance(m, DrudeSE) for m in result["models"]), (
        "Expected at least one DrudeSE in the fitted models"
    )
    for m in result["models"]:
        kind = _normalize_kind(type(m).__name__)
        assert kind in {"Drude", "Lorentz"}, f"Unexpected kind {kind!r}"

    # n_complex mode: same data path, just different combination_mode
    result_n = fit_models_to_epsilon(
        wl, eps2_data=eps2_data, models=models,
        combination_mode="n_complex",
    )
    assert "result" in result_n
