"""Phase 3 tests -- fitting.batched_residuals + optics.se_forward + fitting.optimizer."""

from __future__ import annotations

import time

import numpy as np
import pytest

from se_ellipsometry.core.dispersion import Lorentz
from se_ellipsometry.core.layer import DispersionModel, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import (
    FAST_SUPPORTED_KINDS,
    FitResult,
    bare_substrate_predict,
    bare_substrate_residuals,
    can_use_batched,
    collect_varying_params,
    fit,
    fit_de,
    multi_start_least_squares,
)
from se_ellipsometry.optics.se_forward import forward_psi_delta, generate

# ---------------------------------------------------------------------------
# can_use_batched
# ---------------------------------------------------------------------------


def _bare_sub(am=5.0, br=0.25, en=2.0):
    sub = layer_substrate(source="model")
    dm = DispersionModel("Lorentz")
    dm.param_dict["Am"].value = am
    dm.param_dict["Br"].value = br
    dm.param_dict["En"].value = en
    sub.dispersion_models = [dm]
    return sub


def test_can_use_batched_bare_substrate():
    s = Structure([_bare_sub(), layer_air()])
    assert can_use_batched(s) is True


def test_can_use_batched_rejects_middle_layer():
    from se_ellipsometry.core.layer import layer_model

    middle = layer_model(Lorentz(Am=2.0, Br=0.5, En=3.0), thickness_ang=200.0)
    s = Structure([_bare_sub(), middle, layer_air()])
    assert can_use_batched(s) is False


def test_can_use_batched_rejects_db_substrate():
    sub = layer_substrate(source="db")
    sub.db_shelf = "main"
    sub.db_book = "Si"
    sub.db_page = "Aspnes"
    s = Structure([sub, layer_air()])
    assert can_use_batched(s) is False


def test_can_use_batched_rejects_csv_substrate():
    sub = layer_substrate(source="csv")
    sub.csv_path = "x.csv"
    s = Structure([sub, layer_air()])
    assert can_use_batched(s) is False


def test_fast_supported_kinds_complete():
    assert "Lorentz" in FAST_SUPPORTED_KINDS
    assert "Cauchy" in FAST_SUPPORTED_KINDS
    assert "Drude" in FAST_SUPPORTED_KINDS


# ---------------------------------------------------------------------------
# bare_substrate_predict
# ---------------------------------------------------------------------------


def test_bare_substrate_predict_matches_refellips():
    """Vectorized 2-medium Fresnel matches refellips ReflectModelSE."""
    from refellips.reflect_modelSE import ReflectModelSE

    sub = _bare_sub(am=5.0, br=0.25, en=2.0)
    s = Structure([sub, layer_air()])

    wl = np.linspace(400, 800, 100)
    psi_fast, delta_fast = bare_substrate_predict(sub, wl, 70.0)

    struct = s.build_for_refellips()
    model = ReflectModelSE(struct)
    inp = np.column_stack([wl, np.full_like(wl, 70.0)])
    psi_ref, delta_ref = model(inp)

    np.testing.assert_allclose(psi_fast, psi_ref, atol=1e-6)
    np.testing.assert_allclose(delta_fast, delta_ref, atol=1e-6)


def test_bare_substrate_predict_with_scalar_aoi():
    """Scalar aoi_deg broadcasts."""
    sub = _bare_sub()
    wl = np.linspace(400, 800, 50)
    psi, delta = bare_substrate_predict(sub, wl, 70.0)
    assert psi.shape == (50,)
    assert delta.shape == (50,)


def test_bare_substrate_speedup():
    """Fast path should be significantly faster than refellips loop."""
    import refellips.reflect_modelSE as refmod  # noqa: F401
    from refellips.reflect_modelSE import ReflectModelSE

    sub = _bare_sub()
    s = Structure([sub, layer_air()])
    wl = np.linspace(400, 800, 200)

    # Warm-up
    _psi_fast, _ = bare_substrate_predict(sub, wl, 70.0)
    struct = s.build_for_refellips()
    model = ReflectModelSE(struct)
    inp = np.column_stack([wl, np.full_like(wl, 70.0)])
    _psi_ref, _ = model(inp)

    # Time fast
    t0 = time.perf_counter()
    for _ in range(10):
        bare_substrate_predict(sub, wl, 70.0)
    t_fast = (time.perf_counter() - t0) / 10

    # Time refellips
    t0 = time.perf_counter()
    for _ in range(10):
        model(inp)
    t_ref = (time.perf_counter() - t0) / 10

    # Fast path should be at least 10x faster (legacy measured ~250x)
    assert t_fast < t_ref / 10, (
        f"Fast path ({t_fast*1000:.2f}ms) not >10x faster than "
        f"refellips ({t_ref*1000:.2f}ms)"
    )


# ---------------------------------------------------------------------------
# bare_substrate_residuals
# ---------------------------------------------------------------------------


def test_bare_substrate_residuals_shape_and_zero_at_truth():
    """Residuals should be 0 (or near it) when params match truth."""
    sub = _bare_sub(am=5.0, br=0.25, en=2.0)
    s = Structure([sub, layer_air()])
    wl = np.linspace(400, 800, 50)
    psi_pred, delta_pred = bare_substrate_predict(sub, wl, 70.0)
    psi_meas = psi_pred  # at truth, residual should be 0
    delta_meas = delta_pred
    var_info = collect_varying_params(s)
    setters = [s_ for _, _, s_ in var_info]
    p = np.array([prm.value for _, prm, _ in var_info])
    res = bare_substrate_residuals(
        p, substrate=sub, wavelength_nm=wl, aoi_deg=70.0,
        psi_meas=psi_meas, delta_meas=delta_meas,
        varying_param_setters=setters,
    )
    np.testing.assert_allclose(res, 0, atol=1e-10)


def test_bare_substrate_residuals_delta_wrap():
    """Delta wrap: a 360-deg offset yields same residuals."""
    sub = _bare_sub(am=5.0, br=0.25, en=2.0)
    s = Structure([sub, layer_air()])
    wl = np.linspace(400, 800, 50)
    psi_pred, delta_pred = bare_substrate_predict(sub, wl, 70.0)
    var_info = collect_varying_params(s)
    setters = [s_ for _, _, s_ in var_info]
    p = np.array([prm.value for _, prm, _ in var_info])
    # Shift delta by 360 -> residuals should match (modulo wrap)
    res_orig = bare_substrate_residuals(
        p, substrate=sub, wavelength_nm=wl, aoi_deg=70.0,
        psi_meas=psi_pred, delta_meas=delta_pred,
        varying_param_setters=setters,
    )
    res_shift = bare_substrate_residuals(
        p, substrate=sub, wavelength_nm=wl, aoi_deg=70.0,
        psi_meas=psi_pred, delta_meas=(delta_pred + 360.0) % 360.0,
        varying_param_setters=setters,
    )
    np.testing.assert_allclose(res_orig, res_shift, atol=1e-10)


# ---------------------------------------------------------------------------
# forward_psi_delta / generate
# ---------------------------------------------------------------------------


def test_forward_psi_delta_fast_path():
    sub = _bare_sub()
    s = Structure([sub, layer_air()])
    wl = np.linspace(400, 800, 100)
    psi, delta = forward_psi_delta(s, wl, 70.0)
    assert psi.shape == (100,)
    assert delta.shape == (100,)


def test_generate_single_aoi():
    sub = _bare_sub()
    s = Structure([sub, layer_air()])
    _wl, psi, _delta = generate(s, 70.0, (400, 800))
    assert psi.ndim == 1
    assert psi.shape == (200,)


def test_generate_multi_aoi_concatenation():
    sub = _bare_sub()
    s = Structure([sub, layer_air()])
    _wl, psi, delta = generate(s, [60.0, 65.0, 70.0, 75.0], (400, 800))
    assert psi.shape == (200, 4)
    assert delta.shape == (200, 4)
    # AOI=70 should match single-AOI at index 2
    _wl2, psi_70, _delta_70 = generate(s, 70.0, (400, 800))
    np.testing.assert_allclose(psi[:, 2], psi_70)


def test_generate_with_explicit_wavelength_array():
    sub = _bare_sub()
    s = Structure([sub, layer_air()])
    wl_explicit = np.linspace(400, 700, 100)
    wl, psi, _delta = generate(s, 70.0, wl_explicit)
    np.testing.assert_array_equal(wl, wl_explicit)
    assert psi.shape == (100,)


# ---------------------------------------------------------------------------
# collect_varying_params
# ---------------------------------------------------------------------------


def test_collect_varying_params_bare_substrate():
    """Bare substrate has dispersion params but no thickness (substrate is semi-inf)."""
    sub = _bare_sub()
    s = Structure([sub, layer_air()])
    var_info = collect_varying_params(s)
    # substrate contributes 4 Lorentz params (Am, Br, En, Einf)
    # ambient contributes 0 (no dispersion)
    assert len(var_info) == 4
    names = [n for n, _, _ in var_info]
    # Name format: '<layer>_<kind>_<osc_idx>_<pname>'; e.g. 'sub_Lorentz_0_Am'.
    # Use 'Am' suffix (last token after '_') so the assertion is robust to
    # both osc_idx present and absent.
    assert any(n.split("_")[-1] == "Am" for n in names)


def test_collect_varying_params_with_middle_layer():
    """Middle layer contributes thickness_param + dispersion params."""
    from se_ellipsometry.core.layer import layer_model

    sub = _bare_sub()
    middle = layer_model(Lorentz(Am=2.0, Br=0.5, En=3.0), thickness_ang=200.0, name="film")
    s = Structure([sub, middle, layer_air()])
    var_info = collect_varying_params(s)
    # sub: 4 Lorentz params; middle: 1 thickness + 4 Lorentz params = 5
    assert len(var_info) == 9


# ---------------------------------------------------------------------------
# multi_start_least_squares
# ---------------------------------------------------------------------------


def test_multi_start_least_squares_runs_and_returns_best():
    """The optimizer helper runs and returns the lowest-cost result."""
    from se_ellipsometry.fitting.optimizer import _b_hi

    sub = _bare_sub(am=5.0, br=0.25, en=2.0)
    s = Structure([sub, layer_air()])
    wl = np.linspace(400, 800, 50)
    psi_pred, delta_pred = bare_substrate_predict(sub, wl, 70.0)
    psi_meas = psi_pred
    delta_meas = delta_pred
    var_info = collect_varying_params(s)

    def residuals(x):
        setters = [s_ for _, _, s_ in var_info]
        return bare_substrate_residuals(
            x, substrate=s.layers[0], wavelength_nm=wl, aoi_deg=70.0,
            psi_meas=psi_meas, delta_meas=delta_meas,
            varying_param_setters=setters,
        )

    lb = np.array([_b_lo(p) for _, p, _ in var_info])
    ub = np.array([_b_hi(p) for _, p, _ in var_info])
    x0 = np.array([p.value for _, p, _ in var_info])

    best, x0_starts, costs, _elapsed = multi_start_least_squares(
        residuals, x0, (lb, ub), n_starts=3,
    )
    assert best is not None
    assert best.cost < 1e-10  # residual at truth should be ~0
    assert x0_starts.shape[0] >= 3
    assert len(costs) == x0_starts.shape[0]


def _b_lo(p):
    b = p.bounds
    return b.lb if hasattr(b, "lb") else b[0]


def _b_hi(p):
    b = p.bounds
    return b.ub if hasattr(b, "ub") else b[1]


# ---------------------------------------------------------------------------
# fit() end-to-end
# ---------------------------------------------------------------------------


def test_fit_recovers_truth_bare_substrate():
    """fit() recovers Lorentz parameters from noisy synthetic data."""
    Am_true, Br_true, En_true, Einf_true = 8.0, 0.4, 2.5, 1.5
    sub_true = _bare_sub(am=Am_true, br=Br_true, en=En_true)
    sub_true.dispersion_models[0].param_dict["Einf"].value = Einf_true
    s_true = Structure([sub_true, layer_air()])
    wl, psi, delta = generate(s_true, 70.0, (400, 800))
    rng = np.random.default_rng(42)
    psi_meas = psi + rng.normal(scale=0.01, size=psi.shape)
    delta_meas = delta + rng.normal(scale=0.01, size=delta.shape)

    sub_fit = _bare_sub(am=4.0, br=0.2, en=2.0)
    sub_fit.dispersion_models[0].param_dict["Einf"].value = 1.0
    s_fit = Structure([sub_fit, layer_air()])

    result = fit(s_fit, wl, psi_meas, delta_meas, n_starts=3, max_nfev=200)
    assert isinstance(result, FitResult)
    assert result.rmse_psi < 0.05
    assert result.rmse_delta < 0.05
    vals = {p["name"].split("_")[-1]: p["value"] for p in result.param_info}
    # Recovery within 10% (multi-start with n=3 should converge nicely)
    assert abs(vals["Am"] - Am_true) / Am_true < 0.10
    assert abs(vals["Br"] - Br_true) / Br_true < 0.10
    assert abs(vals["En"] - En_true) / En_true < 0.05


def test_fit_returns_FitResult_with_correct_fields():
    """FitResult has all the expected fields populated."""
    sub_true = _bare_sub()
    s_true = Structure([sub_true, layer_air()])
    wl, psi, delta = generate(s_true, 70.0, (400, 700))
    psi_meas = psi + 0.01 * np.random.default_rng(0).normal(size=psi.shape)
    delta_meas = delta + 0.01 * np.random.default_rng(1).normal(size=delta.shape)

    sub_fit = _bare_sub()
    s_fit = Structure([sub_fit, layer_air()])
    result = fit(s_fit, wl, psi_meas, delta_meas, n_starts=1)
    assert result.n_data == 2 * len(wl)
    assert result.n_vary >= 4  # at least Am/Br/En/Einf
    assert result.dof == result.n_data - result.n_vary
    assert result.status in (1, 2, 3, 4)  # scipy success codes
    assert result.verdict in ("GOOD", "OK", "WARN")
    assert hasattr(result, "summary")


def test_fit_no_varying_params_raises():
    """Fit with zero varying parameters should raise."""
    # Bare substrate with all vary=False
    sub = _bare_sub()
    for p in sub.dispersion_models[0].param_dict.values():
        p.vary = False
    s = Structure([sub, layer_air()])
    wl = np.linspace(400, 700, 20)
    psi = np.linspace(40, 30, 20)
    delta = np.linspace(180, 100, 20)
    with pytest.raises(ValueError, match="No varying parameters"):
        fit(s, wl, psi, delta)


# ---------------------------------------------------------------------------
# fit_de (smoke test)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_fit_de_runs_and_converges():
    """DE global search converges on bare-substrate Lorentz data."""
    Am_true, Br_true, En_true = 6.0, 0.3, 2.2
    sub_true = _bare_sub(am=Am_true, br=Br_true, en=En_true)
    s_true = Structure([sub_true, layer_air()])
    wl, psi, delta = generate(s_true, 70.0, (400, 700))
    rng = np.random.default_rng(7)
    psi_meas = psi + rng.normal(scale=0.01, size=psi.shape)
    delta_meas = delta + rng.normal(scale=0.01, size=delta.shape)

    sub_fit = _bare_sub()
    s_fit = Structure([sub_fit, layer_air()])
    result = fit_de(s_fit, wl, psi_meas, delta_meas, maxiter=20, popsize=5)
    assert isinstance(result, FitResult)
    # DE may not converge fully in 20 iter but should give some fit
    assert result.rmse_psi < 1.0
    assert result.rmse_delta < 1.0
