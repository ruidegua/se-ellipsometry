"""Regression tests for the multi-film fast-path layer order.

Bug (2026-12-26): bare_film_stack_predict() treated films[0] as the film
adjacent to the ambient, while the structure layer order puts the first
middle film directly ON the substrate.  Every stack with >= 2 middle films was
therefore evaluated in the wrong order: up to ~9.5 deg error in Psi and
~21 deg in Delta against the refellips transfer-matrix reference.
"""

from __future__ import annotations

import numpy as np

from se_ellipsometry.core.layer import DispersionModel, Layer, layer_air, layer_substrate
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting.batched_residuals import (
    bare_film_stack_predict,
    can_use_batched_stack,
)
from se_ellipsometry.optics.se_forward import generate


def _model_layer(kind, params, name, substrate=False, thickness=None):
    lay = layer_substrate(source="model", name=name) if substrate else Layer(
        name=name, source="model"
    )
    dm = DispersionModel(kind)
    for pname, val in params.items():
        dm.param_dict[pname].value = val
    lay.dispersion_models = [dm]
    if thickness is not None:
        lay.thickness_param.value = thickness
        lay.thickness = thickness
    return lay


def _refellips_reference(stack, wl, aoi):
    """Psi/Delta from the refellips transfer-matrix model (independent path)."""
    from refellips.reflect_modelSE import ReflectModelSE

    model = ReflectModelSE(stack.build_for_refellips())
    inp = np.column_stack([wl, np.full_like(wl, aoi)])
    psi, delta = model(inp)
    return np.asarray(psi), np.asarray(delta)


def _two_film_stack():
    sub = _model_layer("Lorentz", {"Am": 4.0, "Br": 0.35, "En": 2.5, "Einf": 2.0},
                       "sub", substrate=True)
    f1 = _model_layer("Cauchy", {"A": 1.46, "B": 0.0, "C": 0.0}, "SiO2", thickness=200.0)
    f2 = _model_layer("Cauchy", {"A": 2.10, "B": 0.0, "C": 0.0}, "TiO2", thickness=80.0)
    return Structure([sub, f1, f2, layer_air()])


def test_multifilm_fast_path_matches_refellips():
    """Two middle films: the fast path must agree with the TMM reference."""
    wl = np.linspace(400.0, 800.0, 41)
    stack = _two_film_stack()
    assert can_use_batched_stack(stack) is True

    psi_ref, delta_ref = _refellips_reference(stack, wl, 70.0)
    psi_fast, delta_fast = bare_film_stack_predict(
        stack.layers[0], stack.layers[1:-1], wl, 70.0
    )
    assert np.max(np.abs(psi_fast - psi_ref)) < 1e-6
    assert np.max(np.abs(delta_fast - delta_ref)) < 1e-6


def test_multifilm_generate_matches_refellips():
    """generate() on a two-film stack must match the TMM reference."""
    wl = np.linspace(400.0, 800.0, 41)
    stack = _two_film_stack()
    psi_ref, delta_ref = _refellips_reference(stack, wl, 70.0)
    _, psi, delta = generate(stack, 70.0, wl)
    assert np.max(np.abs(psi - psi_ref)) < 1e-6
    assert np.max(np.abs(delta - delta_ref)) < 1e-6


def test_multifilm_order_matters():
    """Swapping the two films must change the spectrum (guards a no-op order)."""
    wl = np.linspace(400.0, 800.0, 21)
    stack = _two_film_stack()
    _, psi_a, _ = generate(stack, 70.0, wl)
    swapped = Structure(
        [stack.layers[0], stack.layers[2], stack.layers[1], layer_air()]
    )
    _, psi_b, _ = generate(swapped, 70.0, wl)
    assert np.max(np.abs(psi_a - psi_b)) > 0.1


def test_multifilm_fit_recovers_thicknesses():
    """A two-film fit must recover both film thicknesses."""
    from se_ellipsometry.fitting.optimizer import fit

    wl = np.linspace(400.0, 800.0, 60)
    sub = _model_layer("Lorentz", {"Am": 4.0, "Br": 0.35, "En": 2.5, "Einf": 2.0},
                       "sub", substrate=True)
    f1 = _model_layer("Cauchy", {"A": 1.46, "B": 0.0, "C": 0.0}, "SiO2", thickness=200.0)
    f2 = _model_layer("Cauchy", {"A": 2.10, "B": 0.0, "C": 0.0}, "TiO2", thickness=80.0)
    _, psi, delta = generate(Structure([sub, f1, f2, layer_air()]), 70.0, wl)

    sub_fit = _model_layer("Lorentz", {"Am": 4.0, "Br": 0.35, "En": 2.5, "Einf": 2.0},
                           "sub", substrate=True)
    f1_fit = _model_layer("Cauchy", {"A": 1.46, "B": 0.0, "C": 0.0}, "SiO2", thickness=150.0)
    f2_fit = _model_layer("Cauchy", {"A": 2.10, "B": 0.0, "C": 0.0}, "TiO2", thickness=50.0)
    result = fit(
        Structure([sub_fit, f1_fit, f2_fit, layer_air()]),
        wl, psi, delta, aoi_deg=70.0, n_starts=3, max_nfev=300,
    )
    assert abs(f1_fit.thickness_param.value - 200.0) < 5.0
    assert abs(f2_fit.thickness_param.value - 80.0) < 5.0
    assert result.rmse_psi < 0.1
