"""Tests for the Cauchy-aware thickness-extras trigger in optimizer.fit().

Background
----------
The legacy v0.7/v0.8/v0.9.7 patch added 8 multiplier-thickness extra
starts (0.2x, 0.5x, 0.7x, 1.0x, 1.3x, 1.7x, 2.5x, 5.0x) per thickness
parameter to escape the classical Cauchy-Si (d, A, B) interference
degeneracy. That patch fires unconditionally for every thickness_param,
which wastes ~2.6x of compute on absorbing / band-edge model stacks
(Lorentz / Drude / TaucLorentz / Gauss) where the degeneracy is already
broken by k != 0.

The current ``_needs_thickness_extras(structure)`` helper restricts the
extras to stacks that actually contain a Cauchy / Sellmeier model. These
tests pin that contract so future tweaks don't accidentally re-introduce
the unconditional behavior (and waste cycles on Lorentz fits) or
inadvertently drop the Cauchy cases that need the sweep.

What we test
------------
* Lorentz / Drude / TaucLorentz / Gauss stacks: extras NOT needed.
* Cauchy / Sellmeier stacks: extras needed (any single occurrence fires).
* Mixed (one Cauchy, one Lorentz): extras needed.
* Stacks without any model-source layer (csv / db / mixed-only):
  extras NOT needed (no Cauchy family present).
* Bare substrate (no middle layer) with Cauchy: extras needed.
"""

from __future__ import annotations

import numpy as np
import pytest

from se_ellipsometry.core.layer import (
    DispersionModel,
    layer_air,
    layer_model,
    layer_substrate,
)
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting.optimizer import _needs_thickness_extras


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _sub_with(kind: str, **overrides) -> "Layer":
    sub = layer_substrate(source="model")
    dm = DispersionModel(kind)
    for pname, v in overrides.items():
        if pname in dm.param_dict:
            dm.param_dict[pname].value = v
    sub.dispersion_models = [dm]
    return sub


def _film_with(kind: str, **overrides) -> "Layer":
    """Build a middle (film) layer with the given dispersion kind."""
    dm = DispersionModel(kind)
    for pname, v in overrides.items():
        if pname in dm.param_dict:
            dm.param_dict[pname].value = v
    return layer_model(dm, thickness_ang=200.0, name="film")


# ---------------------------------------------------------------------------
# Lorentz / Drude / TaucLorentz / Gauss: extras NOT needed
# ---------------------------------------------------------------------------


def test_lorentz_only_bare_substrate_no_extras():
    """Pure Lorentz stack -- absorption breaks degeneracy, skip extras."""
    s = Structure([_sub_with("Lorentz"), layer_air()])
    assert _needs_thickness_extras(s) is False


def test_lorentz_film_stack_no_extras():
    """3-layer Lorentz+Lorentz (the bench-3layer case) -- no extras."""
    s = Structure(
        [_sub_with("Lorentz"), _film_with("Lorentz"), layer_air()],
    )
    assert _needs_thickness_extras(s) is False


def test_drude_only_bare_substrate_no_extras():
    """Drude (metals) -- finite conductivity breaks degeneracy, skip."""
    s = Structure([_sub_with("Drude"), layer_air()])
    assert _needs_thickness_extras(s) is False


def test_tauc_lorentz_no_extras():
    """TaucLorentz (band-edge) -- absorption breaks degeneracy, skip."""
    s = Structure([_sub_with("TaucLorentz"), layer_air()])
    assert _needs_thickness_extras(s) is False


def test_gauss_no_extras():
    """Gauss oscillator -- absorption breaks degeneracy, skip."""
    s = Structure([_sub_with("Gauss"), layer_air()])
    assert _needs_thickness_extras(s) is False


def test_mixed_lorentz_plus_drude_no_extras():
    """Any absorbing kind present -> no Cauchy family -> skip extras."""
    s = Structure(
        [_sub_with("Lorentz"), _film_with("Drude"), layer_air()],
    )
    assert _needs_thickness_extras(s) is False


# ---------------------------------------------------------------------------
# Cauchy / Sellmeier: extras needed
# ---------------------------------------------------------------------------


def test_cauchy_only_bare_substrate_needs_extras():
    """Classic Cauchy on substrate -- the degeneracy this patch was for."""
    s = Structure([_sub_with("Cauchy"), layer_air()])
    assert _needs_thickness_extras(s) is True


def test_cauchy_film_stack_needs_extras():
    """3-layer substrate + Cauchy film -- still needs the sweep."""
    s = Structure(
        [_sub_with("Lorentz"), _film_with("Cauchy"), layer_air()],
    )
    assert _needs_thickness_extras(s) is True


def test_sellmeier_film_needs_extras():
    """Sellmeier is in the Cauchy-like family -- extras fire."""
    s = Structure(
        [_sub_with("Lorentz"), _film_with("Sellmeier"), layer_air()],
    )
    assert _needs_thickness_extras(s) is True


def test_cauchy_substrate_with_lorentz_film_needs_extras():
    """One Cauchy anywhere in the stack is enough to fire extras."""
    s = Structure(
        [_sub_with("Cauchy"), _film_with("Lorentz"), layer_air()],
    )
    assert _needs_thickness_extras(s) is True


def test_multi_cauchy_substrate_needs_extras():
    """Stack with two Cauchys on the substrate still fires (just once)."""
    sub = _sub_with("Cauchy")
    dm2 = DispersionModel("Cauchy")
    sub.dispersion_models.append(dm2)
    s = Structure([sub, layer_air()])
    assert _needs_thickness_extras(s) is True


# ---------------------------------------------------------------------------
# Non-model source layers: don't affect the trigger
# ---------------------------------------------------------------------------


def test_csv_substrate_no_extras():
    """CSV substrate has no dispersion_models to inspect -- skip extras."""
    sub = layer_substrate(source="csv")
    sub.csv_path = "x.csv"
    s = Structure([sub, layer_air()])
    assert _needs_thickness_extras(s) is False


def test_db_substrate_no_extras():
    """DB substrate -- same as CSV, no dispersion_models to inspect."""
    sub = layer_substrate(source="db")
    sub.db_shelf = "main"
    sub.db_book = "Si"
    sub.db_page = "Aspnes"
    s = Structure([sub, layer_air()])
    assert _needs_thickness_extras(s) is False


# ---------------------------------------------------------------------------
# Empty / edge cases
# ---------------------------------------------------------------------------


def test_empty_stack_returns_false():
    """No layers -> nothing to scan -> false (no extras fired)."""
    # Structure requires at least 2 layers (substrate + ambient) to
    # build a valid forward model; we don't actually call fit() on it
    # here, just exercise the helper.
    s = Structure([layer_substrate(), layer_air()])
    s.dispersion_models = []  # explicit empty
    assert _needs_thickness_extras(s) is False


def test_structure_with_no_model_layers_returns_false():
    """Stack whose only model-source layer has no dispersion_models -- skip."""
    # Substrate (model source) with empty dispersion_models + air.
    # Valid 2-layer Structure that has zero Cauchy-family dispersion.
    sub = layer_substrate(source="model")
    sub.dispersion_models = []
    s = Structure([sub, layer_air()])
    assert _needs_thickness_extras(s) is False


# ---------------------------------------------------------------------------
# Behavioral coupling: end-to-end fit with extras disabled vs enabled
# ---------------------------------------------------------------------------
#
# These run a real fit() and check the number of starts attempted by
# patching multi_start_least_squares. They guard against accidental
# regressions where extras are always (or never) added.


def _count_starts_via_monkeypatch(monkeypatch):
    """Wrap multi_start_least_squares to capture the size of the start grid."""
    from se_ellipsometry.fitting import optimizer as opt_mod

    captured: dict = {}

    real = opt_mod.multi_start_least_squares

    def spy(residual_fn, x0, bounds, n_starts=5, max_nfev=300,
            extra_starts=None, **kw):
        n_extra = 0 if extra_starts is None else len(extra_starts)
        captured["n_starts"] = n_starts
        captured["n_extra"] = n_extra
        return real(residual_fn, x0, bounds,
                    n_starts=n_starts, max_nfev=max_nfev,
                    extra_starts=extra_starts, **kw)

    monkeypatch.setattr(opt_mod, "multi_start_least_squares", spy)
    return captured


def test_lorentz_fit_runs_n_starts_only_no_extras(monkeypatch):
    """End-to-end: Lorentz-only fit must NOT pass extras to least_squares."""
    from se_ellipsometry.fitting import fit
    from se_ellipsometry.optics.se_forward import generate

    sub = _sub_with("Lorentz")
    film = _film_with("Lorentz")
    s_fit = Structure([sub, film, layer_air()])
    s_true = Structure([_sub_with("Lorentz"), _film_with("Lorentz"),
                        layer_air()])
    wl, psi, delta = generate(s_true, 70.0, (400, 800))
    rng = np.random.default_rng(0)
    psi_meas = psi + rng.normal(scale=0.01, size=psi.shape)
    delta_meas = delta + rng.normal(scale=0.01, size=delta.shape)

    cap = _count_starts_via_monkeypatch(monkeypatch)
    fit(s_fit, wl, psi_meas, delta_meas, 70.0, n_starts=3, max_nfev=30)
    assert cap["n_starts"] == 3
    assert cap["n_extra"] == 0  # the whole point of the fix


def test_cauchy_fit_passes_extras(monkeypatch):
    """End-to-end: Cauchy-bearing fit must pass extras to least_squares."""
    from se_ellipsometry.fitting import fit
    from se_ellipsometry.optics.se_forward import generate

    sub = _sub_with("Cauchy")
    film = _film_with("Cauchy")
    s_fit = Structure([sub, film, layer_air()])
    s_true = Structure(
        [_sub_with("Cauchy"), _film_with("Cauchy"), layer_air()],
    )
    wl, psi, delta = generate(s_true, 70.0, (400, 800))
    rng = np.random.default_rng(1)
    psi_meas = psi + rng.normal(scale=0.01, size=psi.shape)
    delta_meas = delta + rng.normal(scale=0.01, size=delta.shape)

    cap = _count_starts_via_monkeypatch(monkeypatch)
    fit(s_fit, wl, psi_meas, delta_meas, 70.0, n_starts=3, max_nfev=30)
    assert cap["n_starts"] == 3
    # 2 thickness_params (sub has none, film has 1) -> 8 extras.
    # Wait -- sub has thickness_param == None (substrate is semi-infinite),
    # only film contributes thickness, so 8 extras total.
    assert cap["n_extra"] == 8