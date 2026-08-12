"""optics/se_forward -- forward Psi/Delta synthesis.

Phase 3: extracted from the legacy scripts.

Provenance:
    generate(stack, aoi, wl_nm)        <- SE_DataGenerator_v0.9.py:1324-1408 (SEDataGenerator.generate)
                                         + SE_GUIFit_v0.9.8.py:1007-1024 (EllipsFitterGUI.predict)
    fast-path dispatch                 <- SE_GUIFit_v0.9.8.py:1018-1020

Behavior:
    For "simple" stacks (bare substrate + analytic dispersion, no EMA, no CSV,
    no DB, no middle film), uses the vectorized bare-substrate Fresnel path
    (see fitting.batched_residuals). For everything else, falls back to
    refellips.ReflectModelSE.model(). The fast path is ~250x faster on
    Lorentz-substrate 200-point spectra.

Delta convention: refellips (Delta_Psi_TMM).
"""

from __future__ import annotations

import numpy as np

from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting.batched_residuals import (
    bare_film_db_predict,
    bare_film_predict,
    bare_film_stack_predict,
    bare_substrate_predict,
    can_use_batched,
    can_use_batched_db_film,
    can_use_batched_film,
    can_use_batched_stack,
)

__all__ = ["forward_psi_delta", "generate"]


def forward_psi_delta(
    structure: Structure,
    wavelength_nm: np.ndarray,
    aoi_deg: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-model Psi/Delta for a Structure at the given wavelengths.

    Returns
    -------
    psi_deg, delta_deg : ndarray, ndarray
        Same shape as wavelength_nm.
    """
    if can_use_batched(structure):
        sub = structure.layers[0]  # SE_GUIFit convention: substrate first
        return bare_substrate_predict(sub, wavelength_nm, aoi_deg)
    if can_use_batched_film(structure):
        sub = structure.layers[0]
        film = structure.layers[1]
        return bare_film_predict(sub, film, wavelength_nm, aoi_deg)
    if can_use_batched_db_film(structure):
        sub = structure.layers[0]
        film = structure.layers[1]
        return bare_film_db_predict(sub, film, wavelength_nm, aoi_deg)
    if can_use_batched_stack(structure):
        sub = structure.layers[0]
        films = structure.layers[1:-1]
        return bare_film_stack_predict(sub, films, wavelength_nm, aoi_deg)
    # Fallback: build full refellips structure and use ReflectModelSE
    from refellips.reflect_modelSE import ReflectModelSE

    wl = np.asarray(wavelength_nm, dtype=float)
    aoi_arr = np.broadcast_to(np.asarray(aoi_deg, dtype=float), wl.shape).copy()
    struct = structure.build_for_refellips()
    model = ReflectModelSE(struct)
    inp = np.column_stack([wl, aoi_arr])
    psi, delta = model(inp)
    return np.asarray(psi, dtype=float), np.asarray(delta, dtype=float)


def generate(
    structure: Structure,
    aoi: float | list[float] | np.ndarray,
    wl_nm: np.ndarray | tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize Psi/Delta spectra for a structure at one or more AOIs.

    Parameters
    ----------
    structure : Structure
        Multi-layer stack.
    aoi : float | list[float] | ndarray
        One or more angles of incidence (degrees). For a list/ndarray, the
        returned psi/delta are concatenated in AOI-major order (per the
        SE_DataGenerator convention: `for aoi in aois: for wl in wl:`).
    wl_nm : ndarray | (min, max) tuple
        Wavelength grid. If tuple, generates 200 evenly-spaced points.

    Returns
    -------
    wavelength_nm : ndarray, shape (N,)
    psi : ndarray, shape (N, A) or (N,)
    delta : ndarray, shape (N, A) or (N,)
    """
    if isinstance(wl_nm, tuple):
        wl_nm = np.linspace(wl_nm[0], wl_nm[1], 200)
    wl = np.asarray(wl_nm, dtype=float)
    aois = np.atleast_1d(np.asarray(aoi, dtype=float))

    psi_all = []
    delta_all = []
    for a in aois:
        psi, delta = forward_psi_delta(structure, wl, a)
        psi_all.append(np.asarray(psi, dtype=float))
        delta_all.append(np.asarray(delta, dtype=float))

    psi_arr = np.column_stack(psi_all) if len(aois) > 1 else psi_all[0]
    delta_arr = np.column_stack(delta_all) if len(aois) > 1 else delta_all[0]
    return wl, psi_arr, delta_arr


__all__ = ["forward_psi_delta", "generate"]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from refellips.reflect_modelSE import ReflectModelSE

    from se_ellipsometry.core.dispersion import Lorentz
    from se_ellipsometry.core.layer import layer_air, layer_substrate

    # 1. Bare substrate forward (fast path)
    sub = layer_substrate(source="model")
    sub.dispersion_models = [
        type("DM", (), {
            "kind": "Lorentz",
            "build": lambda self: Lorentz(Am=5.0, Br=0.25, En=2.0, Einf=1.0),
            "varying_parameters": lambda self: [],
            "all_parameters": lambda self: [],
        })()
    ]
    air = layer_air()
    s = Structure([sub, air])
    assert can_use_batched(s)

    wl, psi, delta = generate(s, 70.0, (400, 800))
    assert psi.shape == (200,)
    assert delta.shape == (200,)
    assert np.all(np.isfinite(psi))
    assert np.all(np.isfinite(delta))

    # 2. Multi-AOI
    wl, psi, delta = generate(s, [60.0, 65.0, 70.0], (400, 800))
    assert psi.shape == (200, 3)
    assert delta.shape == (200, 3)
    # AOI=70 should match the single-AOI result above
    _wl2, psi_70, _delta_70 = generate(s, 70.0, (400, 800))
    np.testing.assert_allclose(psi[:, 2], psi_70)

    # 3. Match refellips for fast-path bare-substrate
    struct_ref = s.build_for_refellips()
    model = ReflectModelSE(struct_ref)
    inp = np.column_stack([wl, np.full_like(wl, 70.0)])
    psi_ref, delta_ref = model(inp)
    # Compare to single-AOI generate (which returns 1-D arrays)
    np.testing.assert_allclose(psi_70, psi_ref, atol=1e-6)
    np.testing.assert_allclose(delta_70 := generate(s, 70.0, (400, 800))[2], delta_ref, atol=1e-6)

    # 4. Multi-layer forces refellips fallback
    from se_ellipsometry.core.layer import layer_model
    middle = layer_model(Lorentz(Am=2.0, Br=0.5, En=3.0), thickness_ang=200.0, name="film")
    s_multi = Structure([sub, middle, air])
    assert not can_use_batched(s_multi)
    wl_m, psi_m, delta_m = generate(s_multi, 70.0, (400, 800))
    assert psi_m.shape == (200,)

    print("se_forward self-test PASS")
