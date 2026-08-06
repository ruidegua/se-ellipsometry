"""core/dispersion -- analytic optical dispersion models.

Phase 1: extracted from the legacy scripts.

Conventions:
    exp(-i*omega*t) time convention; Im(eps) > 0 means absorption.
    Wavelength input is in nanometers.

Provenance:
    Drude, CombinedDispersion, possibly_create, DISPERSION_PRESETS
        D:\\xiaorui_macOS\\scripts\\refellips\\SE_GUIFit_v0.9.8.py        lines  88-139,  339-440
        D:\\xiaorui_macOS\\scripts\\refellips\\SE_DataGenerator_v0.9.py   lines  57-161, 218-258

Reconciliation choices (see CHANGELOG Phase 1):
    Drude: use SE_GUIFit's refnx-compatible signature
        (__call__(thick, rough, vfsolv) wraps in SlabSE).
    CombinedDispersion: use SE_GUIFit's signature + SE_DataGenerator's
        per-sub-dispersion defensive copy of wavelength
        (SE_GUIFit only copies once at top; copying per-sub is more robust
        when child dispersions mutate the array -- refellips.Sellmeier does
        wav *= 1e-3 in-place).
    DISPERSION_PRESETS: merged values; use SE_GUIFit's tighter center values
        and the union of bounds (larger of the two).
"""

from __future__ import annotations

import numpy as np

# Re-export from refellips so callers have a single import path.
from refellips.dispersion import (
    RI,
    Cauchy,
    Gauss,
    Lorentz,
    Sellmeier,
    TaucLorentz,
    load_material,
)
from refellips.structureSE import ScattererSE, SlabSE
from refnx.analysis import Parameter

# ---------------------------------------------------------------------------
# Custom dispersion: Drude + CombinedDispersion
# ---------------------------------------------------------------------------


class Drude(ScattererSE):
    """Drude free-electron dispersion.

    eps(E) = eps_inf - omega_p^2 / (E^2 + i * Gamma * E),   E in eV.

    Parameters
    ----------
    wp, gamma, einf : float or Parameter
        Plasma frequency (eV), scattering rate (eV), high-frequency
        dielectric constant. Each may be a raw float or a
        refnx.analysis.Parameter (so the optimizer can fit them).
    name : str

    Provenance:
        SE_GUIFit_v0.9.8.py:88-110 (canonical -- has __call__ for refnx SlabSE compat).
        SE_DataGenerator_v0.9.py:57-82 (uses Parameters() object; same physics).
    """

    def __init__(self, wp, gamma, einf=1.0, name: str = "Drude"):
        super().__init__(name=name)
        self.wp = wp
        self.gamma = gamma
        self.einf = einf

    @property
    def parameters(self):
        return [self.wp, self.gamma, self.einf]

    def complex(self, wavelength):
        wl = np.asarray(wavelength, dtype=float)
        # E in eV. refellips' nm_eV_conversion is 1240/wl.
        E = 1240.0 / wl
        eps = self.einf.value - (self.wp.value**2) / (
            E**2 + 1j * self.gamma.value * E
        )
        # Robust n, k extraction. n, k >= 0 by construction;
        # sign(Im eps) preserves the exp(-iwt) convention
        # (k >= 0 in passive media). np.maximum guards against negative
        # arguments under sqrt from numerical noise.
        n = np.sqrt(np.maximum((eps.real + np.abs(eps)) / 2, 0.0))
        k = np.sign(eps.imag) * np.sqrt(np.maximum((np.abs(eps) - eps.real) / 2, 0.0))
        return n + 1j * k

    def __call__(self, thick=0, rough=0, vfsolv=0):
        """refnx-compatible: wrap as SlabSE for use in a Structure."""
        return SlabSE(thick, self, rough, name=self.name, vfsolv=vfsolv)


class CombinedDispersion(ScattererSE):
    """Sum of several analytic dispersions.

    Each sub-dispersion's complex(wl) returns n + i*k; we sum as complex
    numbers (the real and imaginary parts separately).

    NB: refellips.Sellmeier.complex() does in-place `wav *= 1e-3`, mutating
    the input array. To protect the caller AND subsequent sub-dispersion
    calls (which might also mutate), we make a defensive copy per sub-call
    (SE_DataGenerator v0.2 patch).

    Provenance:
        SE_GUIFit_v0.9.8.py:112-139 (canonical -- has __call__ for SlabSE).
        SE_DataGenerator_v0.9.py:84-110 (per-sub defensive copy).
    """

    def __init__(self, dispersions, name: str = "Combined"):
        super().__init__(name=name)
        self.dispersions = list(dispersions)

    def complex(self, wavelength):
        total = None
        for d in self.dispersions:
            # Per-sub defensive copy: protects against refellips.Sellmeier's
            # in-place `wav *= 1e-3` mutation.
            wl = np.array(wavelength, dtype=float, copy=True)
            v = d.complex(wl)
            total = v if total is None else total + v
        return total

    @property
    def parameters(self):
        """Flatten the sub-dispersions' parameters into a flat list.

        refellips's built-in dispersions (Cauchy, Sellmeier, Lorentz, ...)
        return a refnx.analysis.parameter.Parameters object whose ``.data``
        attribute is a list of mixed Parameter / nested-Parameters items.
        Our Drude returns a plain list. We walk both, recursively flattening
        nested Parameters containers to a flat list of Parameter.
        """
        out = []
        for d in self.dispersions:
            out.extend(_flatten_parameters(d.parameters))
        return out


def _flatten_parameters(p) -> list[Parameter]:
    """Recursively flatten a Parameter / Parameters / list into Parameter list."""
    out = []
    # refnx Parameters container: has .data attribute (list)
    if hasattr(p, "data") and not isinstance(p, Parameter):
        for item in p.data:
            out.extend(_flatten_parameters(item))
        return out
    # plain list/tuple
    if isinstance(p, (list, tuple)):
        for item in p:
            out.extend(_flatten_parameters(item))
        return out
    # leaf Parameter
    if isinstance(p, Parameter):
        return [p]
    # unknown -- skip
    return []

    def __call__(self, thick=0, rough=0, vfsolv=0):
        """refnx-compatible: wrap as SlabSE for use in a Structure."""
        return SlabSE(thick, self, rough, name=self.name, vfsolv=vfsolv)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def possibly_create(val, name: str, bounds: tuple[float, float]) -> Parameter:
    """Wrap a raw value in a refnx.Parameter with bounds; pass through if already one.

    Provenance: SE_DataGenerator_v0.9.py:153-161.
    """
    if isinstance(val, Parameter):
        return val
    return Parameter(val, name=name, bounds=bounds)


def build_dispersion(kind: str, param_overrides: dict | None = None):
    """Construct a refellips dispersion instance.

    Parameters
    ----------
    kind : {'Cauchy', 'Sellmeier', 'Lorentz', 'Gauss', 'TaucLorentz', 'Drude'}
    param_overrides : dict, optional
        {pname: (value, vary)} -- overrides the preset.

    Provenance: SE_DataGenerator_v0.9.py:234-260 (canonical).
    """
    preset = DISPERSION_PRESETS[kind]
    params: dict[str, Parameter] = {}
    for pname, (val, bounds) in preset.items():
        if param_overrides and pname in param_overrides:
            v, _vary = param_overrides[pname]  # _vary: caller signals vary intent; we force True below
            params[pname] = Parameter(v, name=pname, bounds=bounds)
        else:
            params[pname] = Parameter(val, name=pname, bounds=bounds)
        params[pname].vary = True  # default; callers can flip after

    if kind == "Cauchy":
        return Cauchy(**params)
    if kind == "Sellmeier":
        return Sellmeier(**params)
    if kind == "Lorentz":
        return Lorentz(**params)
    if kind == "Gauss":
        return Gauss(**params)
    if kind == "TaucLorentz":
        return TaucLorentz(**params)
    if kind == "Drude":
        return Drude(wp=params["wp"], gamma=params["gamma"], einf=params["einf"])
    raise ValueError(f"Unknown dispersion kind: {kind}")


def default_params_for(kind: str) -> dict[str, tuple[float, bool]]:
    """Return {pname: (default_value, vary=True)} for a dispersion kind."""
    return {pname: (val, True) for pname, (val, _) in DISPERSION_PRESETS[kind].items()}


# ---------------------------------------------------------------------------
# DISPERSION_PRESETS  --  merged from SE_DataGenerator + SE_GUIFit
# ---------------------------------------------------------------------------

# Merge rule:
#   - center values: take SE_GUIFit's tighter defaults (more physically typical)
#   - bounds: take the union (lo = min, hi = max of the two)
# Rationale: bounds being too tight cuts off valid fits; bounds being too
# loose lets the optimizer wander. Union of the two captures the union of
# cases each script was used for.

DISPERSION_PRESETS: dict[str, dict[str, tuple[float, tuple[float, float]]]] = {
    "Cauchy": {
        "A": (1.4573, (1.0, 3.0)),  # GF center; GD ub 3.0, GF ub 2.0 -> union 3.0
        "B": (2.4e-3, (-0.5, 0.5)),  # GF tighter
        "C": (9.8e-5, (-0.1, 0.1)),  # GF tighter
    },
    "Sellmeier": {
        "Am": (1.0, (0.0, 100.0)),  # GF ub 100.0 wider
        "En": (0.1, (0.01, 5.0)),  # GF lb 0.01 tighter
        "P": (0.1, (0.0, 5.0)),  # GF default 0.1 (physical); both bounds same
        "Einf": (1.0, (0.5, 10.0)),
    },
    "Lorentz": {
        "Am": (5.0, (0.0, 200.0)),
        "Br": (0.25, (0.001, 5.0)),
        "En": (2.0, (0.1, 10.0)),
        "Einf": (1.0, (0.5, 10.0)),
    },
    "Gauss": {
        "Am": (5.0, (0.0, 200.0)),
        "Br": (0.25, (0.001, 5.0)),
        "En": (2.0, (0.1, 10.0)),
        "Einf": (1.0, (0.5, 10.0)),
    },
    "TaucLorentz": {
        "Am": (100.0, (1.0, 500.0)),
        "C": (1.0, (0.01, 10.0)),
        "En": (3.0, (1.0, 20.0)),
        "Eg": (1.5, (0.1, 10.0)),
        "Einf": (1.0, (0.5, 10.0)),
    },
    "Drude": {
        "wp": (9.0, (0.1, 30.0)),
        "gamma": (0.1, (0.001, 5.0)),
        "einf": (1.0, (0.5, 20.0)),  # GD ub 20.0 wider than GF's 10.0
    },
}

DISPERSION_KINDS: list[str] = list(DISPERSION_PRESETS.keys())


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Quick smoke: build a Lorentz at default values, evaluate at 500 nm
    lor = build_dispersion("Lorentz")
    nk = lor.complex(500.0)
    print(f"Lorentz @ 500nm (default Am=5, Br=0.25, En=2, Einf=1): n+k*i = {nk}")
    assert nk.imag >= 0  # exp(-iwt) convention: k >= 0 in passive

    # Build a Drude + Lorentz combined (sum)
    drude = build_dispersion("Drude")
    combined = CombinedDispersion([drude, lor], name="Drude+Lorentz")
    nk2 = combined.complex(np.array([400.0, 500.0, 600.0]))
    print(f"Combined @ 400/500/600 nm: {nk2}")

    # Verify parameter collection
    n_params = len(combined.parameters)
    print(f"Combined has {n_params} parameters (expected 7 = 3 Drude + 4 Lorentz)")
    assert n_params == 7

    # Test possibly_create
    raw_p = possibly_create(1.5, "A", (1.0, 2.0))
    print(f"possibly_create(1.5, 'A', (1, 2)) -> {raw_p!r}")
    assert isinstance(raw_p, Parameter)
    print("dispersion self-test PASS")


__all__ = [
    "DISPERSION_KINDS",
    "DISPERSION_PRESETS",
    "RI",
    "Cauchy",
    "CombinedDispersion",
    "Drude",
    "Gauss",
    "Lorentz",
    "Sellmeier",
    "TaucLorentz",
    "build_dispersion",
    "default_params_for",
    "load_material",
    "possibly_create",
]
