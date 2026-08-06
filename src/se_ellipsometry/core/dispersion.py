"""core/dispersion -- analytic optical dispersion models.

Phase 0 stub. Targets:

    Drude, CombinedDispersion            -- see CODE_MAP.md
    possibly_create                      -- see CODE_MAP.md
    build_dispersion                     -- see CODE_MAP.md
    DISPERSION_PRESETS                   -- see CODE_MAP.md

Provenance:
    D:\\xiaorui_macOS\\scripts\\refellips\\SE_DataGenerator_v0.9.py    lines 57-110, 153-161, 234-268
    D:\\xiaorui_macOS\\scripts\\refellips\\SE_GUIFit_v0.9.8.py        lines  88-139

Conventions:
    exp(-i*omega*t) time convention; Im(eps) > 0 means absorption.
    Wavelength input is in nanometers.
"""

from __future__ import annotations


# TODO[Phase 1]: extract from SE_DataGenerator_v0.9.py:57-82 + SE_GUIFit_v0.9.8.py:88-110.
# Reconcile the two Drude classes. SE_GUIFit's __call__(thick, rough, vfsolv) is
# needed for refnx compat -- keep that version, but align parameter names (wp/gamma/einf).
class Drude:  # pragma: no cover - stub
    """Drude free-electron dispersion.

    eps(E) = eps_inf - omega_p^2 / (E^2 + i * gamma * E),   E in eV.
    """

    def __init__(self, wp, gamma, einf=1.0, name: str = "Drude"):
        raise NotImplementedError("Phase 1: extract from legacy scripts")


# TODO[Phase 1]: extract from SE_DataGenerator_v0.9.py:84-110 + SE_GUIFit_v0.9.8.py:112-139.
# Both have the same intent (sum of dispersions). Differences are minor:
#   - GD's complex() makes a defensive copy of wavelength
#   - GF wraps in __call__ for refnx-thick/rough/vfsolv args
# Canonical: GF version (full refnx-compat) + GD's defensive copy.
class CombinedDispersion:  # pragma: no cover - stub
    """Sum of several analytic dispersions."""

    def __init__(self, dispersions, name: str = "Combined"):
        raise NotImplementedError("Phase 1: extract from legacy scripts")


# TODO[Phase 1]: extract from SE_DataGenerator_v0.9.py:153-161 (single canonical version).
def possibly_create(val, name, bounds):  # pragma: no cover - stub
    """Wrap a raw value in a refnx.Parameter with bounds, or pass through if already one."""
    raise NotImplementedError("Phase 1: extract from legacy scripts")


# TODO[Phase 1]: extract from SE_DataGenerator_v0.9.py:234-260 (single canonical version).
# Add kind keyword validation against DISPERSION_PRESETS keys.
def build_dispersion(kind, param_overrides=None):  # pragma: no cover - stub
    """Factory: build a dispersion object from a kind name and optional param overrides."""
    raise NotImplementedError("Phase 1: extract from legacy scripts")


# TODO[Phase 1]: merge SE_DataGenerator_v0.9.py:262-268 + SE_GUIFit_v0.9.8.py DISPERSION_PRESETS.
# Keep one canonical mapping (the larger of the two; they already overlap).
DISPERSION_PRESETS: dict[str, dict[str, tuple[float, float, float]]] = {}  # pragma: no cover

__all__ = [
    "DISPERSION_PRESETS",
    "CombinedDispersion",
    "Drude",
    "build_dispersion",
    "possibly_create",
]
