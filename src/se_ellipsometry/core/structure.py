"""core/structure -- multi-layer stack + global energy/wavelength sync.

Phase 0 stub.

Provenance:
    D:\\xiaorui_macOS\\scripts\\refellips\\SE_DataGenerator_v0.9.py    lines 633-674 (wl<->E sync), 1312-1322 (build_structure)
    D:\\xiaorui_macOS\\scripts\\refellips\\SE_GUIFit_v0.9.8.py        lines 987-1005 (build_structure)

Both build_structure use reversed(self.layers) because refellips expects
[ambient, ..., substrate] top-to-bottom, while our layer list is bottom-up.
That convention MUST stay.

The wavelength <-> energy bidirectional sync lives here (currently inside
SE_DataGenerator as _sync_range_from_energy/wl plus two DoubleVars). It will
become a small standalone helper usable from both the GUI and CLI.
"""

from __future__ import annotations

# ruff: noqa: F821, F822  -- stub: Layer / helper names will land in Phase 2


# TODO[Phase 2]: extract the wl<->E sync from SE_DataGenerator_v0.9.py:633-674.
# The pure (non-Tk) version:
#
#   def energy_to_wavelength(e_min_eV: float, e_max_eV: float) -> tuple[float, float]:
#       """Convert energy range (eV) to wavelength range (nm)."""
#
#   def wavelength_to_energy(wl_min_nm: float, wl_max_nm: float) -> tuple[float, float]:
#       """Convert wavelength range (nm) to energy range (eV)."""
#
# Both with the E/lambda > 0 guard from the current code.


# TODO[Phase 2]: wrap build_structure logic from both files into a clean class.
class Structure:  # pragma: no cover - stub
    """Multi-layer stack.

    Layer order convention (matches legacy code):
        self.layers = [substrate, ..., layer1, ambient]
    i.e. bottom-up. To build a refellips StructureSE, we reverse.

    Attributes
    ----------
    layers : list[Layer]
    wl_min_nm / wl_max_nm : float
        Synced mirrors of energy_min_eV / energy_max_eV.
    energy_min_eV / energy_max_eV : float
    """

    def __init__(self, layers: list):
        raise NotImplementedError("Phase 2: extract build_structure from both legacy scripts")

    @property
    def substrate(self) -> Layer:
        raise NotImplementedError

    @property
    def ambient(self) -> Layer:
        raise NotImplementedError

    def build_for_refellips(self, ema: str | None = None):
        """Return a refellips.StructureSE list [ambient, ..., substrate]."""
        raise NotImplementedError

    def add_layer(self, layer: Layer, index: int | None = None) -> None:
        raise NotImplementedError

    def remove_layer(self, index: int) -> None:
        raise NotImplementedError


__all__ = ["Structure", "energy_to_wavelength", "wavelength_to_energy"]
