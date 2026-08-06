"""core/structure -- multi-layer stack + global energy/wavelength sync.

Phase 2: extracted from the legacy scripts.

Provenance:
    D:\\xiaorui_macOS\\scripts\\refellips\\SE_DataGenerator_v0.9.py    lines 633-674 (wl<->E sync), 1312-1322 (build_structure)
    D:\\xiaorui_macOS\\scripts\\refellips\\SE_GUIFit_v0.9.8.py        lines 987-1005 (build_structure)

Both build_structure use reversed(self.layers) because refellips expects
[ambient, ..., substrate] top-to-bottom, while our layer list is bottom-up.
That convention MUST stay.

The wavelength <-> energy bidirectional sync lives here. Previously it
was a Tk-coupled piece of state inside SE_DataGenerator; here it is
two pure functions (energy_to_wavelength, wavelength_to_energy) plus a
small `Range` dataclass that the GUI can drive via trace callbacks.

Note: SE_DataGenerator's build_structure also sets `structure.ema = self.structure_ema`
(the global EMA method). refellips.MixedSlabSE actually doesn't use that
attribute -- the EMA method is inferred from the parent layer's
dispersion mix at MixedSlabSE construction. So we don't propagate it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from refellips.structureSE import SlabSE, StructureSE

from se_ellipsometry.core.ema import build_mixed_slab
from se_ellipsometry.core.layer import Layer

# Re-export for backward compat with anything that imports StructureSE
__all__ = [
    "Range",
    "Structure",
    "energy_to_wavelength",
    "wavelength_to_energy",
]


def energy_to_wavelength(e_min_eV: float, e_max_eV: float) -> tuple[float, float]:
    """Convert energy range (eV) to wavelength range (nm).

    λ(nm) = 1240 / E(eV). E_min ↔ λ_max, E_max ↔ λ_min (anti-correlated).

    Returns (wl_min_nm, wl_max_nm).
    """
    if e_min_eV <= 0 or e_max_eV <= 0:
        raise ValueError(f"Energies must be > 0; got [{e_min_eV}, {e_max_eV}]")
    if e_min_eV >= e_max_eV:
        raise ValueError(f"e_min must be < e_max; got [{e_min_eV}, {e_max_eV}]")
    wl_max = 1240.0 / e_min_eV
    wl_min = 1240.0 / e_max_eV
    return wl_min, wl_max


def wavelength_to_energy(wl_min_nm: float, wl_max_nm: float) -> tuple[float, float]:
    """Convert wavelength range (nm) to energy range (eV).

    E(eV) = 1240 / λ(nm). λ_min ↔ E_max, λ_max ↔ E_min (anti-correlated).

    Returns (e_min_eV, e_max_eV).
    """
    if wl_min_nm <= 0 or wl_max_nm <= 0:
        raise ValueError(f"Wavelengths must be > 0; got [{wl_min_nm}, {wl_max_nm}]")
    if wl_min_nm >= wl_max_nm:
        raise ValueError(f"wl_min must be < wl_max; got [{wl_min_nm}, {wl_max_nm}]")
    e_max = 1240.0 / wl_min_nm
    e_min = 1240.0 / wl_max_nm
    return e_min, e_max


@dataclass
class Range:
    """Synchronised wavelength <-> energy range.

    The two sides are kept in sync via the `sync_from_*` methods. The GUI
    binds its Entry widgets' trace callbacks to these; only one side should
    be mutated at a time (use `lock` for the duration of a sync).
    """

    wl_min_nm: float = 248.0
    wl_max_nm: float = 1240.0
    locked: bool = False  # set True during sync to prevent recursion

    @property
    def e_min_eV(self) -> float:
        return 1240.0 / self.wl_max_nm

    @property
    def e_max_eV(self) -> float:
        return 1240.0 / self.wl_min_nm

    def sync_from_wl(self, wl_min: float, wl_max: float) -> None:
        """User changed wavelength -> mirror to energy."""
        if self.locked:
            return
        if wl_min <= 0 or wl_max <= 0 or wl_min >= wl_max:
            return
        self.locked = True
        try:
            self.wl_min_nm = wl_min
            self.wl_max_nm = wl_max
        finally:
            self.locked = False

    def sync_from_energy(self, e_min: float, e_max: float) -> None:
        """User changed energy -> mirror to wavelength."""
        if self.locked:
            return
        if e_min <= 0 or e_max <= 0 or e_min >= e_max:
            return
        self.locked = True
        try:
            wl_max = 1240.0 / e_min
            wl_min = 1240.0 / e_max
            self.wl_min_nm = wl_min
            self.wl_max_nm = wl_max
        finally:
            self.locked = False

    def wl_grid(self, n_points: int) -> np.ndarray:
        """Linear wavelength grid across the current range."""
        return np.linspace(self.wl_min_nm, self.wl_max_nm, n_points)

    def energy_grid(self, n_points: int) -> np.ndarray:
        """Linear energy grid across the current range."""
        return np.linspace(self.e_min_eV, self.e_max_eV, n_points)


class Structure:
    """Multi-layer stack.

    Layer order convention (matches legacy code):
        self.layers = [substrate, ..., layer1, ambient]
    i.e. bottom-up. To build a refellips StructureSE, we reverse.

    Parameters
    ----------
    layers : list[Layer]
        Must contain exactly one `is_substrate=True` and one
        `is_ambient=True`; arbitrary many middle layers between them.
    """

    def __init__(self, layers: list[Layer] | None = None):
        self.layers: list[Layer] = list(layers) if layers is not None else []
        # sanity: count substrate / ambient
        n_sub = sum(1 for L in self.layers if L.is_substrate)
        n_amb = sum(1 for L in self.layers if L.is_ambient)
        if n_sub == 0:
            raise ValueError("Structure needs exactly one is_substrate=True layer")
        if n_amb == 0:
            raise ValueError("Structure needs exactly one is_ambient=True layer")
        if n_sub > 1:
            raise ValueError(f"Structure has {n_sub} substrate layers; need exactly 1")
        if n_amb > 1:
            raise ValueError(f"Structure has {n_amb} ambient layers; need exactly 1")

    # ----- Layer accessors -----
    @property
    def substrate(self) -> Layer:
        return next(L for L in self.layers if L.is_substrate)

    @property
    def ambient(self) -> Layer:
        return next(L for L in self.layers if L.is_ambient)

    @property
    def middle_layers(self) -> list[Layer]:
        return [L for L in self.layers if not L.is_substrate and not L.is_ambient]

    # ----- Mutation -----
    def add_layer(self, layer: Layer, index: int | None = None) -> None:
        """Insert a layer.

        index = None -> insert just before ambient (top-most middle).
        index = 0   -> insert just after substrate (bottom-most middle).
        Other indices count from the start of `self.layers`.
        """
        idx = len(self.layers) - 1 if index is None else max(0, min(index, len(self.layers)))
        self.layers.insert(idx, layer)

    def remove_layer(self, index: int) -> Layer:
        if not (0 <= index < len(self.layers)):
            raise IndexError(f"index {index} out of range")
        if self.layers[index].is_substrate:
            raise ValueError("cannot remove the substrate layer")
        if self.layers[index].is_ambient:
            raise ValueError("cannot remove the ambient layer")
        return self.layers.pop(index)

    # ----- Refellips bridge -----
    def build_for_refellips(self) -> StructureSE:
        """Return a refellips.StructureSE with order [ambient, ..., substrate].

        For mixed-source middle layers we use build_mixed_slab() (handles
        MixedSlabSE construction). For other sources we use Layer.build_ri()
        and wrap in SlabSE / scatterer(thick) per the legacy pattern.
        """
        structure = StructureSE()
        for layer in reversed(self.layers):
            if layer.is_subcomponent:
                continue
            slab = self._build_slab_for(layer)
            structure.append(slab)
        return structure

    def _build_slab_for(self, layer: Layer) -> SlabSE | object:
        """Build the refellips slab for a single (non-subcomponent) layer."""
        if layer.is_ambient:
            from refellips.dispersion import RI

            return SlabSE(thick=0, ri=RI([1.0, 0.0]), rough=0, name=layer.name)
        if layer.source == "mixed":
            return build_mixed_slab(layer)
        if layer.is_substrate:
            ri = layer.build_ri()
            return SlabSE(thick=10000, ri=ri, rough=0, name=layer.name)
        # middle layer
        thick = float(layer.thickness_param.value)
        ri = layer.build_ri()
        try:
            slab = ri(thick=thick)
            slab.name = layer.name
            return slab
        except TypeError:
            return SlabSE(thick=thick, ri=ri, rough=0, name=layer.name)

    def varying_parameters(self) -> list:
        """All refnx.Parameter objects across all layers that vary=True."""
        out = []
        for L in self.layers:
            out.extend(L.varying_parameters())
        return out

    def all_parameters(self) -> list:
        """All refnx.Parameter objects across all layers."""
        out = []
        for L in self.layers:
            out.extend(L.all_parameters())
        return out


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from se_ellipsometry.core.dispersion import Cauchy, Lorentz
    from se_ellipsometry.core.layer import layer_air, layer_model, layer_substrate

    # 1. Energy <-> wavelength sync
    wl_min, wl_max = energy_to_wavelength(1.0, 5.0)
    assert abs(wl_min - 248.0) < 1e-6
    assert abs(wl_max - 1240.0) < 1e-6
    e_min, e_max = wavelength_to_energy(248.0, 1240.0)
    assert abs(e_min - 1.0) < 1e-6
    assert abs(e_max - 5.0) < 1e-6

    # 2. Range dataclass
    r = Range()
    assert r.wl_min_nm == 248.0
    assert abs(r.e_min_eV - 1.0) < 1e-3
    r.sync_from_energy(2.0, 4.0)
    # E_min=2 -> wl_max=620, E_max=4 -> wl_min=310
    assert abs(r.wl_max_nm - 620.0) < 1e-3
    assert abs(r.wl_min_nm - 310.0) < 1e-3

    # 3. Structure with 3 layers
    sub = layer_substrate(source="model")
    sub.dispersion_models = [type("DM", (), {
        "kind": "Cauchy",
        "build": lambda self: Cauchy(A=3.5, B=0.0, C=0.0),
        "varying_parameters": lambda self: [],
        "all_parameters": lambda self: [],
    })()]
    mid = layer_model(Lorentz(Am=2.0, Br=0.5, En=3.0), thickness_ang=200.0, name="film")
    air = layer_air()
    s = Structure([sub, mid, air])
    assert s.substrate is sub
    assert s.ambient is air
    assert len(s.middle_layers) == 1

    # 4. Build refellips structure
    struct = s.build_for_refellips()
    # Reversed: [air, mid, sub] - 3 slabs
    assert len(struct.slabs()) == 3

    # 5. Add/remove middle layer
    mid2 = layer_model(Lorentz(Am=1.0, Br=0.2, En=2.0), thickness_ang=100.0, name="film2")
    s.add_layer(mid2)
    assert len(s.middle_layers) == 2
    s.remove_layer(1)  # remove the new one
    assert len(s.middle_layers) == 1

    # 6. Must have substrate + ambient
    try:
        Structure([sub])
        raise AssertionError("Should have raised")
    except ValueError as e:
        assert "ambient" in str(e)

    try:
        s.remove_layer(0)  # substrate
    except ValueError as e:
        assert "substrate" in str(e)

    print("structure self-test PASS")
