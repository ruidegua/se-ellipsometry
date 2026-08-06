"""core/layer -- single thin-film layer with one RI source.

Phase 0 stub.

Provenance:
    D:\\xiaorui_macOS\\scripts\\refellips\\SE_GUIFit_v0.9.8.py    lines 380-568 (canonical)
    D:\\xiaorui_macOS\\scripts\\refellips\\SE_DataGenerator_v0.9.py lines 270-443 (legacy GUI state)

Canonical version is from SE_GUIFit (uses refnx.Parameter directly). The
generator's widget-state plumbing (in SE_DataGenerator) moves to
gui/generator_tab.py -- never the layer itself.

Conventions:
    - is_substrate=True: bottom semi-infinite layer (no thickness).
    - is_ambient=True: top semi-infinite layer (no thickness, fixed air).
    - is_subcomponent=True: an EMA sub-A/sub-B child (no thickness itself;
      parent layer's MixedSlabSE aggregates it).
    - Thickness unit: Angstrom (matches legacy scripts).
    - Refnx convention: Parameter.vary controls fit freedom.
"""

from __future__ import annotations


# TODO[Phase 1]: extract from SE_GUIFit_v0.9.8.py:380-568 (canonical).
# The GD version (270-443) uses a different model: mutable widget state baked
# into the layer. We're splitting that -- the layer object becomes purely data,
# and the widget state lives in gui/generator_tab.py.
#
# Critical patches already in the canonical source:
#   - Layer.build_ri (v0.5.1): does NOT call sync_from_gui
#     (see changelogs/SE_GUIFit_v0.5.1.md for why)
class Layer:  # pragma: no cover - stub
    """A single layer in a thin-film stack.

    Attributes
    ----------
    name : str
    source : {'csv', 'model', 'db', 'mixed'}
        How the RI is supplied.
    thickness : refnx.Parameter
        Angstrom. Not used if is_substrate / is_ambient / is_subcomponent.
    is_substrate / is_ambient / is_subcomponent : bool
    """

    def __init__(
        self,
        name: str,
        source: str = "model",
        is_substrate: bool = False,
        is_ambient: bool = False,
        is_subcomponent: bool = False,
    ):
        raise NotImplementedError("Phase 1: extract from SE_GUIFit_v0.9.8.py")

    def build_ri(self):  # -> ScattererSE
        """Return a refellips ScattererSE for this layer (used to build the structure)."""
        raise NotImplementedError

    def varying_parameters(self):  # -> list[refnx.Parameter]
        raise NotImplementedError

    def all_parameters(self):  # -> list[refnx.Parameter]
        raise NotImplementedError


# Convenience constructors (target API for users):
# TODO[Phase 1]: add these as thin factories.
# def Layer.air() -> Layer
# def Layer.csv(path, name="CSV") -> Layer
# def Layer.db(shelf, book, page, name=None) -> Layer
# def Layer.model(dispersion, thickness_ang=0.0, name=None) -> Layer
# def Layer.mixed(sub_a: "Layer", sub_b: "Layer", vf_b, rough=0.0, ema="maxwell-garnett", name="Mixed") -> Layer


__all__ = ["Layer"]
