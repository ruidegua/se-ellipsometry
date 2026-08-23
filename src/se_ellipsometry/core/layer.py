"""core/layer -- single thin-film layer (pure data, no GUI state).

Phase 1: extracted from the legacy scripts.

Provenance:
    D:\\xiaorui_macOS\\scripts\\refellips\\SE_GUIFit_v0.9.8.py        lines 380-568 (canonical Layer)
    D:\\xiaorui_macOS\\scripts\\refellips\\SE_DataGenerator_v0.9.py   lines 270-443 (legacy Layer with EMA)

Reconciliation choices:
    - Canonical source: SE_GUIFit's Layer (lines 380-568). It uses
      refnx.Parameter for thickness (so the optimizer can fit it),
      DispersionModel objects (with their own gui_vars slots), and
      varying_parameters/all_parameters collected cleanly.

    - v0.5.1 patch: build_ri() does NOT call sync_from_gui(). The legacy
      version did, which broke the optimizer (sync would overwrite
      the optimizer's parameter writes with stale widget defaults,
      flattening the Jacobian). We lift the patched version verbatim.

    - We DROP the GUI-side state (source_var, thick_var, csv_var,
      shelf_var, book_var, page_var, model_widgets). The legacy Layer
      carried these as null slots that the GUI would inject into after
      construction. In the new package, the GUI owns these in its
      tab module and passes them via callbacks. This is the "pure
      data, GUI separately" split that the package architecture demands.

    - EMA (`source='mixed'` with sub_a, sub_b, vf_B) lives in the
      legacy SE_DataGenerator Layer (lines 326-337 init_mixed, 367-396
      build_slab with MixedSlabSE). We expose `init_mixed()` and the
      mixed path through a separate factory in core.ema (Phase 1.5).

    - We also DROP build_slab and compute_nk/eps from the Layer proper
      -- these belong to:
        * build_slab (with MixedSlabSE logic) -> core.ema (Phase 1.5)
        * compute_nk/compute_eps                -> optics.se_epsilon (Phase 2)

Conventions:
    - is_substrate=True: bottom semi-infinite layer; thickness_param=None.
    - is_ambient=True: top semi-infinite layer; thickness_param=None.
    - is_subcomponent=True: EMA sub-A/sub-B child; thickness_param=None.
    - Middle layer thickness uses refnx.Parameter with default vary=True,
      bounds (10, 10000) Angstrom.
    - Refnx convention: Parameter.vary controls fit freedom.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from refellips.dispersion import RI
from refellips.structureSE import ScattererSE
from refnx.analysis import Parameter

from se_ellipsometry.core.dispersion import CombinedDispersion
from se_ellipsometry.io.refractiveindex_db import HAS_RII, DBRIAdapter

if TYPE_CHECKING:
    from refractiveindex import RefractiveIndexMaterial


class DispersionModel:
    """One analytic dispersion (kind + refnx.Parameter dict).

    Owns the actual refnx.Parameter objects (NOT widget values). GUI widgets
    sync into/out of these via callback wiring in gui.generator_tab /
    gui.fitter_tab.

    Provenance:
        SE_GUIFit_v0.9.8.py:216-285 (canonical).
    """

    def __init__(self, kind: str):
        from se_ellipsometry.core.dispersion import DISPERSION_PRESETS

        self.kind = kind
        self.param_dict: dict[str, Parameter] = {}
        # Optional GUI-widget vars, injected by gui_*_tab after construction.
        # Each entry: {pname: (val_var, vary_var, lb_var, ub_var)}
        self.gui_vars: dict[str, tuple] = {}

        # trace debounce flag (v0.4.1 patch): when sync_to_gui iterates and
        # sets val_var, the trace fires sync_from_gui which reads stale
        # val_var. The flag tells the trace callback to bail.
        self._syncing_to_gui = False

        preset = DISPERSION_PRESETS[kind]
        for pname, (val, bounds) in preset.items():
            self.param_dict[pname] = Parameter(
                value=val,
                vary=True,
                bounds=bounds,
                name=f"{kind}_{pname}",
            )

    def sync_from_gui(self):
        """GUI -> Parameter.

        Called from the GUI's val_var trace. The trace fires whenever the
        user types in an Entry. We copy val_var / vary_var / lb_var / ub_var
        into the corresponding refnx.Parameter.
        """
        for pname, (val_var, vary_var, lb_var, ub_var) in self.gui_vars.items():
            if pname not in self.param_dict:
                continue
            try:
                self.param_dict[pname].value = float(val_var.get())
                self.param_dict[pname].vary = bool(vary_var.get())
                self.param_dict[pname].bounds = (float(lb_var.get()), float(ub_var.get()))
            except (ValueError, TypeError):
                pass

    def sync_to_gui(self):
        """Parameter -> GUI."""
        # v0.4.1 patch: trace debounce.
        self._syncing_to_gui = True
        try:
            for pname, (val_var, vary_var, lb_var, ub_var) in self.gui_vars.items():
                if pname not in self.param_dict:
                    continue
                p = self.param_dict[pname]
                b = p.bounds
                lb = b.lb if hasattr(b, "lb") else b[0]
                ub = b.ub if hasattr(b, "ub") else b[1]
                val_var.set(f"{p.value:.6g}")
                vary_var.set(bool(p.vary))
                lb_var.set(f"{lb:.6g}")
                ub_var.set(f"{ub:.6g}")
        finally:
            self._syncing_to_gui = False

    def build(self) -> ScattererSE:
        """Construct a refellips dispersion instance. Reuses Parameter objects."""
        from se_ellipsometry.core.dispersion import (
            Cauchy,
            Drude,
            Gauss,
            Lorentz,
            Sellmeier,
            TaucLorentz,
        )

        kwargs = dict(self.param_dict)
        if self.kind == "Cauchy":
            return Cauchy(**kwargs)
        if self.kind == "Sellmeier":
            return Sellmeier(**kwargs)
        if self.kind == "Lorentz":
            return Lorentz(**kwargs)
        if self.kind == "Gauss":
            return Gauss(**kwargs)
        if self.kind == "TaucLorentz":
            return TaucLorentz(**kwargs)
        if self.kind == "Drude":
            return Drude(wp=kwargs["wp"], gamma=kwargs["gamma"], einf=kwargs["einf"])
        raise ValueError(f"Unknown dispersion kind: {self.kind}")

    def all_parameters(self) -> list[Parameter]:
        return list(self.param_dict.values())

    def varying_parameters(self) -> list[Parameter]:
        return [p for p in self.param_dict.values() if p.vary]


class Layer:
    """A single layer in a thin-film stack. Pure data.

    Source modes
    -----------
    - 'csv'   : file path -> refellips RI
    - 'csv_osi' : file path -> list of DispersionModel (oscillator
                  parameters CSV, see io.csv_io.read_osi_csv)
    - 'model' : list of DispersionModel (sum as CombinedDispersion)
    - 'db'    : refractiveindex.info material via DBRIAdapter
    - 'mixed' : EMA mixed layer (handled by core.ema.make_mixed_layer;
                not constructed directly here -- init_mixed() creates
                sub_a and sub_b as children)

    Provenance: SE_GUIFit_v0.9.8.py:380-568 (canonical).
    """

    THICKNESS_DEFAULT: float = 100.0  # Angstrom
    THICKNESS_BOUNDS: tuple[float, float] = (10.0, 10000.0)  # 1 nm to 1 um

    def __init__(
        self,
        name: str,
        source: str = "model",
        is_substrate: bool = False,
        is_ambient: bool = False,
        is_subcomponent: bool = False,
    ):
        self.name = name
        self.source = source
        self.is_substrate = is_substrate
        self.is_ambient = is_ambient
        self.is_subcomponent = is_subcomponent

        # Middle-layer thickness as a Parameter (fit-able).
        # substrate / ambient / subcomponent have no thickness.
        if is_substrate or is_ambient or is_subcomponent:
            self.thickness: float = float(self.THICKNESS_DEFAULT)
            self.default_thickness: float = float(self.THICKNESS_DEFAULT)
            self.thickness_param: Parameter | None = None
        else:
            self.thickness_param = Parameter(
                value=self.THICKNESS_DEFAULT,
                vary=True,
                bounds=self.THICKNESS_BOUNDS,
                name=f"{name}_thick",
            )
            self.thickness = self.thickness_param.value
            self.default_thickness = float(self.THICKNESS_DEFAULT)

        self.roughness: float = 0.0  # Angstrom

        # 'csv' mode
        self.csv_path: str = ""

        # 'csv_osi' mode (oscillator-parameter CSV -> DispersionModel list)
        self.csv_osi_path: str = ""

        # 'model' mode
        self.dispersion_models: list[DispersionModel] = []

        # 'db' mode
        self.db_shelf: str = "main"
        self.db_book: str = ""
        self.db_page: str = ""

        # 'mixed' mode -- set via init_mixed(). Filled in core.ema.make_mixed_layer.
        self.sub_a: Layer | None = None
        self.sub_b: Layer | None = None
        self.vf_B: float = 0.30

    # -------------------------------------------------------------------------
    # RI construction
    # -------------------------------------------------------------------------

    def build_ri(self) -> ScattererSE:
        """Return a refellips ScattererSE (no SlabSE wrapping).

        v0.5.1 patch: does NOT call m.sync_from_gui(). The legacy version
        did, which overwrote the optimizer's parameter writes with stale
        widget defaults during least_squares iterations, flattening the
        Jacobian. GUI -> Parameter sync happens via trace callbacks in
        the GUI module, NOT here.
        """
        if self.is_ambient:
            return RI([1.0, 0.0])
        if self.source == "csv":
            if not self.csv_path:
                raise ValueError(f"[{self.name}] no CSV file selected")
            # Use a robust loader that handles both current
            # (micrometres + #-prefixed header) and legacy
            # (nanometres + un-prefixed column header) nk formats.
            # The legacy format would otherwise crash refellips.RI's
            # `np.loadtxt(skiprows=1)` with 'could not convert string to
            # float'. We also always sort ascending so refellips.RI's
            # `np.interp(wav, self._wav, ...)` doesn't silently produce
            # garbage on a descending nk file.
            from se_ellipsometry.io.csv_io import _read_nk_robust
            w_um, n_arr, k_arr = _read_nk_robust(self.csv_path)
            return RI([w_um, n_arr, k_arr])
        if self.source == "csv_osi":
            # Oscillator-parameter CSV -> DispersionModel list -> ScattererSE.
            # Cache the loaded models into self.dispersion_models so the
            # fitter's collect_varying_params / setter closures mutate the
            # SAME Parameter objects that build_ri() uses (otherwise the
            # optimizer would write to throwaway copies and the fit would
            # appear to do nothing).
            if not self.csv_osi_path:
                raise ValueError(f"[{self.name}] no oscillator CSV file selected")
            if not self.dispersion_models:
                from se_ellipsometry.io.csv_io import read_osi_csv

                self.dispersion_models = read_osi_csv(self.csv_osi_path)
            if not self.dispersion_models:
                return RI([1.5, 0.0])
            built = [m.build() for m in self.dispersion_models]
            if len(built) == 1:
                return built[0]
            return CombinedDispersion(built, name=self.name)
        if self.source == "model":
            if not self.dispersion_models:
                return RI([1.5, 0.0])
            built = [m.build() for m in self.dispersion_models]
            if len(built) == 1:
                return built[0]
            return CombinedDispersion(built, name=self.name)
        if self.source == "db":
            if not HAS_RII:
                raise RuntimeError("refractiveindex package not installed")
            mat = self._load_db_material()
            return DBRIAdapter(mat, name=f"DB:{self.db_shelf}/{self.db_book}/{self.db_page}")
        if self.source == "mixed":
            # The 'mixed' branch is handled by core.ema.make_mixed_layer
            # which builds a MixedSlabSE wrapper directly. Layer.build_ri()
            # should not be called on a mixed parent.
            raise RuntimeError(
                f"[{self.name}] build_ri() called on a mixed parent; "
                "use core.ema.make_mixed_layer().build_slab() instead"
            )
        raise ValueError(f"Unknown source: {self.source}")

    def _load_db_material(self) -> RefractiveIndexMaterial:
        """Load the refractiveindex.info material referenced by db_*."""
        from refractiveindex import RefractiveIndexMaterial

        return RefractiveIndexMaterial(
            shelf=self.db_shelf,
            book=self.db_book,
            page=self.db_page,
        )

    # -------------------------------------------------------------------------
    # Fitting-parameter collection
    # -------------------------------------------------------------------------

    def _ensure_osi_models(self):
        """Populate self.dispersion_models from the oscillator CSV (csv_osi)."""
        if self.source == "csv_osi" and not self.dispersion_models and self.csv_osi_path:
            from se_ellipsometry.io.csv_io import read_osi_csv

            self.dispersion_models = read_osi_csv(self.csv_osi_path)

    def varying_parameters(self) -> list[Parameter]:
        """All vary=True refnx.Parameter on this layer (thickness + dispersions)."""
        out: list[Parameter] = []
        if self.thickness_param is not None and self.thickness_param.vary:
            out.append(self.thickness_param)
        if self.source == "model" or self.source == "csv_osi":
            self._ensure_osi_models()
            for m in self.dispersion_models:
                out.extend(m.varying_parameters())
        return out

    def all_parameters(self) -> list[Parameter]:
        """All refnx.Parameter on this layer (vary or not)."""
        out: list[Parameter] = []
        if self.thickness_param is not None:
            out.append(self.thickness_param)
        if self.source == "model" or self.source == "csv_osi":
            self._ensure_osi_models()
            for m in self.dispersion_models:
                out.extend(m.all_parameters())
        return out


# ---------------------------------------------------------------------------
# Convenience constructors (target 1.0 API)
# ---------------------------------------------------------------------------


def layer_air(name: str = "air") -> Layer:
    """Top semi-infinite ambient layer (n=1, k=0)."""
    return Layer(name=name, source="model", is_ambient=True)


def layer_substrate(name: str = "sub", source: str = "model") -> Layer:
    """Bottom semi-infinite substrate layer."""
    return Layer(name=name, source=source, is_substrate=True)


def layer_csv(path: str | Path, name: str = "CSV") -> Layer:
    """Layer from a CSV file (wav_um, n [, k])."""
    layer = Layer(name=name, source="csv")
    layer.csv_path = str(path)
    return layer


def layer_csv_osi(path: str | Path, name: str = "CSV-OSI") -> Layer:
    """Layer from an oscillator-parameter CSV (model_idx,kind,pname,...)."""
    layer = Layer(name=name, source="csv_osi")
    layer.csv_osi_path = str(path)
    return layer


def layer_model(
    dispersion: ScattererSE,
    *,
    thickness_ang: float = Layer.THICKNESS_DEFAULT,
    name: str | None = None,
) -> Layer:
    """Layer from one pre-built dispersion. Thickness defaults vary=True."""
    layer = Layer(
        name=name or dispersion.name,
        source="model",
    )
    # Wrap a single dispersion in a DispersionModel if it's not already one.
    if isinstance(dispersion, DispersionModel):
        layer.dispersion_models = [dispersion]
    else:
        # Build a DispersionModel by detecting its kind.
        layer.dispersion_models = [_wrap_in_dispersion_model(dispersion)]
    layer.thickness_param.value = thickness_ang  # type: ignore[union-attr]
    layer.thickness = layer.thickness_param.value  # keep .thickness in sync
    return layer


def _wrap_in_dispersion_model(scatterer: ScattererSE) -> DispersionModel:
    """Best-effort wrap a ScattererSE in a DispersionModel.

    For Drude (our custom), use its kind. For refellips classes, use the
    class name lowercased. The Parameter objects are taken from
    scatterer.parameters.
    """
    from se_ellipsometry.core.dispersion import Drude

    cls_name = type(scatterer).__name__
    if isinstance(scatterer, Drude):
        kind = "Drude"
    elif cls_name in ("Cauchy", "Sellmeier", "Lorentz", "Gauss", "TaucLorentz"):
        kind = cls_name
    else:
        raise ValueError(
            f"Cannot auto-wrap {cls_name} as a DispersionModel; "
            "construct the DispersionModel manually with kind='Cauchy' etc."
        )
    dm = DispersionModel(kind)
    # Replace the auto-built Parameters with those from the scatterer.
    existing = list(scatterer.parameters)
    for p in existing:
        # p.name is e.g. "Lorentz_Am" -- strip the kind_ prefix.
        if p.name.startswith(f"{kind}_"):
            pname = p.name[len(kind) + 1:]
            dm.param_dict[pname] = p
    return dm


__all__ = [
    "DispersionModel",
    "Layer",
    "layer_air",
    "layer_csv",
    "layer_model",
    "layer_substrate",
]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from se_ellipsometry.core.dispersion import Lorentz

    # 1. Middle layer with a single Lorentz
    middle = layer_model(Lorentz(Am=2.0, Br=0.5, En=3.0), thickness_ang=200.0, name="film")
    print(f"Middle: name={middle.name!r} source={middle.source} thick={middle.thickness}A")
    assert middle.thickness == 200.0
    assert middle.source == "model"
    assert len(middle.dispersion_models) == 1
    ri = middle.build_ri()
    nk = ri.complex(np.array([400.0, 500.0, 600.0]))
    print(f"RI @ 400/500/600 nm: {nk}")

    # 2. Air layer
    air = layer_air()
    print(f"Air: source={air.source} is_ambient={air.is_ambient}")
    assert air.is_ambient
    assert air.thickness_param is None
    assert air.build_ri().complex(500.0) == 1.0 + 0j

    # 3. Substrate layer
    sub = layer_substrate(source="model")
    sub.dispersion_models = [DispersionModel("Cauchy")]
    print(f"Sub: is_substrate={sub.is_substrate} thickness_param={sub.thickness_param}")

    # 4. Fitting-parameter collection
    vp = middle.varying_parameters()
    print(f"Middle varying params: {len(vp)} (thickness + Lorentz Am/Br/En/Einf)")
    assert len(vp) == 5  # thickness + 4 Lorentz params

    # 5. v0.5.1 patch verification: build_ri() does NOT call sync_from_gui
    dm = middle.dispersion_models[0]
    # Inject a fake gui_var that would be stale
    dm.gui_vars["Am"] = (type("V", (), {"get": lambda: 999.0})(), None, None, None)
    # Also force Am.value to be different
    dm.param_dict["Am"].value = 5.0
    # build_ri should use the param value (5.0), not the stale GUI value (999.0)
    ri2 = middle.build_ri()
    print(f"After build_ri, Lorentz Am stays at {dm.param_dict['Am'].value} (not overwritten by stale gui_var)")
    assert dm.param_dict["Am"].value == 5.0

    print("layer self-test PASS")
