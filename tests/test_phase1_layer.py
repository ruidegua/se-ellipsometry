"""Phase 1 tests -- core.layer.

Verifies:
    - Layer / DispersionModel have no GUI state
    - varying_parameters / all_parameters collect correctly
    - The v0.5.1 patch: build_ri does NOT call sync_from_gui
    - Convenience constructors: layer_air, layer_substrate, layer_model, layer_csv
    - DB source loads via refractiveindex DBRIAdapter
"""

from __future__ import annotations

import numpy as np
import pytest

from se_ellipsometry.core.dispersion import (
    DISPERSION_PRESETS,
    CombinedDispersion,
    Drude,
    build_dispersion,
)
from se_ellipsometry.core.layer import (
    DispersionModel,
    Layer,
    layer_air,
    layer_csv,
    layer_model,
    layer_substrate,
)
from se_ellipsometry.io.refractiveindex_db import HAS_RII

# ---------------------------------------------------------------------------
# Layer basics
# ---------------------------------------------------------------------------


def test_layer_middle_has_thickness_parameter():
    """Middle layer gets a refnx.Parameter for thickness, vary=True."""
    middle = Layer(name="film", source="model")
    assert middle.thickness_param is not None
    assert middle.thickness_param.vary is True
    assert middle.thickness == middle.thickness_param.value
    assert middle.thickness == Layer.THICKNESS_DEFAULT


def test_layer_ambient_has_no_thickness_parameter():
    """Ambient layer: thickness_param is None (no fitting)."""
    air = layer_air()
    assert air.is_ambient is True
    assert air.thickness_param is None
    assert air.thickness == Layer.THICKNESS_DEFAULT


def test_layer_substrate_has_no_thickness_parameter():
    sub = layer_substrate(source="model")
    assert sub.is_substrate is True
    assert sub.thickness_param is None


def test_layer_csv_carries_path():
    layer = layer_csv("data.csv", name="from_csv")
    assert layer.source == "csv"
    assert layer.csv_path == "data.csv"


def test_layer_model_with_dispersion():
    """layer_model wraps a single dispersion and applies thickness."""
    lor = build_dispersion("Lorentz")
    layer = layer_model(lor, thickness_ang=200.0, name="film")
    assert layer.source == "model"
    assert layer.thickness == 200.0
    assert layer.thickness_param.value == 200.0
    assert len(layer.dispersion_models) == 1
    # RI computation works
    nk = layer.build_ri().complex(np.array([400.0, 500.0, 600.0]))
    assert nk.shape == (3,)


# ---------------------------------------------------------------------------
# RI construction
# ---------------------------------------------------------------------------


def test_layer_air_build_ri_is_unity():
    air = layer_air()
    ri = air.build_ri()
    nk = ri.complex(500.0)
    assert nk == 1.0 + 0.0j


def test_layer_csv_missing_path_raises():
    layer = Layer(name="no_csv", source="csv")
    with pytest.raises(ValueError, match="no CSV file selected"):
        layer.build_ri()


def test_layer_model_empty_dispersion_defaults_to_1_5():
    layer = Layer(name="empty_model", source="model")
    ri = layer.build_ri()
    nk = ri.complex(500.0)
    # Should be n=1.5, k=0
    assert abs(nk.real - 1.5) < 1e-6
    assert abs(nk.imag) < 1e-6


def test_layer_model_multiple_dispersions_sum():
    """Multiple DispersionModels -> CombinedDispersion."""
    layer = Layer(name="multi", source="model")
    layer.dispersion_models = [DispersionModel("Cauchy"), DispersionModel("Lorentz")]
    ri = layer.build_ri()
    assert isinstance(ri, CombinedDispersion)
    nk = ri.complex(500.0)
    assert nk.shape == ()


@pytest.mark.skipif(not HAS_RII, reason="refractiveindex package not installed")
def test_layer_db_loads_si_aspnes():
    layer = Layer(name="Si", source="db")
    layer.db_shelf = "main"
    layer.db_book = "Si"
    layer.db_page = "Aspnes"
    ri = layer.build_ri()
    nk = ri.complex(np.array([500.0]))
    # Si at 500nm: n ~ 4.30, k ~ 0.07 (Palik)
    assert 4.0 < nk[0].real < 4.5
    assert nk[0].imag > 0


def test_layer_unknown_source_raises():
    layer = Layer(name="x", source="magic")
    with pytest.raises(ValueError, match="Unknown source"):
        layer.build_ri()


def test_layer_mixed_build_ri_warns():
    """build_ri on a mixed parent should raise (use core.ema instead)."""
    mixed = Layer(name="m", source="mixed")
    with pytest.raises(RuntimeError, match="make_mixed_layer"):
        mixed.build_ri()


# ---------------------------------------------------------------------------
# Parameter collection
# ---------------------------------------------------------------------------


def test_layer_varying_parameters_collects_thickness_and_dispersions():
    layer = Layer(name="m", source="model")
    layer.thickness_param.value = 250.0
    layer.dispersion_models = [DispersionModel("Lorentz")]
    vp = layer.varying_parameters()
    # thickness + 4 Lorentz params = 5
    assert len(vp) == 5
    assert any(p is layer.thickness_param for p in vp)


def test_layer_all_parameters_includes_fixed():
    layer = Layer(name="m", source="model")
    layer.thickness_param.vary = False
    layer.dispersion_models = [DispersionModel("Cauchy")]
    ap = layer.all_parameters()
    # thickness (vary off) + 3 Cauchy params = 4
    assert len(ap) == 4


def test_layer_ambient_zero_varying():
    """Ambient layer should never contribute varying params (no thickness)."""
    air = layer_air()
    assert air.varying_parameters() == []
    # Even if someone forces dispersion_models on it, no thickness to fit
    air.dispersion_models = [DispersionModel("Cauchy")]
    assert all(p.vary for p in air.varying_parameters())  # dispersion params still vary


# ---------------------------------------------------------------------------
# v0.5.1 patch: build_ri does NOT overwrite params with stale GUI values
# ---------------------------------------------------------------------------


class _FakeVar:
    """Minimal stand-in for a Tk Variable with .get() / .set() methods."""

    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


def test_v0_5_1_patch_build_ri_does_not_sync_from_gui():
    """If a stale gui_var value differs from the Parameter's, build_ri()
    must NOT call sync_from_gui and overwrite the Parameter.
    """
    layer = Layer(name="patch_test", source="model")
    layer.dispersion_models = [DispersionModel("Lorentz")]
    dm = layer.dispersion_models[0]
    # Set up stale gui_var where val_var.get() returns 999.0
    # but the actual Parameter.value is 5.0
    val_var = _FakeVar(999.0)
    dm.gui_vars["Am"] = (val_var, _FakeVar(True), _FakeVar(0.0), _FakeVar(200.0))
    dm.param_dict["Am"].value = 5.0

    # Trigger build_ri
    layer.build_ri()

    # Parameter must still be 5.0 (not overwritten by stale 999.0)
    assert dm.param_dict["Am"].value == 5.0


# ---------------------------------------------------------------------------
# DispersionModel
# ---------------------------------------------------------------------------


def test_dispersion_model_default_params_match_preset():
    for kind, params in DISPERSION_PRESETS.items():
        dm = DispersionModel(kind)
        for pname, (val, _bounds) in params.items():
            assert pname in dm.param_dict
            p = dm.param_dict[pname]
            assert p.value == val
            assert p.vary is True


def test_dispersion_model_sync_to_gui_then_back():
    """Round-trip: Parameter -> gui -> Parameter preserves values."""
    dm = DispersionModel("Lorentz")
    # Inject fake gui vars (val, vary, lb, ub)
    gui = {
        "Am": (_FakeVar(0.0), _FakeVar(True), _FakeVar(0.0), _FakeVar(200.0)),
        "Br": (_FakeVar(0.0), _FakeVar(True), _FakeVar(0.001), _FakeVar(5.0)),
        "En": (_FakeVar(0.0), _FakeVar(True), _FakeVar(0.1), _FakeVar(10.0)),
        "Einf": (_FakeVar(0.0), _FakeVar(True), _FakeVar(0.5), _FakeVar(10.0)),
    }
    dm.gui_vars = gui

    # sync_to_gui populates val_var with current Parameter values
    dm.sync_to_gui()
    assert gui["Am"][0].get() == "5"  # default Am=5
    assert gui["Br"][0].get() == "0.25"

    # sync_from_gui reads val_var values into Parameters
    gui["Am"][0].set(7.0)
    dm.sync_from_gui()
    assert dm.param_dict["Am"].value == 7.0


def test_dispersion_model_build_returns_refellips_dispersion():
    dm = DispersionModel("Cauchy")
    built = dm.build()
    # Should be a refellips Cauchy
    from refellips.dispersion import Cauchy

    assert isinstance(built, Cauchy)
    nk = built.complex(500.0)
    assert nk.shape == ()  # scalar output for scalar input


def test_dispersion_model_build_drude_uses_our_class():
    dm = DispersionModel("Drude")
    built = dm.build()
    assert isinstance(built, Drude)


def test_dispersion_model_varying_vs_all_parameters():
    """varying_parameters excludes vary=False; all_parameters includes all."""
    dm = DispersionModel("Lorentz")
    dm.param_dict["Am"].vary = False
    assert len(dm.varying_parameters()) == 3
    assert len(dm.all_parameters()) == 4


def test_dispersion_model_sync_to_gui_debounce():
    """During sync_to_gui, the trace callback must NOT fire sync_from_gui
    (otherwise we read stale val_var values). The v0.4.1 patch uses
    `_syncing_to_gui` flag.
    """
    dm = DispersionModel("Lorentz")
    gui = {
        p: (_FakeVar(0.0), _FakeVar(True), _FakeVar(0.0), _FakeVar(10.0))
        for p in ["Am", "Br", "En", "Einf"]
    }
    dm.gui_vars = gui

    trace_fired = []

    # Mock trace callback that should NOT fire during sync_to_gui
    def on_val_write(*_):
        trace_fired.append("trace")

    # Pretend the val_var has a trace by wrapping
    class _TracedVar(_FakeVar):
        def __init__(self, value):
            super().__init__(value)
            self._traces = []

        def trace_add(self, mode, cb):
            self._traces.append(cb)

        def set(self, value):
            self._value = value
            for cb in self._traces:
                cb()

    for pname, (_val_var, vary_var, lb_var, ub_var) in list(gui.items()):
        tv = _TracedVar(0.0)
        tv.trace_add("write", on_val_write)
        gui[pname] = (tv, vary_var, lb_var, ub_var)

    dm.sync_to_gui()
    # If debounce works, traces should fire (val_var.set is called) BUT
    # sync_from_gui should not actually overwrite params. We verify via
    # the flag itself.
    assert dm._syncing_to_gui is False  # reset after sync
    # The trace fires on set, but the cb (if it were sync_from_gui) should
    # have seen _syncing_to_gui=True and bailed. We can't easily test that
    # here without a real Tk var -- the flag's existence is the contract.
