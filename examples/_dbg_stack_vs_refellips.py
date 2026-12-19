"""Diagnostic: compare bare_film_stack_predict vs refellips at truth params."""
import sys
import time

import numpy as np

sys.path.insert(0, '.')

from se_ellipsometry.core.layer import (
    DispersionModel,
    Layer,
    layer_air,
    layer_substrate,
)
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.fitting import (
    bare_film_stack_predict,
    can_use_batched_db_film,
    can_use_batched_film,
    can_use_batched_stack,
)


def build_truth_stack():
    sub = layer_substrate(source="db", name="Si-Schinke")
    sub.db_shelf, sub.db_book, sub.db_page = "main", "Si", "Schinke"

    def mkfilm(En):
        dm = DispersionModel("Lorentz")
        for k, v in {"Am": 5.0, "Br": 0.25, "En": En, "Einf": 1.0}.items():
            dm.param_dict[k].value = v
        f = Layer(name="film", source="model")
        f.dispersion_models = [dm]
        f.thickness_param.value = 100.0
        f.thickness = 100.0
        return f

    return Structure([sub, mkfilm(2.0), mkfilm(4.0), layer_air()])


E = np.linspace(1.0, 4.0, 151)
wl = 1240.0 / E[::-1]
AOI = 70.0

stack = build_truth_stack()
print(f"# stack: {len(stack.layers)} layers")
for i, L in enumerate(stack.layers):
    print(f"  [{i}] {L.name!r} src={L.source} thk={getattr(L,'thickness',None)}")

print()
print(f"can_use_batched_film :  {can_use_batched_film(stack)}")
print(f"can_use_batched_db_film: {can_use_batched_db_film(stack)}")
print(f"can_use_batched_stack :  {can_use_batched_stack(stack)}")
print()

# Force stack path
print("[stack path]")
t0 = time.perf_counter()
psi_st, delta_st = bare_film_stack_predict(stack.layers[0], stack.layers[1:-1], wl, AOI)
t_stack = time.perf_counter() - t0
print(f"  bare_film_stack_predict: {t_stack*1000:.2f}ms (single eval)")
print(f"  psi range:  [{psi_st.min():.3f}, {psi_st.max():.3f}]")
print(f"  delta range:[{delta_st.min():.3f}, {delta_st.max():.3f}]")

# Force refellips via forward_psi_delta (after temporarily disabling stack)
import se_ellipsometry.optics.se_forward as sf  # noqa: E402

print("\n[refellips path]")
orig_can_stack = sf.can_use_batched_stack
sf.can_use_batched_stack = lambda *a, **k: False
t0 = time.perf_counter()
psi_ref, delta_ref = sf.forward_psi_delta(stack, wl, AOI)
t_ref = time.perf_counter() - t0
print(f"  refellips forward:        {t_ref*1000:.2f}ms (single eval)")
print(f"  psi range:  [{psi_ref.min():.3f}, {psi_ref.max():.3f}]")
print(f"  delta range:[{delta_ref.min():.3f}, {delta_ref.max():.3f}]")
sf.can_use_batched_stack = orig_can_stack

# Compare
print()
print("[diff]")
print(f"  max |dpsi|  = {np.abs(psi_st - psi_ref).max():.3e}")
print(f"  max |ddelta|= {np.abs(delta_st - delta_ref).max():.3e}")
print(f"  rms dpsi    = {np.sqrt(((psi_st-psi_ref)**2).mean()):.3e}")
print(f"  rms ddelta  = {np.sqrt(((delta_st-delta_ref)**2).mean()):.3e}")
print(f"  speedup:    {t_ref/t_stack:.1f}x")
