# EMA (effective-medium approximation) methods

`se_ellipsometry.core.ema` provides three mixing rules for two-material
mixtures. The math is delegated to `refellips.structureSE.MixedSlabSE`; our
wrapper just handles the parent / child layer bookkeeping.

## Methods

| Method | Formula (for eps) | Use case |
|---|---|---|
| `linear` | eps = (1-vf_B)·eps_A + vf_B·eps_B | Quick first approximation; non-physical |
| `maxwell-garnett` | A matrix with B inclusions; spherical shape factor 1/3 | Films with isolated inclusions in a host matrix |
| `bruggeman` | Symmetric; both A and B play the same role | Random mixtures with no clear matrix/inclusion |

## VF_B

Volume fraction of sub_b in (0, 1). The package validates this and raises
`ValueError` for `vf_B ∈ {0, 1}` or out-of-range (use a single
material instead).

## Convenience factories

```python
from se_ellipsometry.core.layer import Layer, layer_model
from se_ellipsometry.core.dispersion import Cauchy, Lorentz, build_dispersion
from se_ellipsometry.core.ema import make_mixed_layer

# Build sub-layers
sub_a = layer_model(build_dispersion("Cauchy"), name="ri_A")  # or layer_air, layer_csv
sub_b = layer_model(Lorentz(Am=2.0, Br=0.5, En=3.0), name="ri_B")

mixed = make_mixed_layer(
    sub_a=sub_a,
    sub_b=sub_b,
    vf_B=0.30,
    rough=0.0,            # Å
    ema="maxwell-garnett",
    name="mixed_film",
    thickness_ang=500.0,
)
```

`make_mixed_layer` automatically:
- Sets `is_subcomponent=True` on the children
- Sets `source='mixed'` on the parent
- Builds `MixedSlabSE` when `Structure.build_for_refellips()` is called

## Compute n, k

Use `compute_nk_mixed(parent, wl_nm, ema="maxwell-garnett")`:

```python
from se_ellipsometry.core.ema import compute_nk_mixed
import numpy as np

wl = np.linspace(400, 800, 100)
n, k = compute_nk_mixed(mixed, wl, ema="maxwell-garnett")
```

The depolarisation factor defaults to 1/3 (spherical inclusions).

## Worked example

`examples/fit_mixed_layer.py` (post-1.0) — fit a Cauchy/SiO₂ mixed
interlayer between two Cauchy films, recovering the EMA method +
vf_B from synthetic data.

## Limitations

- Refellips' MixedSlabSE chooses the EMA method at construction time
  based on the two child RIs and vf_B. The package's `ema` argument
  to `compute_nk_mixed` is applied only for `n, k` computation, not
  for refellips' forward model. In practice both paths give the
  same result for the supported methods.
- `compute_nk_mixed` for the `linear` method does NOT use refellips'
  formula; it does a simple arithmetic mean of `eps_A` and `eps_B`
  (same result as MG in the dilute limit).