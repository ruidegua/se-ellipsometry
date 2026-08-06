# Fitting Ψ, Δ data

`se_ellipsometry.fitting` provides multi-start least-squares and
differential-evolution global search for fitting a multi-layer model
to ellipsometric (Ψ, Δ) data.

## API

```python
from se_ellipsometry import fit, fit_de, FitResult

result = fit(structure, wl, psi_meas, delta_meas, aoi=70.0,
             n_starts=5, max_nfev=300, fast=True)

# result is a FitResult dataclass with:
#   result.rmse_psi, result.rmse_delta
#   result.chi2_red
#   result.param_info  -- [{'name', 'param', 'value'}, ...]
#   result.param_err   -- 1-sigma per varying param
#   result.verdict     -- "GOOD" | "OK" | "WARN"
#   result.summary()    -- multi-line string
```

## The fast path

For **bare-substrate** stacks with **analytic dispersion only**
(`Lorentz` / `Cauchy` / `Gauss` / `TaucLorentz` / `Sellmeier` / `Drude`),
the package uses a vectorized 2-medium Fresnel formula (~250× faster
than refellips' per-wavelength Python loop):

```
Fast path  : 0.30 ms / 200 wavelengths
refellips  : 77 ms / 200 wavelengths
```

The fast path is used automatically when the stack qualifies. Pass
`fast=False` to force the refellips fallback.

For everything else (multi-layer, EMA, CSV, DB), refellips is the
fallback. There's no fast path for those configurations in 0.1.0.

## Multi-start

By default `n_starts=5`. The optimizer generates:

1. A linear sweep of `linspace(0.02, 0.98, n_starts)` of the parameter
   bounds (5 starts in 0.1.0, was 21 in legacy v0.4).
2. Cauchy-aware thickness starts: for each varying thickness parameter,
   log-spaced multiples `[0.2, 0.5, 0.7, 1.0, 1.3, 1.7, 2.5, 5.0]`
   × current value, to escape interference degeneracy.

The user's initial guess is placed in the middle of the linear sweep
(`n_starts // 2`).

## Delta wrap

The Delta residual is wrapped to `[-180, 180]` to prevent the optimizer
from being fooled by the 360-degree branch cut (multi-start would
otherwise waste time on near-equivalent solutions).

```python
r_psi = psi_pred - psi_meas
r_del = (delta_pred - delta_meas + 180) % 360 - 180
```

## DE global search

For hard landscapes (multiple local minima), use `fit_de`:

```python
result = fit_de(structure, wl, psi_meas, delta_meas,
               maxiter=200, popsize=15, seed=42)
```

DE is slower than multi-start but escapes shallow local minima.

## 1-σ uncertainties

`fit` returns `param_err`, a list of 1-sigma uncertainties computed
from `(J^T J)^(-1)` (linear approximation, magnitude-correct for
near-linear problems; underestimates in nonlinear regions).

For nonlinear error bars, use bootstrap or MCMC (not in 0.1.0; see
post-1.0 backlog).

## Verdict heuristic

- `GOOD`: max(rmse_psi, rmse_delta) < 0.5 deg
- `OK`: max(rmse_psi, rmse_delta) < 5.0 deg
- `WARN`: max(rmse_psi, rmse_delta) ≥ 5.0 deg

## Convergence

- `max_nfev=300` per start (was 500 in legacy v0.4; reduced for speed)
- `xtol = ftol = 1e-10`
- `scipy.optimize.least_squares(method='trf')` (trust-region reflective)

## Full workflow example

```python
import numpy as np
from se_ellipsometry import (
    Layer, Structure, DispersionModel, layer_air, layer_substrate,
    generate, fit,
)

# 1. Build the truth
sub = layer_substrate(source="model")
dm = DispersionModel("Lorentz")
dm.param_dict["Am"].value = 5.0
dm.param_dict["Br"].value = 0.25
dm.param_dict["En"].value = 2.0
sub.dispersion_models = [dm]
s_true = Structure([sub, layer_air()])

# 2. Synthesize
wl, psi, delta = generate(s_true, 70.0, (400, 800))
psi_meas = psi + 0.01 * np.random.default_rng(42).normal(size=psi.shape)
delta_meas = delta + 0.01 * np.random.default_rng(43).normal(size=delta.shape)

# 3. Fit with initial guess
fit_sub = layer_substrate(source="model")
fit_dm = DispersionModel("Lorentz")  # defaults: Am=5, Br=0.25, En=2
fit_sub.dispersion_models = [fit_dm]
s_fit = Structure([fit_sub, layer_air()])

result = fit(s_fit, wl, psi_meas, delta_meas, n_starts=5)
print(result.summary())
print(result.verdict)  # "GOOD" / "OK" / "WARN"
```

## Limitations (post-1.0 backlog)

- **Multi-layer fast path**: only bare-substrate is vectorized.
  Multi-layer uses refellips' per-wavelength Python loop.
- **Mixed (EMA) fast path**: similar.
- **Layered fit with very wide thickness bounds**: Cauchy-aware
  starts help but the search can still miss the global minimum.