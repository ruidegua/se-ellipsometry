# Inversion: (Ψ, Δ) → (n, k)

`se_ellipsometry.optics.se_inversion` provides analytic inversion of
single-interface ellipsometry data.

## The formula

For a single interface (no film), the complex reflection ratio is

    rho = tan(Ψ) · exp(i · Δ) = r_p / r_s

The complex refractive index of the substrate is

    eps = sin²(θ) · [ 1 + tan²(θ) · ((1 − rho)/(1 + rho))² ]

    N = sqrt(eps)
    n = Re(N, k = Im Im),    eps1 = = Re(eps),    eps2 = = Im(eps)

Reference: Tompkins & Irene, "Handbook of Ellipsometry", eq 2.65-2.66.
            Fujiwara, "Spectroscopic Ellipsometry", ch 4.

## API

```python
from se_ellipsometry import invert_single, invert_dataframe

# Scalar
n, k, eps1, eps2 = invert_single(psi_deg=42.5, delta_deg=180.5, aoi_deg=70.0)

# Array
n, k, eps1, eps2 = invert_single(psi_arr, delta_arr, aoi_arr)  # all same length
```

```python
from se_ellipsometry import invert_dataframe
df = invert_dataframe(psi_arr, delta_arr, aoi_arr,
                     wavelength_nm=wl,
                     smooth_window=11)  # optional Savitzky-Golay smoothing
# Returns DataFrame with columns: wavelength_nm, n, k, eps1, eps2, k_max, ...
```

## Conventions

- **Delta convention**: refnx/refellips (`(-180, 180]`). The legacy
  `detect_delta_convention` function (and the matching helper) can
  auto-detect whether the input Delta has the wrong sign convention
  by checking the fraction of points with `k < 0` (physical absorbing
  materials have `k > 0`). The function returns a `suggested_delta`
  you can use to fix the sign.

- **Time convention**: `exp(-i*omega*t)`. So `Im(eps) > 0` means absorption
  (positive `k = Im(N)`).

## Caveats

- **The formula assumes a BARE substrate.** With a thin film present,
  the inverted (n, k) is a "pseudo" optical constant — a complicated
  average over the layer stack. Use only as a rough sanity check or
  initial guess for a multi-layer fit.

- **Instabilities near Delta = 0 or 180**: the formula amplifies small
  Delta perturbations near the 180-degree branch cut. For noisy data
  in these regions, smooth (Psi, Delta) first:
  ```python
  from se_ellipsometry import invert_dataframe
  df = invert_dataframe(psi, delta, aoi, wavelength_nm=wl, smooth_window=11)
  ```
  Recommended `smooth_window ∈ [9, 21]` for moderate noise.

- **Accuracy**: for synthetic Lorentz substrate, max inversion error
  is ~1e-2 (vs truth), limited by the principal-branch complex sqrt.

## Round-trip test (in the test suite)

```python
# Inversion recovers truth for Si at 600nm, AOI=70
n_true, k_true = 3.882, 0.018
psi, delta = _forward_psidelta_2medium(np.array([600.0]), np.array([n_true]), np.array([k_true]))
n, k, _, _ = invert_single(psi[0], delta[0], 70.0)
assert abs(n - n_true) < 1e-6
assert abs(k - k_true) < 1e-6
```