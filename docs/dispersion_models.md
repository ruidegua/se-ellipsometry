# Dispersion models

The package provides 6 analytic dispersion models + a custom Drude. All
follow the convention `exp(-i*omega*t)` (i.e. Im(eps) > 0 means absorption).

## Reference table

| Model | Parameters | Formula |
|---|---|---|
| Cauchy | A, B, C | n = A + B/λ² + C/λ⁴ |
| Sellmeier | Am, En, P, Einf | n² − 1 = Σ Am·λ²/(λ² − En²) (P=0 simple, 1=resonant) |
| Lorentz | Am, Br, En, Einf | ε(ω) = Einf + Am·ω_p / [(En² − ω²) − i·Br·ω] |
| Gauss | Am, Br, En, Einf | Same shape as Lorentz with Gaussian broadening |
| TaucLorentz | Am, C, En, Eg, Einf | Tauc-Lorentz joint band-edge model |
| Drude | wp, gamma, einf | ε(ω) = einf − ω_p² / (ω² + i·γ·ω) |

Wavelength unit: nm (input). Energy unit: eV (used internally via 1240/λ).

## Cauchy

The simplest model. n is real (no absorption).

```python
from se_ellipsometry.core.dispersion import build_dispersion, DISPERSION_PRESETS
print(DISPERSION_PRESETS["Cauchy"])
# {'A': (1.4573, (1.0, 3.0)), 'B': (2.4e-3, (-0.5, 0.5)), 'C': (9.8e-5, (-0.1, 0.1))}
```

## Lorentz

The most common for dielectric interband transitions:

```
ε(ω) = Einf + Σ_n Am_n · ω_p / [(En_n² − ω²) − i · Br_n · ω]
```

For a single oscillator:
- Am  ∈ (0, 200)   — oscillator strength
- Br  ∈ (0.001, 5) — broadening (eV)
- En  ∈ (0.1, 10)  — centre energy (eV)
- Einf ∈ (0.5, 10)  — high-frequency background

A Lorentz peak's amplitude (height of ε2 at resonance) is roughly `Am / Br`.
Its FWHM is `Br`.

## Drude

Free-electron response. Used for metals and doped semiconductors.

```
ε(ω) = einf − ω_p² / (ω² + i · γ · ω)
```

- wp ∈ (0.1, 30)   — plasma frequency (eV)
- gamma ∈ (0.001, 5) — scattering rate (eV)
- einf ∈ (0.5, 20)  — high-frequency background

## Custom CombinedDispersion

Sums several dispersion contributions:

```python
from se_ellipsometry.core.dispersion import CombinedDispersion, Drude, Lorentz, build_dispersion
combined = CombinedDispersion([
    build_dispersion("Drude"),       # metallic background
    build_dispersion("Lorentz"),     # + one interband transition
])
```

The combined complex N is the linear sum of the sub-dispersions' complex
N (so they add as `n + ik`, not as `eps` — important when fitting
ε2 spectra).

## Time convention

All models use `exp(-i*omega*t)`. This means:
- Im(eps) > 0 for absorbing materials
- Im(n) > 0 (= k in n + ik convention)
- `bare_substrate_predict` returns `Delta` in the refellips convention
  (WVASE-style), tested to match `refellips.ReflectModelSE` to < 1e-12 deg
  on bare-substrate synthetic data.