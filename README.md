# se-ellipsometry

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Alpha](https://img.shields.io/badge/status-alpha-orange.svg)](#status)

Generate, invert and fit **spectroscopic ellipsometry** (Ψ, Δ) data — both as a Python package and as a Tk GUI.

## Features

| Capability | API | GUI |
|---|---|---|
| Build multi-layer stacks (substrate + N middle + ambient) | `core.Layer`, `core.Structure` | ✅ |
| Per-layer RI source: CSV / analytic model / refractiveindex DB / EMA | `Layer.from_*()` | ✅ |
| Analytic dispersion: Cauchy, Sellmeier, Lorentz, Gauss, TaucLorentz, Drude (sum) | `core.dispersion` | ✅ |
| EMA mixing: Maxwell-Garnett, Bruggeman, Linear | `core.ema` | ✅ |
| Multi-AOI Ψ, Δ spectra | `optics.generate` | ✅ |
| Layer-stack diagram export (PNG/PDF) | — | ✅ |
| n, k / ε spectra | `optics.layer_epsilon` | ✅ |
| DB range warning (defense in depth) | `io.db_warnings` | ✅ |
| Analytic Ψ,Δ → n,k,ε inversion (bare-sub) | `optics.invert` | ✅ |
| ε2 / ε1 / joint ε fit (Lorentz/Gauss/TaucLorentz) | `optics.fit_epsilon*` | ✅ |
| Multi-start least-squares fit of Ψ,Δ | `fitting.fit` | ✅ |
| Fast batched residuals (~250× speedup vs refellips loop) | `fitting.batched_residuals` | ✅ |
| 1-σ error estimates, structured results table | `fitting.results` | ✅ |

## Installation

```bash
# From a clone (development install)
git clone https://github.com/ruidegua/se-ellipsometry.git
cd se-ellipsometry
pip install -e ".[dev]"

# Or just runtime deps + GUI
pip install -e ".[gui]"
```

Requires Python ≥ 3.10. Tkinter ships with CPython on Windows/macOS; on Linux
install `python3-tk` separately.

## Quick start

### As a Python package

```python
import numpy as np
from se_ellipsometry import Layer, Structure, Lorentz, generate, fit, invert

# 1. Build a 3-layer stack
stack = Structure([
    Layer.model(Lorentz(Am=2.0, Br=0.5, En=3.0), thickness_ang=200.0),  # film
    Layer.db("main", "Si", "Aspnes"),                                   # substrate
    Layer.air(),                                                          # ambient
])

# 2. Generate Ψ, Δ at multiple AOIs
wl, psi, delta = generate(stack, aoi=[60, 65, 70, 75], wl_nm=(300, 800))

# 3. Analytic inversion (bare-sub only — add a film and you get pseudo n,k)
n, k = invert(psi[:, 2], delta[:, 2], aoi=70)

# 4. Fit a multi-layer model
result = fit(wl, psi, delta, stack, vary_thickness=True)
print(result.summary())
```

### As a GUI

```bash
se-ellipsometry           # opens notebook with Generate + Fit tabs
# or
python -m se_ellipsometry
```

## Project status

**Alpha.** Under active development. Breaking changes possible until 1.0.

The current package skeleton tracks the integration of two previously-standalone
GUIs:

- `SE_DataGenerator` (v0.9) — synthesis + multi-layer + multi-AOI + EMA
- `SE_GUIFit` (v0.9.8) — fitting + inversion + ε2 fit + bare-sub workflow

See `CODE_MAP.md` for the function-by-function provenance of every module,
and `CHANGELOG.md` for the migration log.

## Architecture

```
src/se_ellipsometry/
├── core/        Layer, Structure, dispersion models, EMA
├── io/          CSV, refractiveindex DB adapter, presets
├── optics/      Forward model, inversion, ε(ω) + ε2 fit
├── fitting/     Multi-start optimizer, batched residuals, results
├── gui/         Tk notebook: Generate tab + Fit tab
└── cli/         python -m se_ellipsometry
```

## Documentation

| Doc                                              | What it covers                                                          |
| ------------------------------------------------ | ----------------------------------------------------------------------- |
| **[tutorials.md](docs/tutorials.md)**            | **Start here.** End-to-end install + Python / GUI / CLI walkthrough.    |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md)          | Layered design, dependency rules, data flow.                            |
| [api.md](docs/api.md)                            | Module-by-module API reference.                                          |
| [fitting.md](docs/fitting.md)                    | `FitResult` schema, multi-start knobs, fast vs DE path.                 |
| [inversion.md](docs/inversion.md)                | Analytic Ψ,Δ → n,k,ε inversion; Δ-sign detection; bare-sub vs film.    |
| [dispersion_models.md](docs/dispersion_models.md)| Cauchy / Sellmeier / Lorentz / Gauss / TaucLorentz / Drude reference.   |
| [ema_methods.md](docs/ema_methods.md)            | Maxwell-Garnett / Bruggeman / Linear mixing.                           |
| [ROADMAP.md](docs/ROADMAP.md)                    | Phased extraction log + post-1.0 plans.                                |

## License

MIT — see [LICENSE](LICENSE).