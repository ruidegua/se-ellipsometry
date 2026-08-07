# Tutorials & User Guide

> A practical, end-to-end guide to `se-ellipsometry`: what it does, how to
> install it, and how to use it from Python or the GUI.

If you only have five minutes, read **[§1 What it does](#1-what-it-does)**
and then jump to the **[Quick start](#3-quick-start)** that matches your
task (synthesize → invert → analyze).

---

## Table of contents

1. [What it does](#1-what-it-does)
2. [When to use it](#2-when-to-use-it)
3. [Quick start](#3-quick-start)
   - [3.1 Generate Ψ, Δ from a known stack](#31-generate-ψ-δ-from-a-known-stack)
   - [3.2 Invert Ψ, Δ → n, k, ε](#32-invert-ψ-δ--n-k-ε)
   - [3.3 Fit Ψ, Δ → recover oscillator params](#33-fit-ψ-δ--recover-oscillator-params)
   - [3.4 Fit ε(ω) with oscillators (analytic)](#34-fit-εω-with-oscillators-analytic)
   - [3.5 Use the GUI](#35-use-the-gui)
   - [3.6 Use the CLI](#36-use-the-cli)
4. [Installation](#4-installation)
5. [Requirements](#5-requirements)
6. [Download](#6-download)
7. [Install](#7-install)
8. [Quick sanity check](#8-quick-sanity-check)
9. [Where things live](#9-where-things-live)
10. [GUI tour](#10-gui-tour)
11. [CLI reference](#11-cli-reference)
12. [Python API: end-to-end example](#12-python-api-end-to-end-example)
13. [CSV conventions](#13-csv-conventions)
14. [Troubleshooting](#14-troubleshooting)
15. [Where to go next](#15-where-to-go-next)

---

## 1. What it does

`se-ellipsometry` is a Python package + Tk GUI for **spectroscopic
ellipsometry**: given the complex reflectance ratio
`ρ = tan Ψ · exp(i Δ)`, it can

- **synthesize** (Ψ, Δ) for an arbitrary multi-layer stack at one or
  more angles of incidence (AOI),
- **invert** measured (Ψ, Δ) to (n, k) and (ε₁, ε₂) for bare substrates,
- **fit** measured (Ψ, Δ) to recover oscillator parameters
  (Lorentz / Gauss / TaucLorentz / Drude / Cauchy / Sellmeier),
- **fit ε(ω)** directly with multiple oscillators, including
  refractiveindex-DB lookups for substrate materials,
- **mix** materials with Maxwell-Garnett / Bruggeman / Linear EMA,
- **import / export** stacks from / to CSV and YAML.

Both a programmatic Python API and an interactive notebook-style GUI
are shipped.

| Capability                                   | Python | GUI |
| ------------------------------------------- | | |
| Multi-layer stacks (substrate + N + ambient)| ✓ | ✓ |
| Per-layer RI: CSV / model / DB / EMA mix    | ✓ | ✓ |
| Analytic dispersion × 6 kinds (sum)        | ✓ | ✓ |
| EMA mixing (MG / Bruggeman / Linear)        | ✓ | ✓ |
| Generate (Ψ, Δ) at multiple AOIs            | ✓ | ✓ |
| Analytic (Ψ, Δ) → n, k, ε inversion          | ✓ | ✓ |
| ε(ω) fit (sum of oscillators)               | ✓ | ✓ |
| (Ψ, Δ) fit with multi-start least-squares    | ✓ | ✓ |
| Fast batched residuals (~250× vs refellips) | ✓ | ✓ |
| 1-σ error estimates                          | ✓ | ✓ |
| Layer-stack diagram export (PNG/PDF)         |   | ✓ |

The package replaces two previously-standalone GUIs:
`SE_DataGenerator` (synthesis + multi-layer + multi-AOI + EMA) and
`SE_GUIFit` (fitting + inversion + ε₂ fit + bare-sub workflow). See
[`ARCHITECTURE.md`](ARCHITECTURE.md) for module-by-module provenance
and [`CODE_MAP.md`](../CODE_MAP.md) for the function-by-function
mapping from the legacy scripts.

---

## 2. When to use it

Use `se-ellipsometry` when you want to

- simulate or fit (Ψ, Δ) for **layered thin-film stacks** (SiO₂ on Si,
  Drude metal + Lorentz correction, TCO on glass, …),
- use **refractiveindex-DB materials** as model substrates without
  writing your own n,k interpolation,
- fit **sum-of-oscillators** directly to inverted ε(ω) to extract
  physical parameters (resonance energy En, amplitude Am, broadening Br,
  …),
- avoid the **refellips Python loop** that costs ~80 ms / forward
  evaluation — the bundled fast path is ~250× faster for the common
  bare-substrate + analytic-dispersion case.

For everything else (general optics simulations, transfer-matrix
without an oscillator model, TMM for non-ellipsometry applications),
look at `refnx`, `refellips`, or `tmm` directly.

---

## 3. Quick start

Pick the section that matches your immediate task.

### 3.1 Generate Ψ, Δ from a known stack

```python
import numpy as np
from se_ellipsometry import (
    Layer, Structure, layer_air, layer_substrate,
    generate,
)

# 1. Build a 3-layer stack: Si substrate / SiO2 film / air
sub = layer_substrate(source="model")
sub.dispersion_models[0].kind = "Cauchy"
sub.dispersion_models[0].param_dict["A"].value = 3.5

film = Layer(name="SiO2", source="model")
film.dispersion_models[0].kind = "Cauchy"
film.dispersion_models[0].param_dict["A"].value = 1.46
film.thickness = 200.0  # Angstrom

stack = Structure([sub, film, layer_air()])

# 2. Synthesize (Ψ, Δ) at 4 AOIs, 300..800 nm
wl, psi, delta = generate(stack, aoi=[60, 65, 70, 75], wl_nm=(300, 800))
print(f"Generated: {wl.shape[0]} wavelengths × {psi.shape[1]} AOIs")
# Generated: 201 wavelengths × 4 AOIs
```

See [`examples/gen_3layer_sio2_si.py`](../examples/gen_3layer_sio2_si.py)
for a runnable example.

### 3.2 Invert Ψ, Δ → n, k, ε

```python
from se_ellipsometry.optics import invert_single, nk_to_epsilon

# Single (Ψ, Δ) column at 70 deg
n, k = invert_single(psi[:, 2], delta[:, 2], aoi=70)
eps1, eps2 = nk_to_epsilon(n, k)
```

Notes:

- The inversion is **analytic** (Fresnel two-medium) so it expects a
  bare-substrate measurement. With a film present the result is a
  "pseudo n, k" -- useful as a sanity check, not as a fit.
- The Delta sign convention is auto-detected; if more than ~30 % of
  reconstructed k come out negative, the data are refnx-flipped and the
  function flips back internally.

See [`examples/invert_bare_substrate.py`](../examples/invert_bare_substrate.py).

### 3.3 Fit Ψ, Δ → recover oscillator params

```python
from se_ellipsometry.fitting import fit

result = fit(wl, psi[:, 2], delta[:, 2], stack, vary_thickness=True)
print(result.summary())
```

`result` is a `FitResult` with:

- `rmse_psi`, `rmse_delta`, `chi2_red`, `nfev`, `n_vary`
- `param_info` — list of `{name, param, value}` for every varying parameter
- `param_err` — 1-σ standard deviation per varying parameter

For global optimization on hard landscapes, use `fit_de` (differential
evolution) instead of `fit`. See [`docs/fitting.md`](fitting.md) for the
full FitResult schema and the multi-start tuning knobs.

### 3.4 Fit ε(ω) with oscillators (analytic)

Once you have inverted (n, k) → ε(ω), you can fit a sum of oscillators
directly. This is the "ε₂ fit" workflow used to extract Lorentz / Drude
parameters from a bare substrate.

```python
from se_ellipsometry.optics import fit_models_to_epsilon

# Initial guesses; supported kinds: Lorentz, Gauss, TaucLorentz,
# Drude, Cauchy, Sellmeier.
models = [
    {"kind": "Drude",
     "params": {"wp": {"value": 9.0}, "gamma": {"value": 0.1},
                "einf": {"value": 1.5}}},
    {"kind": "Lorentz",
     "params": {"Am": {"value": 2.0}, "Br": {"value": 0.25},
                "En": {"value": 2.5}, "Einf": {"value": 1.0}}},
]

# joint fit on ε₁ + ε₂ (mode='eps' = direct sum, 'n_complex' = sum n+ik
# then square -- matches refellips convention).
result = fit_models_to_epsilon(wl, eps1_data, eps2_data, models=models,
                               target="both", combination_mode="n_complex")
print("Models:", result["models"])        # refnxell instances with fitted params
print("Fit RMSE:", result["chi2_red"])
```

The fit-epsilon dialog in the GUI ([§10 GUI tour](#10-gui-tour)) wraps
this with a live preview and a one-click "Apply to substrate" that
copies the fitted oscillators back into the stack.

### 3.5 Use the GUI

```bash
se-ellipsometry                 # GUI default (Generate + Fit tabs)
# or
python -m se_ellipsometry
```

The window starts maximized; a left column holds Tools / Data / Model
panels, the right column holds Fit / Plot / Results / Log. See
[§10 GUI tour](#10-gui-tour) for the full layout.

### 3.6 Use the CLI

For headless batch runs you can drive the package from a shell:

```bash
# Generate (Ψ, Δ) from a YAML stack and write to CSV
python -m se_ellipsometry gen \
    --stack examples/stack_3layer.yaml \
    --aoi 60,65,70,75 --wl 300,800 \
    --out synth.csv

# Fit a measured (Ψ, Δ) CSV against an initial YAML stack
python -m se_ellipsometry fit \
    --data measured.csv --stack examples/stack_3layer.yaml \
    --out result.json --n-starts 5
```

See [§11 CLI reference](#11-cli-reference) for the full subcommand set.

---

## 4. Installation

```bash
# From a clone (development install, recommended for trying the latest)
git clone https://github.com/ruidegua/se-ellipsometry.git
cd se-ellipsometry
pip install -e ".[dev]"

# Runtime + GUI only (smaller)
pip install -e ".[gui]"

# Runtime only (no GUI / no dev tooling)
pip install .
```

The package ships as `se-ellipsometry` (PyPI name) and is importable as
`se_ellipsometry` (Python module name).

---

## 5. Requirements

### Python

- **Python ≥ 3.10** (CI-tested on 3.10, 3.11, 3.12).

### OS

- Windows, macOS, Linux.

### Runtime dependencies (installed automatically)

| Package          | Version   | Notes                                    |
| ---------------- | --------- | ---------------------------------------- |
| `numpy`          | ≥ 1.22    |                                          |
| `scipy`          | ≥ 1.10    |                                          |
| `matplotlib`     | ≥ 3.6     |                                          |
| `refnx`          | ≥ 0.1.32  | refnx.Parameter + scatterers             |
| `refellips`      | ≥ 0.0.6   | Lorentz / Gauss / Cauchy / Sellmeier …   |
| `refractiveindex`| ≥ 1.0.4   | DB substrate library                     |
| `pandas`         | ≥ 1.5     |                                          |

### Optional

- `tkinter` — ships with CPython on Windows and macOS; on Linux install
  `python3-tk` separately (e.g. `sudo apt install python3-tk`).
- `pyyaml` — only required if you use the YAML-based CLI.

### Dev (only needed if you run the test suite or contribute)

- `pytest ≥ 7.3`
- `pytest-cov ≥ 4.1`
- `ruff ≥ 0.1`

### Hardware

- No GPU. The bundled fast residual path is ~250× faster than a plain
  refellips loop but is still pure NumPy; a typical fit on a 200-point
  spectrum with 5 varying parameters runs in <1 s on a modern laptop.
- 1 GB free for the optional `refractiveindex` database (downloaded
  on first use, ~46 MB extracted).

---

## 6. Download

There are three ways to get the source.

### GitHub clone (recommended)

```bash
git clone https://github.com/ruidegua/se-ellipsometry.git
cd se-ellipsometry
```

### Download as ZIP

Visit <https://github.com/ruidegua/se-ellipsometry> → green **Code** button
→ **Download ZIP**. Unpack anywhere.

### `pip install` from PyPI (when published)

```bash
pip install se-ellipsometry
```

The PyPI name is `se-ellipsometry`; the import name is `se_ellipsometry`.

---

## 7. Install

### Development install (editable, recommended)

```bash
git clone https://github.com/ruidegua/se-ellipsometry.git
cd se-ellipsometry

# Create / activate a fresh venv (any Python 3.10+ venv works)
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows (PowerShell: .venv\Scripts\Activate.ps1)

# Editable install with GUI + dev tooling
pip install -e ".[dev]"
```

### Per-platform notes

- **Windows**: `tkinter` is bundled with the official python.org
  installer. No extra step needed.
- **macOS**: same. If using Homebrew Python (`brew install python-tk@3.x`),
  the tk bindings come with it.
- **Linux (Debian / Ubuntu)**: `sudo apt install python3-tk` before
  `pip install`.
- **Conda**: `conda install -c conda-forge tk` then `pip install -e ".[dev]"`.

### Optional: refractiveindex database

The `refractiveindex` package downloads the materials DB on first use
(~46 MB extracted to `~/.refractiveindex.info-database/`). If you plan
to use `layer_db(...)` or the `refractiveindex_db` adapter, run the
provided example once to trigger the download:

```bash
python -c "from refractiveindex import RefractiveIndexMaterial; print('OK')"
```

---

## 8. Quick sanity check

Once installed, verify the package is wired correctly:

```bash
python -c "
from se_ellipsometry import Layer, Structure, generate, fit, invert
from se_ellipsometry.optics import fit_models_to_epsilon
print('se_ellipsometry imports OK')
"

# Run the full test suite (skip GUI / slow tests if you don't have Tk)
pytest tests -q -m 'not gui and not slow'

# Or run the test suite including GUI
pytest tests -q
```

Expected: 130+ tests passing in <30 s.

---

## 9. Where things live

```
se-ellipsometry/
├── src/se_ellipsometry/
│   ├── core/         # Layer, Structure, dispersion models, EMA
│   ├── io/           # CSV (Ψ,Δ), refractiveindex DB adapter, oscillator CSV
│   ├── optics/       # Forward (Ψ,Δ), inversion, ε(ω) + ε₂ fit
│   ├── fitting/      # Multi-start optimizer, batched residuals, results
│   ├── gui/          # Tk notebook: Generate tab + Fit tab
│   └── cli/          # python -m se_ellipsometry
├── tests/            # pytest; ~175 tests (Phase 0..6 + CSV)
├── examples/         # Runnable walkthroughs
│   ├── gen_3layer_sio2_si.py
│   ├── invert_bare_substrate.py
│   ├── fit_lorentz_substrate.py
│   └── cross_tool_workflow.py
├── docs/             # Architecture, fitting, inversion, dispersion, …  (you are here)
├── pyproject.toml
└── README.md
```

For the module-by-module responsibilities and dependency rules, see
[`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## 10. GUI tour

Launch with:

```bash
se-ellipsometry
# or
python -m se_ellipsometry
```

The window opens **maximized**. There are two tabs in the top notebook:
**Generate** (build stacks, synthesize Ψ, Δ) and **Fit** (load CSV, build
model, fit, inspect). The Generator and Fitter tabs share a common layout:
left column has the model panels, right column has the action panels.

### Generate tab

| Region        | What you do                                                                                                  |
| ------------- | ------------------------------------------------------------------------------------------------------------ |
| **Stack**     | Pick substrate / middle-layer RI source: CSV / **model** / DB / mixed. Add oscillators + set value / vary / bounds. |
| **Plot**      | Live n(λ), k(λ), ε(λ) spectra updated as you edit.                                                            |
| **Diagram**   | A vertical stack-diagram (substrate hatched). Light arrow shows the AOI. Exportable to PNG/PDF.                 |
| **Generate**  | Run forward model → write (Ψ, Δ) to CSV.                                                                      |

Export produces a **4-column CSV** (wavelength_nm, aoi_deg, psi_deg,
delta_deg) — see [§13 CSV conventions](#13-csv-conventions).

### Fit tab

| Region     | What you do                                                                                                   |
| ---------- | ------------------------------------------------------------------------------------------------------------- |
| **Tools**  | Invert (Ψ, Δ) → n, k, ε. Fit analytic inverted ε. Show ε(ω) spectrum.                                          |
| **Data**   | Load measured (Ψ, Δ) CSV. Toggle x-axis (λ / E).                                                                 |
| **Model**  | Stack + oscillator cards. **Import oscillators (CSV)** button replays oscillators exported from ε-fit dialog. |
| **Fit**    | `Fit` / `Fit (DE)`. `Reset`, `Cache`, `Restore`. Multi-starts + Fast-fit checkbox.                            |
| **Plot**   | 4 subplots: Ψ / Δ / residual Ψ / residual Δ.                                                                  |
| **Results** | Structured table grouped by `(layer, kind, osc_idx)`; 1-σ errors; verdict.                                |
| **Log**    | Plain-text log of every action.                                                                              |

### Fit analytic inverted ε dialog

Accessible via **Tools → Fit analytic inverted ε**. The layout:

- **Left**: a stack of oscillator cards (Lorentz / Drude / Cauchy / Gauss
  / TaucLorentz / Sellmeier) with **Export CSV / Import CSV** buttons.
- **Middle**: live preview (eps2 / eps1 / residual). When
  `Combination = n_complex` is selected, the live sum matches what the
  Fit button will later compute.
- **Right**: fit result + controls (target, combination, Fit, Apply to
  substrate, Close).

**eps2 rubber-band zoom:** click **Box zoom ε2**, then click-and-drag
on the top panel to draw a rectangle. The x-axis zooms to that range
*only* on the eps2 panel — eps1 and residual are visually preserved
so you can inspect a peak without losing the wider context.
**Reset ε2 zoom** restores autoscale + re-aligns the three subplots.

### Refractiveindex DB substrates

In the model picker, choose **DB** for any non-ambient layer. Pick a
shelf → book → page from the dropdowns; the package pulls the n, k
table from `refractiveindex` and feeds it into the forward model. The
DB range warning ([`optics.db_warnings`](api.md)) flags wavelengths
outside the DB's validity range.

---

## 11. CLI reference

The CLI mirrors the GUI for batch / headless workflows. Top-level
dispatch:

```text
python -m se_ellipsometry              # GUI default
python -m se_ellipsometry gui          # explicit GUI
python -m se_ellipsometry gen          # synthesize (Ψ, Δ)
python -m se_ellipsometry fit          # fit (Ψ, Δ)
```

### `gen` -- synthesize Ψ, Δ

```bash
python -m se_ellipsometry gen \
    --stack stack.yaml \            # multi-layer YAML (required)
    --aoi 60,65,70,75 \             # comma-separated AOIs (default: 70)
    --wl 300,800 \                  # wavelength range nm (default: 400,800)
    --n-points 200 \                # number of wavelength samples (default: 200)
    --out synth.csv                 # output CSV (required)
```

Example YAML (`stack.yaml`):

```yaml
layers:
  - name: Si
    is_substrate: true
    source: model
    kind: Cauchy
    params: {A: 3.5, B: 0.0, C: 0.0}
  - name: SiO2
    source: model
    kind: Cauchy
    thickness_ang: 200.0
    params: {A: 1.46, B: 0.0, C: 0.0}
  - name: air
    is_ambient: true
```

### `fit` -- fit a (Ψ, Δ) CSV

```bash
python -m se_ellipsometry fit \
    --data measured.csv \           # measured (Ψ, Δ) CSV (required)
    --stack initial.yaml \          # initial model YAML (required)
    --out result.json \             # output JSON results (required)
    --n-starts 5 \                  # multi-start count (default: 5)
    --fast \                        # use the 250x fast path (default on)
    --no-fast                       # fall back to refellips
    --de                            # use differential evolution instead
```

Output JSON contains the full `FitResult` (RMSE, params, errors,
verdict).

---

## 12. Python API: end-to-end example

This combines generate → save → invert → load → fit in one script. It
mirrors [`examples/cross_tool_workflow.py`](../examples/cross_tool_workflow.py).

```python
"""Generate Ψ, Δ -> save CSV -> read CSV -> invert -> fit epsilon."""
from pathlib import Path

import numpy as np

from se_ellipsometry import (
    Layer, Structure, layer_air, layer_substrate, fit, generate, invert,
)
from se_ellipsometry.io.csv_io import read_se_csv, write_se_csv
from se_ellipsometry.optics import (
    detect_delta_convention, fit_models_to_epsilon, nk_to_epsilon,
)

# ----- 1. Generate -----
sub = layer_substrate(source="model")
sub.dispersion_models[0].kind = "Cauchy"
sub.dispersion_models[0].param_dict["A"].value = 3.5
stack = Structure([sub, layer_air()])

wl, psi, delta = generate(stack, aoi=70.0, wl_nm=(400, 800))

# ----- 2. Save -----
csv_path = Path("synth.csv")
aoi_arr = np.full_like(wl, 70.0)
write_se_csv(csv_path, wl, aoi_arr, psi[:, 0], delta[:, 0])

# ----- 3. Load + invert -----
arr = read_se_csv(csv_path)
wl_, psi_, delta_, aoi_ = arr[:, 0], arr[:, 2], arr[:, 3], arr[:, 1]
n, k = invert(psi_, delta_, aoi=aoi_[0])

# ----- 4. Fit oscillators -----
eps1, eps2 = nk_to_epsilon(n, k)
result = fit_models_to_epsilon(
    wl_, eps1, eps2,
    models=[
        {"kind": "Lorentz",
         "params": {"Am": {"value": 2.0}, "Br": {"value": 0.25},
                    "En": {"value": 2.0}, "Einf": {"value": 1.0}}},
    ],
    target="both", combination_mode="n_complex",
)
print("Fitted models:", result["models"])
```

---

## 13. CSV conventions

### (Ψ, Δ) data CSV (`io.csv_io.write_se_csv` / `read_se_csv`)

The generator exports and the fitter reads a 4-column CSV:

```
# Wavelength(nm), AOI(deg), Psi(deg), Delta(deg)
400.000000  70.000000  32.451234  143.567890
410.000000  70.000000  32.012345  142.789012
...
```

- Whitespace-separated (`csv_io` auto-detects commas too).
- `#`-prefixed comment lines are accepted and preserved by `read_se_csv`.
- 5-column variants with leading `Energy(eV)` are auto-detected.

### Oscillator CSV (`io.csv_oscillators.write_oscillators_csv` / `read_oscillators_csv`)

Long-format schema (one row per oscillator parameter):

```
model_idx,kind,pname,value,vary,lb,ub
1,Drude,wp,8.5,True,0.1,100.0
1,Drude,gamma,0.05,True,0.001,10.0
1,Drude,einf,1.0,False,0.5,20.0
2,Lorentz,Am,5.0,True,0.001,200.0
2,Lorentz,Br,0.25,True,0.005,10.0
2,Lorentz,En,2.0,True,0.05,15.0
2,Lorentz,Einf,1.0,False,0.5,20.0
```

- `model_idx` is 1-based (matches the legacy `Lorentz1`, `Drude2` naming).
- `vary` accepts `True`/`False` / `1`/`0` / `yes`/`no` on read.
- Bounds may be either plain `(lb, ub)` tuples or refnx `Interval`s.

This is what the **Fit analytic inverted ε** dialog's **Export CSV**
button writes, and what the main panel's **Import oscillators (CSV)**
button reads to populate the substrate.

---

## 14. Troubleshooting

| Symptom                                                         | Likely cause                                                              | Fix                                                                                     |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `ImportError: No module named se_ellipsometry`                    | not installed                                                             | `pip install -e .` from the repo root                                                  |
| `ModuleNotFoundError: No module named 'tkinter'` (Linux)         | tkinter not installed                                                      | `sudo apt install python3-tk`                                                          |
| GUI opens but a (Ψ, Δ) plot shows NaN                            | wrong CSV format (e.g. comma vs space, wrong column count)                | check `head -5 data.csv`; see [§13](#13-csv-conventions)                               |
| `KeyError: 'DrudeSE'` in fit-ε dialog                            | legacy SE_GUIFit had a `DrudeSE` refnx class; package normalizes the name | upgraded to ≥ 0.1.0 — already fixed                                                    |
| `IndexError: list index out of range` when calling `fit_models_to_epsilon2` with empty oscillators | | add at least one oscillator card before clicking Fit                       |
| ε-fit residual is huge (RMSE >> 1)                              | wrong target (eps2 vs eps1 vs joint) or wrong sign on Δ                    | try `target='both'`; check `sign_corrected` in the inversion cache                       |
| Fit converges to local minimum (oscillator values unchanged)     | bad initial values or bounds too narrow                                   | widen bounds via `DispersionModel.param_dict[p].bounds`, increase `multi_start`        |
| `refractiveindex` DB throws "shelve not found"                  | DB not downloaded                                                         | run once: `python -c "import refractiveindex; refractiveindex.RefractiveIndexMaterial"`|
| Multi-oscillator sync wrong after fit (one osc overwrites another) | older package version                                                     | upgrade — fixed in commit `b7ffbdd` (param name carries `osc_idx`)                    |
| GUI dialog opens maximized but is partly off-screen              | display resolution smaller than 1400×900                                  | drag the window or change display scale; the layout only needs ~ 1100 px wide          |

---

## 15. Where to go next

- **`docs/api.md`** — full module-level API reference.
- **`docs/ARCHITECTURE.md`** — layered design + dependency rules + data flow.
- **`docs/fitting.md`** — full `FitResult` schema and the multi-start tuning knobs.
- **`docs/inversion.md`** — analytic two-medium inversion; Delta sign detection; bare-sub vs film.
- **`docs/dispersion_models.md`** — Cauchy / Sellmeier / Lorentz / Gauss / TaucLorentz / Drude: parameters, units, defaults, examples.
- **`docs/ema_methods.md`** — Maxwell-Garnett / Bruggeman / Linear EMA mixing; when each is appropriate.
- **`docs/ROADMAP.md`** — phased extraction log + future plans (CLI extras, post-1.0 cleanup).
- **`examples/`** — `gen_3layer_sio2_si.py`, `invert_bare_substrate.py`,
  `fit_lorentz_substrate.py`, `cross_tool_workflow.py`.
- **GitHub**: <https://github.com/ruidegua/se-ellipsometry> — issue
  tracker for bugs / feature requests.