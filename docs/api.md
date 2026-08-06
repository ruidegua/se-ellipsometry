# API reference

Phase 5: full module-level API. For top-level convenience re-exports, see
the package `__init__.py`.

## Top-level

```python
from se_ellipsometry import (
    # core
    Layer, Structure, DispersionModel,
    Drude, CombinedDispersion,
    Cauchy, Sellmeier, Lorentz, Gauss, TaucLorentz,
    layer_air, layer_substrate, layer_csv, layer_model,
    Range, energy_to_wavelength, wavelength_to_energy,
    EMA_METHODS, make_mixed_layer,
    # optics
    generate, forward_psi_delta,
    invert_single, invert_dataframe,
    detect_delta_convention, nk_to_epsilon, epsilon_to_nk,
    layer_epsilon, model_epsilon, stack_overall_epsilon,
    fit_lorentz_to_epsilon2, fit_model_to_epsilon2,
    fit_models_to_epsilon, fit_models_to_epsilon1,
    fit_models_to_epsilon2, fit_models_to_epsilon_both,
    check_db_ranges,
    # fitting
    fit, fit_de, FitResult,
    can_use_batched, bare_substrate_predict, bare_substrate_residuals,
    collect_varying_params, multi_start_least_squares,
    # io
    HAS_RII, scan_database,
)
```

## `se_ellipsometry.core`

### `core.dispersion`

| Symbol | Type | Description |
|---|---|---|
| `Drude` | class | Drude free-electron dispersion (custom) |
| `CombinedDispersion` | class | Sum of N dispersions |
| `Cauchy` / `Sellmeier` / `Lorentz` / `Gauss` / `TaucLorentz` | class | re-exports from refellips.dispersion |
| `DISPERSION_KINDS` | list[str] | Names of preset dispersions |
| `DISPERSION_PRESETS` | dict | Default param values + bounds per kind |
| `build_dispersion(kind, param_overrides=None)` | factory | Build a dispersion with defaults |
| `default_params_for(kind)` | helper | `{pname: (value, vary)}` |
| `possibly_create(val, name, bounds)` | helper | Wrap a float as refnx.Parameter |

### `core.layer`

| Symbol | Type | Description |
|---|---|---|
| `Layer` | class | Pure-data thin-film layer |
| `DispersionModel` | class | One analytic dispersion with refnx.Parameter dict |
| `layer_air()` | factory | Ambient layer (n=1, k=0) |
| `layer_substrate(source='model')` | factory | Semi-infinite substrate |
| `layer_csv(path, name='CSV')` | factory | Layer from a CSV file |
| `layer_model(dispersion, thickness_ang=..., name=...)` | factory | Layer from one pre-built dispersion |

### `core.structure`

| Symbol | Type | Description |
|---|---|---|
| `Structure` | class | Multi-layer stack; `[sub, ..., amb]` order |
| `Range` | dataclass | Bidirectional wl ↔ E sync with recursion guard |
| `energy_to_wavelength(e_min, e_max)` | function | E range → wl range |
| `wavelength_to_energy(wl_min, wl_max)` | function | wl range → E range |

### `core.ema`

| Symbol | Type | Description |
|---|---|---|
| `EMA_METHODS` | tuple[str, ...] | `('linear', 'maxwell-garnett', 'bruggeman')` |
| `init_mixed(parent, a_source='model', b_source='model', vf_B=0.30)` | function | Initialize parent.sub_a / sub_b |
| `make_mixed_layer(sub_a, sub_b, vf_B, ...)` | factory | Convenience: build a complete mixed Layer |
| `build_mixed_slab(parent)` | function | Build MixedSlabSE from a mixed parent |
| `compute_nk_mixed(parent, wl_nm, ema='linear')` | function | n, k of a mixed layer |

## `se_ellipsometry.io`

| Symbol | Type | Description |
|---|---|---|
| `read_se_csv(path)` | function | Read 4- or 5-column CSV (auto-detect) |
| `write_se_csv(path, wl, aoi, psi, delta, energy_eV=None)` | function | Write 4-col (default) or 5-col CSV |
| `export_dat(path, wl, aoi, psi, delta)` | function | Write tab/space-delimited 4-col DAT |
| `scan_database(db_root=None)` | function | Walk refractiveindex DB tree |
| `DBRIAdapter(mat, name='DB')` | class | Wrap RefractiveIndexMaterial as ScattererSE |
| `HAS_RII` | bool | True if refractiveindex package installed |
| `DISPERSION_PRESETS` / `DISPERSION_KINDS` / `MODEL_PARAM_SPECS` | dict / list / dict | Re-exports from core.dispersion |

## `se_ellipsometry.optics`

| Symbol | Type | Description |
|---|---|---|
| `invert_single(psi, delta, aoi, n_ambient=1.0)` | function | Bare-substrate inversion; returns (n, k, eps1, eps2) |
| `invert_dataframe(psi, delta, aoi, ...)` | function | Invert arrays → pandas DataFrame |
| `detect_delta_convention(psi, delta)` | function | Auto-detect Δ sign convention |
| `nk_to_epsilon(n, k)` / `epsilon_to_nk(eps1, eps2)` | function | Round-trip helpers |
| `model_epsilon(model, wl_nm)` | function | (eps1, eps2, n, k) from a dispersion |
| `layer_epsilon(layer, wl_nm, ema='maxwell-garnett')` | function | Per-layer eps |
| `stack_overall_epsilon(structure, wl_nm, weight_by_thickness=True)` | function | Weighted-average eps for a stack |
| `fit_lorentz_to_epsilon2(wl, eps2_data)` | function | Fit one Lorentz to eps2 |
| `fit_model_to_epsilon2(kind, wl, eps2_data)` | function | Dispatch to fit_<kind>_to_epsilon2 |
| `fit_models_to_epsilon{1,2,both}(wl, eps_data, models)` | function | Multi-oscillator fits |
| `eps1_formula(kind, params, energy)` / `eps2_formula(kind, params, energy)` | function | Direct formulas |
| `check_db_ranges(layers, wl_nm, on_warn=...)` | function | DB range pre-check |
| `generate(structure, aoi, wl_nm)` | function | Synthesize Ψ, Δ at multiple AOIs |
| `forward_psi_delta(structure, wl, aoi)` | function | Forward Ψ, Δ for one AOI |

## `se_ellipsometry.fitting`

| Symbol | Type | Description |
|---|---|---|
| `fit(structure, wl, psi, delta, aoi=70.0, *, n_starts=5, max_nfev=300, fast=True)` | function | Multi-start least-squares fit |
| `fit_de(structure, wl, psi, delta, aoi=70.0, *, maxiter=200, popsize=15, seed=42)` | function | DE global search |
| `FitResult` | dataclass | Structured fit result (rmse, chi2, params, etc.) |
| `multi_start_least_squares(residual_fn, x0, bounds, n_starts=5, ...)` | function | The multi-start helper (no GUI dependency) |
| `collect_varying_params(structure)` | function | (name, param, setter) tuples |
| `can_use_batched(stack)` | function | Fast-path eligibility check |
| `bare_substrate_predict(sub, wl, aoi)` | function | Vectorized 2-medium Fresnel |
| `bare_substrate_residuals(p, ...)` | function | Residual vector for `scipy.optimize.least_squares` |
| `FAST_SUPPORTED_KINDS` | frozenset[str] | Dispersions the fast path supports |

## `se_ellipsometry.gui`

| Symbol | Type | Description |
|---|---|---|
| `App(root)` | class | Tk Notebook wrapper (Generate + Fit tabs) |
| `GeneratorTab(parent)` | class | Tab 1: build stack + synthesize |
| `FitterTab(parent)` | class | Tab 2: load CSV + fit |
| `ParamRow(parent, name, default, bounds, vary=True, ...)` | class | Single parameter widget |
| `SourcePicker(parent, on_change)` | class | Combobox for layer RI source |
| `DispersionModelCard(parent, kind, on_kind_change, on_remove)` | class | One dispersion model widget |
| `embed_matplotlib(parent, figure)` | function | Returns (canvas, toolbar) |
| `draw_stack_diagram(canvas, layers)` | function | Render Tk Canvas layer diagram |
| `render_diagram_matplotlib(layers, path)` | function | 300-dpi PNG/PDF export |

## `se_ellipsometry.cli`

| Symbol | Type | Description |
|---|---|---|
| `python -m se_ellipsometry` | entry | Launch GUI (default) |
| `python -m se_ellipsometry gen ...` | entry | CLI generate (Phase 6) |
| `python -m se_ellipsometry fit ...` | entry | CLI fit (Phase 6) |