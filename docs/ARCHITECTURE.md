# Architecture

> Layered: each layer only depends on layers below it.

```
                    ┌─────────────────────────────────┐
                    │       cli  (entry points)        │
                    │   python -m se_ellipsometry      │
                    └───────────────┬─────────────────┘
                                    │
                    ┌───────────────▼─────────────────┐
                    │       gui  (Tk notebook)          │
                    │  Generate tab  +  Fit tab         │
                    │  shared widgets  +  diagram       │
                    └──────┬──────────────┬────────────┘
                           │              │
              ┌────────────▼───┐   ┌──────▼────────────┐
              │    optics      │   │    fitting        │
              │  generate       │   │  optimizer        │
              │  invert         │   │  batched_residuals│
              │  se_epsilon     │   │  results          │
              │  db_warnings    │   │                   │
              └────────┬───────┘   └────────┬──────────┘
                       │                    │
                       └─────────┬──────────┘
                                 │
                    ┌────────────▼──────────────┐
                    │           core             │
                    │  Layer  +  Structure       │
                    │  dispersion  +  ema        │
                    └────────────┬──────────────┘
                                 │
                    ┌────────────▼──────────────┐
                    │            io              │
                    │  csv_io  +  refractiveindex│
                    │  dispersion_presets        │
                    └───────────────────────────┘
                                 │
                    ┌────────────▼──────────────┐
                    │   third-party (refellips,  │
                    │   refnx, scipy, numpy,     │
                    │   matplotlib, pandas,      │
                    │   refractiveindex)         │
                    └───────────────────────────┘
```

## Dependency rules

- `core` imports ONLY from `io` (for presets) and third-party
- `io` imports ONLY from third-party
- `optics` imports from `core`, `io`, third-party
- `fitting` imports from `core`, `optics`, third-party
- `gui` imports from all of the above + `tkinter`
- `cli` imports from all of the above

The GUI knows about packages, but packages NEVER know about the GUI.

## Data flow

**Generate (top → bottom):**
```
Structure ─→ optics.se_forward.generate ─→ (wl, ψ, Δ)
              │
              └─→ optics.se_epsilon.layer_epsilon ─→ n, k, ε spectra
              └─→ optics.db_warnings.check_db_ranges ─→ warnings
```

**Fit (top → bottom):**
```
io.csv_io.read_se_csv ─→ (wl, ψ, Δ)
        │
        └─→ optics.se_inversion.invert_single ─→ (n, k)  [bare-sub only]
        └─→ optics.se_epsilon.fit_lorentz_to_epsilon2 ─→ (Am, Br, En)
        │
        └─→ fitting.optimizer.fit ─→ fitting.results.FitResult
                │
                ├─→ fitting.batched_residuals (if eligible)
                └─→ optics.se_forward (refellips fallback otherwise)
```

**GUI:**
- One `App` root, one `ttk.Notebook`, two tabs.
- Switching tabs preserves per-tab state (Structure, dataset, fit history).
- Cross-tab workflow: Fit's "Apply to substrate (initial guess)" writes
  into the generator's Structure so the user can switch tabs and continue.

## Module size budget

Each target module should be **< 600 lines** at first cut. Anything bigger
means we're still pulling GUI state into "pure" code. If a module grows
past that during extraction, split it.

| Module | Budget | Currently (Phase 0) |
|---|---|---|
| core/dispersion.py | 300 | 90 |
| core/layer.py | 500 | 90 |
| core/structure.py | 400 | 75 |
| core/ema.py | 150 | 40 |
| io/csv_io.py | 150 | 60 |
| io/refractiveindex_db.py | 300 | 60 |
| io/dispersion_presets.py | 80 | 30 |
| optics/se_forward.py | 300 | 65 |
| optics/se_inversion.py | 350 | 60 |
| optics/se_epsilon.py | 800 | 100 |
| optics/db_warnings.py | 80 | 30 |
| fitting/optimizer.py | 400 | 90 |
| fitting/batched_residuals.py | 250 | 60 |
| fitting/results.py | 350 | 90 |
| gui/generator_tab.py | 1500 | 30 |
| gui/fitter_tab.py | 2500 | 30 |
| gui/stack_diagram.py | 250 | 30 |
| gui/shared_widgets.py | 600 | 90 |
| gui/app.py | 100 | 40 |
| cli/* | 200 total | 90 |