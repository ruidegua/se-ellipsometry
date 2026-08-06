# Examples

Phase 5: runnable Python examples demonstrating the package API.

| Example | Description |
|---|---|
| `gen_3layer_sio2_si.py` | Synthesize Ψ, Δ for air\|SiO₂(200Å)\|Si at 4 AOIs |
| `fit_lorentz_substrate.py` | Generate + invert + fit a bare-substrate Lorentz |
| `invert_bare_substrate.py` | Read CSV, auto-detect Δ sign, invert to (n, k) |
| `cross_tool_workflow.py` | Full headless workflow: synth → invert → fit ε2 |

## Running

From the repository root (with the package installed in dev mode):

```bash
# Generate synthetic data for SiO2/Si stack
python examples/gen_3layer_sio2_si.py

# Generate + fit + verify recovery
python examples/fit_lorentz_substrate.py

# Invert a CSV
python examples/invert_bare_substrate.py

# Cross-tool workflow (synth + invert + fit epsilon)
python examples/cross_tool_workflow.py
```

The `cross_tool_workflow.py` example produces a complete chain:
1. Synthetic Ψ, Δ from a known Lorentz substrate
2. Save to CSV
3. Invert Ψ, Δ → (n, k)
4. Fit ε2 spectrum with a Lorentz oscillator
5. Compare recovered parameters to truth

Each example writes outputs to `examples/data/`.

## Outputs

After running:
- `examples/data/sio2_si_synth.csv`  (3-layer 4-AOI Ψ, Δ)
- `examples/data/lorentz_sub_synth.csv`  (bare-sub Lorentz)
- `examples/data/workflow_synth.csv`  (cross-tool workflow data)

These can be re-loaded by `invert_bare_substrate.py` or fed to the GUI
Fitter tab.

## Generating plots

The examples print summary statistics to stdout. For plots, run the GUI:

```bash
python -m se_ellipsometry
```

Then:
1. Generate tab: build your stack, click Generate, switch to n,k or ε tabs
2. Fit tab: load `examples/data/lorentz_sub_synth.csv`, click Fit,
   switch to Residuals tab