
"""cli/fit �?CLI entry point for fitting Ψ, Δ.

Phase 0 stub. Full implementation in Phase 6.

Usage (planned):
    python -m se_ellipsometry fit \\
        --data synth.csv \\
        --stack initial.yaml \\
        --out result.json
"""

from __future__ import annotations


# TODO[Phase 6]: implement using io.csv_io.read_se_csv + fitting.optimizer.fit
# + fitting.results.format_results_table.
def fit_main(args: list[str]) -> int:  # pragma: no cover - stub
    raise NotImplementedError("Phase 6")


__all__ = ["fit_main"]
