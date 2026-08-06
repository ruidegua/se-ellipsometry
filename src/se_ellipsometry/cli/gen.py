
"""cli/gen �?CLI entry point for synthesizing Ψ, Δ.

Phase 0 stub. Full implementation in Phase 6.

Usage (planned):
    python -m se_ellipsometry gen \\
        --stack stack.yaml \\
        --aoi 60,65,70,75 \\
        --wl 300,800 \\
        --out synth.csv
"""

from __future__ import annotations


# TODO[Phase 6]: implement using optics.se_forward.generate + io.csv_io.write_se_csv.
def gen_main(args: list[str]) -> int:  # pragma: no cover - stub
    raise NotImplementedError("Phase 6")


__all__ = ["gen_main"]
