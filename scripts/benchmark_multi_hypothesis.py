"""Deterministic demonstration of the multi-hypothesis phase search (issue #22).

Builds a small synthetic phase panel and runs the bounded best-first BIC search on three
canonical cases: a uniquely identifiable mixture, a degenerate case with two indistinguishable
reference phases, and a single-phase target. Writes results/multi_hypothesis_demo.json.

This is a CPU-only pipeline check with synthetic patterns. Running the search on the in-repo
A-Lab GPSS XRDML scans and the MassSpecGym 110-case suite (the issue's primary metric) needs the
pinned raw-pattern assets fetched by scripts/fetch_open_spectra.py; see the PR "What remains".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lab_attrib.blame import attribute_assay_outcome
from lab_attrib.multi_hypothesis import multi_hypothesis_phase_search, resolve_multi_hypothesis
from lab_attrib.xrd_deconvolve import build_gaussian_spectrum

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "multi_hypothesis_demo.json"
GRID = np.linspace(10.0, 80.0, 350)


def _peak(center: float, width: float = 1.2) -> np.ndarray:
    return np.asarray(build_gaussian_spectrum(GRID, [(center, 1.0, width)]), dtype=float)


def main() -> None:
    phase_a = _peak(30.0)
    phase_b = _peak(40.0)
    phase_c = _peak(50.0)
    phase_d = _peak(65.0)
    rng = np.random.default_rng(0)

    cases = []

    # 1. Uniquely identifiable two-phase mixture.
    dict_distinct = np.stack([phase_a, phase_b, phase_c, phase_d], axis=1)
    y1 = phase_c + phase_d + rng.normal(0.0, 0.02, size=GRID.size)
    res1, tel1 = resolve_multi_hypothesis(y1, dict_distinct, max_phases=2)
    cases.append({"case": "identifiable_two_phase", "true_phases": [2, 3],
                  "result": res1.to_dict(), "gate_outcome": attribute_assay_outcome(tel1).value})

    # 2. Degenerate: two indistinguishable reference phases -> ambiguous.
    dict_dup = np.stack([phase_a, phase_a.copy(), phase_c, phase_d], axis=1)
    y2 = phase_a + phase_c + rng.normal(0.0, 0.05, size=GRID.size)
    res2, tel2 = resolve_multi_hypothesis(y2, dict_dup, max_phases=2)
    cases.append({"case": "degenerate_duplicate_phase", "true_phases": "ambiguous {0,2} vs {1,2}",
                  "result": res2.to_dict(), "gate_outcome": attribute_assay_outcome(tel2).value})

    # 3. Single-phase target.
    res3, tel3 = resolve_multi_hypothesis(phase_c, dict_distinct, max_phases=1)
    cases.append({"case": "single_phase", "true_phases": [2],
                  "result": res3.to_dict(), "gate_outcome": attribute_assay_outcome(tel3).value})

    receipt = {
        "benchmark": "multi_hypothesis_phase_search_demo",
        "data_source": "synthetic_gaussian_panel",
        "n_points": int(GRID.size),
        "min_hypothesis_margin_permille": 20,
        "cases": cases,
        "note": ("Synthetic pipeline check. The A-Lab GPSS XRDML and MassSpecGym 110-case "
                 "primary metrics need the pinned raw-pattern fetch; see PR What remains."),
    }
    OUT.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"wrote {OUT}")
    for c in cases:
        print(c["case"], "margin",
              c["result"]["hypothesis_margin_permille"], "->", c["gate_outcome"])


if __name__ == "__main__":
    main()
