#!/usr/bin/env python3
"""Gate-independent precision/recall of the A-Lab GPSS stick-NNLS refit (issue #27).

The 352-run Rietveld split in `calibrate_alab_rwp_thresholds` cannot measure precision: the gate
input `target_signal_present` and the label are the same Rietveld weight fraction. This script
measures precision and recall where the call comes from the repo's own deconvolver instead:

* Sample: every A-Lab GPSS run with `sample_index % 4 == 0` (88 runs, chosen without looking at
  the label).
* Observation: the run's own `pattern.xrdml`, pinned by SHA-256 at a fixed upstream commit.
* Target: the run's own `phases/spinel.cif`; when the release omits it, the composition-matched
  Vegard `Fd-3m` spinel CIF built from `000_spinel.cif` (same rule as the 8-scan suite).
* Dictionary: `LiCl_225.cif` plus every non-spinel CIF the release ships in the run's
  `phases/` directory. Those CIFs come from the upstream phase search, so the dictionary is not
  blind to which phases were considered; the weight fractions (the label) are never read by the
  fit.
* Call: `diagnose_assay(fit_method="stick_nnls") == CERTIFIED_POSITIVE` on the shift-tolerant
  Pseudo-Voigt L1-NNLS fit (`fit_alab_scan_frontier`, identical settings to `alab_gpss_xrd`).
* Label: Rietveld `target_weight_fraction >= 0.50` from `dataset.json`.

Pins live in `scripts/alab_independent_refit_pins.json`; `--write-pins` regenerates them from
the GitHub tree at `ALAB_GPSS_COMMIT`. Nothing is downloaded unless `--fetch` is given.

Usage::

    python scripts/benchmark_alab_independent_refit.py [--fetch] --output results/alab_independent_refit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import benchmark_real_spectra as brs  # noqa: E402
from lab_attrib import (  # noqa: E402
    AttributionOutcome,
    SpectralFitMethod,
    diagnose_assay,
    load_alab_gpss_summary,
    load_cif_diffractogram,
)

ALAB_GPSS_COMMIT = "1be61e7751553d6725d9bd1825dabf7ced186101"
ALAB_GPSS_REPO = "CederGroupHub/alab_gpss_public"
SAMPLE_MODULUS = 4
LABEL_THRESHOLD = 0.50
PINS_PATH = REPO_ROOT / "scripts" / "alab_independent_refit_pins.json"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "alab_independent_refit.json"
REFIT_SUBDIR = "alab_gpss_refit"
# Pinned assets reused from scripts/benchmark_real_spectra.py
SHARED_ASSET_IDS = ("alab_dataset_json", "alab_000_spinel_cif", "alab_010_licl_cif")


def raw_url(upstream_path: str) -> str:
    return (
        f"https://raw.githubusercontent.com/{ALAB_GPSS_REPO}/{ALAB_GPSS_COMMIT}/"
        + urllib.parse.quote(upstream_path)
    )


def is_selected(sample_index: int) -> bool:
    return sample_index % SAMPLE_MODULUS == 0


def is_spinel_cif(name: str) -> bool:
    return name == "spinel.cif"


def binary_metrics(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Precision/recall with 95% Wilson intervals; `call` and `label` are booleans per case."""
    tp = sum(1 for c in cases if c["call"] and c["label"])
    fp = sum(1 for c in cases if c["call"] and not c["label"])
    fn = sum(1 for c in cases if (not c["call"]) and c["label"])
    tn = sum(1 for c in cases if (not c["call"]) and not c["label"])
    return {
        "n_scans": len(cases),
        "n_label_positive": tp + fn,
        "n_label_negative": fp + tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision_pct": round(100.0 * tp / (tp + fp), 2) if (tp + fp) else None,
        "precision_wilson_95_ci_pct": brs.wilson_ci_95_pct(tp, tp + fp),
        "recall_pct": round(100.0 * tp / (tp + fn), 2) if (tp + fn) else None,
        "recall_wilson_95_ci_pct": brs.wilson_ci_95_pct(tp, tp + fn),
        "false_discovery_rate_pct": round(100.0 * fp / (tp + fp), 2) if (tp + fp) else None,
    }


# ---------------------------------------------------------------------------
# Pins
# ---------------------------------------------------------------------------


def _download(url: str, timeout_sec: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": brs.USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return resp.read()


def write_pins(data_dir: Path, pins_path: Path = PINS_PATH) -> dict[str, Any]:
    """Pin every selected run's `pattern.xrdml` and `phases/*.cif` at `ALAB_GPSS_COMMIT`."""
    tree_url = (
        f"https://api.github.com/repos/{ALAB_GPSS_REPO}/git/trees/{ALAB_GPSS_COMMIT}?recursive=1"
    )
    tree = json.loads(_download(tree_url))
    if tree.get("truncated"):
        raise RuntimeError("GitHub tree listing was truncated; cannot pin a complete sample")
    blobs = [t["path"] for t in tree["tree"] if t["type"] == "blob"]
    summary = json.loads((data_dir / "alab_gpss" / "dataset.json").read_text(encoding="utf-8"))
    samples = []
    for entry in sorted(summary, key=lambda e: int(e["sample_index"])):
        idx = int(entry["sample_index"])
        if not is_selected(idx):
            continue
        prefix = f"data/{idx:03d}_"
        run_dirs = sorted({p.split("/")[1] for p in blobs if p.startswith(prefix)})
        if len(run_dirs) != 1:
            raise RuntimeError(f"expected one upstream directory for sample {idx}, got {run_dirs}")
        run_dir = run_dirs[0]
        wanted = [f"data/{run_dir}/pattern.xrdml"] + sorted(
            p for p in blobs if p.startswith(f"data/{run_dir}/phases/") and p.endswith(".cif")
        )
        files = []
        for upstream in wanted:
            raw = _download(raw_url(upstream))
            rel = f"{REFIT_SUBDIR}/{upstream[len('data/'):]}"
            dest = data_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            files.append({
                "upstream_path": upstream,
                "relative_path": rel,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            })
        samples.append({
            "sample_index": idx,
            "composition": str(entry.get("composition")),
            "run_dir": run_dir,
            "files": files,
        })
    pins = {
        "repository": ALAB_GPSS_REPO,
        "commit": ALAB_GPSS_COMMIT,
        "spdx_license": "CC-BY-4.0",
        "selection_rule": f"sample_index % {SAMPLE_MODULUS} == 0",
        "n_samples": len(samples),
        "n_files": sum(len(s["files"]) for s in samples),
        "samples": samples,
    }
    pins_path.write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")
    return pins


def load_pins(pins_path: Path = PINS_PATH) -> dict[str, Any]:
    return json.loads(pins_path.read_text(encoding="utf-8"))


def pinned_assets(pins: dict[str, Any]) -> list[brs.PinnedSpectralAsset]:
    """All assets this benchmark needs, as `PinnedSpectralAsset` rows."""
    shared = [a for a in brs.PINNED_REAL_SPECTRA_ASSETS if a.asset_id in SHARED_ASSET_IDS]
    assert len(shared) == len(SHARED_ASSET_IDS)
    own = [
        brs.PinnedSpectralAsset(
            f"alab_refit_{s['sample_index']:03d}_{Path(f['upstream_path']).name}",
            "alab_gpss_solid_state",
            "XRD",
            f["relative_path"],
            raw_url(f["upstream_path"]),
            f["sha256"],
            pins["spdx_license"],
        )
        for s in pins["samples"]
        for f in s["files"]
    ]
    return shared + own


def assets_ready(data_dir: Path, *, fetch: bool) -> tuple[bool, str]:
    assets = pinned_assets(load_pins())
    failures: list[str] = []
    for a in assets:
        dest = data_dir / a.relative_path
        if dest.is_file() and brs._sha256_file(dest) == a.sha256:
            continue
        if not fetch:
            failures.append(f"{a.relative_path}: missing or SHA-256 mismatch")
            continue
        try:
            raw = _download(a.url)
        except Exception as exc:  # network failure: report it, do not guess
            failures.append(f"{a.relative_path}: fetch failed ({type(exc).__name__}: {exc})")
            continue
        if hashlib.sha256(raw).hexdigest() != a.sha256:
            failures.append(f"{a.relative_path}: downloaded bytes fail SHA-256")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    if failures:
        return False, f"{len(failures)} asset(s) unavailable; e.g. " + "; ".join(failures[:3])
    return True, f"{len(assets)} pinned asset(s) SHA-256 verified"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def run_refit(data_dir: Path) -> dict[str, Any]:
    pins = load_pins()
    alab_dir = data_dir / "alab_gpss"
    grid = list(brs.ALAB_TWO_THETA_GRID)
    labels = {
        int(r["sample_index"]): float(r["target_weight_fraction"])
        for r in load_alab_gpss_summary(alab_dir / "dataset.json")
    }
    template_txt = (alab_dir / "000_spinel.cif").read_text(encoding="utf-8")

    def _cif(src: Any) -> list[float]:
        return brs._max_normalized(load_cif_diffractogram(src, grid=grid, fwhm_deg=0.22).intensities)

    licl = _cif(alab_dir / "LiCl_225.cif")
    cases: list[dict[str, Any]] = []
    for s in pins["samples"]:
        idx = int(s["sample_index"])
        by_name = {Path(f["upstream_path"]).name: data_dir / f["relative_path"] for f in s["files"]}
        if "spinel.cif" in by_name:
            target, target_src = _cif(by_name["spinel.cif"]), "sample_own_spinel_cif"
        else:
            target = _cif(brs._build_vegard_fd3m_spinel_cif(s["composition"], template_txt))
            target_src = "composition_vegard_fd3m_spinel_cif"
        dictionary = ["LiCl_225.cif"]
        precursors = [licl]
        skipped: list[str] = []
        for name in sorted(by_name):
            if name == "pattern.xrdml" or is_spinel_cif(name):
                continue
            try:
                precursors.append(_cif(by_name[name]))
                dictionary.append(name)
            except Exception as exc:  # unparsable upstream CIF: record, keep the scan
                skipped.append(f"{name}: {type(exc).__name__}")
        obs = brs.load_alab_scan_normalized(by_name["pattern.xrdml"], grid)
        fit = brs.fit_alab_scan_frontier(obs, precursors, target, grid)
        outcome = diagnose_assay(fit.to_assay_telemetry(fit_method=SpectralFitMethod.STICK_NNLS)).outcome
        frac = labels[idx]
        cases.append({
            "sample_index": idx,
            "composition": s["composition"],
            "target_cif_source": target_src,
            "dictionary": dictionary,
            "dictionary_cifs_skipped": skipped,
            "rietveld_target_weight_fraction": round(frac, 6),
            "label": frac >= LABEL_THRESHOLD,
            "frontier_rwp_permille": fit.spectral_residual_permille,
            "frontier_precursor_overlap_permille": fit.precursor_overlap_permille,
            "frontier_target_signal_present": bool(fit.target_signal_present),
            "outcome": outcome.value,
            "call": outcome is AttributionOutcome.CERTIFIED_POSITIVE,
        })

    outcome_counts: dict[str, int] = {}
    for c in cases:
        outcome_counts[c["outcome"]] = outcome_counts.get(c["outcome"], 0) + 1
    return {
        "metrics": binary_metrics(cases),
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "n_own_spinel_cif": sum(1 for c in cases if c["target_cif_source"] == "sample_own_spinel_cif"),
        "cases": cases,
    }


def build_receipt(data_dir: Path, *, fetch: bool = False) -> dict[str, Any]:
    pins = load_pins()
    t0 = time.perf_counter()
    ok, detail = assets_ready(data_dir, fetch=fetch)
    receipt: dict[str, Any] = {
        "issue": 27,
        "benchmark": "alab_independent_refit",
        "upstream": {
            "repository": pins["repository"],
            "commit": pins["commit"],
            "spdx_license": pins["spdx_license"],
        },
        "selection_rule": pins["selection_rule"],
        "n_selected": pins["n_samples"],
        "decision_rule": "diagnose_assay(fit_method='stick_nnls') == CERTIFIED_POSITIVE on fit_alab_scan_frontier",
        "label_source": f"Rietveld target_weight_fraction >= {LABEL_THRESHOLD:.2f} from dataset.json",
        "label_independent_of_gate": True,
        "dictionary_rule": "LiCl_225.cif plus every non-spinel CIF in the run's upstream phases/ directory",
        "dictionary_note": (
            "The phases/ CIFs come from the upstream phase search, so the dictionary knows which "
            "phases were considered; the fit never reads the Rietveld weight fractions."
        ),
        "assets": {"verified": ok, "detail": detail},
        "status": "evaluated" if ok else "assets_unavailable_offline",
    }
    receipt.update(run_refit(data_dir) if ok else {"metrics": None, "outcome_counts": None, "cases": None})
    receipt["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=brs.DEFAULT_DATA_DIR)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--fetch", action="store_true",
                    help="download missing pinned assets (SHA-256 verified)")
    ap.add_argument("--write-pins", action="store_true",
                    help=f"regenerate {PINS_PATH.name} from the upstream tree at ALAB_GPSS_COMMIT")
    args = ap.parse_args(argv)
    if args.write_pins:
        pins = write_pins(args.data_dir)
        print(f"pinned {pins['n_files']} files for {pins['n_samples']} runs -> {PINS_PATH.name}")
        return 0
    receipt = build_receipt(args.data_dir, fetch=args.fetch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    m = receipt["metrics"]
    if m is None:
        print(f"status={receipt['status']}: {receipt['assets']['detail']}")
        return 2
    print(
        f"n={m['n_scans']} tp={m['tp']} fp={m['fp']} fn={m['fn']} tn={m['tn']} "
        f"precision={m['precision_pct']}% {m['precision_wilson_95_ci_pct']} "
        f"recall={m['recall_pct']}% {m['recall_wilson_95_ci_pct']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
