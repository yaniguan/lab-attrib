"""Learn-then-Test certificates for gate thresholds on MassSpecGym and A-Lab (#23).

MassSpecGym (110 cases: 86 held-out single-compound queries and 24
near-isobaric chimeras, primary ``weighted_entropy_heldout_chimera`` gate):
the confirmation threshold is swept from 0.95 down to 0.30 and certified for
FDR <= alpha at delta = 0.1 on random 50/50 calibration/test splits.

A-Lab GPSS (352 summary runs): the Rietveld Rwp ceiling is swept from 20 to
300 permille for two risks, FDR over certified positives and false-omission
rate over certified negatives, on the same split protocol.

Usage::

    python scripts/benchmark_ltt_gate.py --output results/ltt_gate_certificates.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from lab_attrib.blame import MAX_PRECURSOR_OVERLAP_PERMILLE  # noqa: E402
from lab_attrib.ltt import calibrate_gate_ltt, hoeffding_bentkus_pvalue, min_certifiable_alpha  # noqa: E402
from lab_attrib.open_datasets import SpectralFitMethod, load_alab_gpss_summary  # noqa: E402

DELTA = 0.1
MSMS_GRID = [round(0.95 - 0.05 * i, 2) for i in range(14)]  # 0.95 .. 0.30, strict -> loose
RWP_GRID = list(range(20, 301, 10))  # strict -> loose


def stratified_half(kinds: Sequence[str], rng: np.random.Generator) -> tuple[list[int], list[int]]:
    cal, test = [], []
    for k in sorted(set(kinds)):
        idx = [i for i, x in enumerate(kinds) if x == k]
        rng.shuffle(idx)
        h = len(idx) // 2
        cal += idx[:h]
        test += idx[h:]
    return cal, test


def msms_metrics(cases: Sequence[dict[str, Any]], thr: float) -> dict[str, float]:
    tp = fp = fn = 0
    n_single = 0
    for c in cases:
        call = c["score"] >= thr and not c["chimera_flag"]
        if c["kind"] == "single_compound":
            n_single += 1
            if call and c["top1_correct"]:
                tp += 1
            elif call:
                fp += 1
            else:
                fn += 1
        elif call:
            fp += 1
    return {"tp": tp, "fp": fp, "fn": fn, "calls": tp + fp,
            "fdr": fp / (tp + fp) if tp + fp else 0.0,
            "recall_repo_definition": tp / (tp + fn) if tp + fn else 0.0,
            "recall_over_single_compound": tp / n_single if n_single else 0.0}


def run_msms(data_dir: Path, n_splits: int, alphas: Sequence[float]) -> dict[str, Any]:
    from benchmark_real_spectra import run_massspecgym_suite

    log: list[dict[str, Any]] = []
    suite = run_massspecgym_suite(data_dir, case_log=log)
    thr0 = float(suite["train_calibrated_confirm_threshold"])
    full = msms_metrics(log, thr0)
    committed = suite["methods"]["weighted_spectral_entropy_chimera_gate"]
    out: dict[str, Any] = {
        "n_cases": len(log), "n_single_compound": sum(c["kind"] == "single_compound" for c in log),
        "n_chimera": sum(c["kind"] == "chimera" for c in log),
        "train_calibrated_threshold": thr0,
        "reproduces_committed_counts": {"tp": full["tp"] == committed["tp"], "fp": full["fp"] == committed["fp"],
                                        "fn": full["fn"] == committed["fn"]},
        "full_set_by_threshold": {str(t): {k: round(v, 4) for k, v in msms_metrics(log, t).items()} for t in MSMS_GRID},
    }
    kinds = [c["kind"] for c in log]
    for order in ("strict_to_loose", "loose_to_strict"):
        grid = MSMS_GRID if order == "strict_to_loose" else MSMS_GRID[::-1]
        out["by_alpha" if order == "strict_to_loose" else "by_alpha_loose_to_strict"] = _msms_ltt(
            log, kinds, grid, alphas, n_splits, thr0)
    a = out["by_alpha"].get("0.2")
    b = out["by_alpha_loose_to_strict"].get("0.2")
    if a:
        cert_frac = 1.0 - a["fraction_no_config_certified"]
        out["decision_alpha_0_2"] = {
            "fraction_splits_certified": round(cert_frac, 4),
            "success_fdr_holds_ge_90pct_and_certified": bool(
                cert_frac >= 0.5 and (a["fraction_test_fdr_le_alpha_among_certified"] or 0.0) >= 0.90),
            "success_recall_ge_25pct": (a["mean_test_recall_repo_definition_certified"] or 0.0) >= 0.25,
            "kill_no_config_in_more_than_half": a["fraction_no_config_certified"] > 0.5,
            "kill_no_config_in_more_than_half_loose_to_strict": bool(b and b["fraction_no_config_certified"] > 0.5),
        }
    return out


def _msms_ltt(log, kinds, grid, alphas, n_splits, thr0) -> dict[str, Any]:
    configs = [{"min_confirm_similarity": t} for t in grid]
    res_out: dict[str, Any] = {}
    for alpha in alphas:
        rng = np.random.default_rng(2026)
        rows = []
        for _ in range(n_splits):
            cal_i, test_i = stratified_half(kinds, rng)
            cal = [log[i] for i in cal_i]
            test = [log[i] for i in test_i]
            res = calibrate_gate_ltt(
                configs, lambda cfg, c: c["score"] >= cfg["min_confirm_similarity"] and not c["chimera_flag"],
                lambda c: not c["top1_correct"], cal, alpha=alpha, delta=DELTA,
                risk_type="fdr_certified_positive", label_source="massspecgym_inchikey14",
                benefit=lambda cfg: -cfg["min_confirm_similarity"])
            base = msms_metrics(test, thr0)
            if res.chosen is None:
                rows.append({"certified": False, "base_fdr": base["fdr"]})
                continue
            t = configs[res.chosen]["min_confirm_similarity"]
            m = msms_metrics(test, t)
            rows.append({"certified": True, "threshold": t, **m, "base_fdr": base["fdr"]})
        cert = [r for r in rows if r["certified"]]
        n_none = n_splits - len(cert)
        # A split with no certified configuration makes no calls, so its FDR is 0 (guarantee holds trivially).
        holds = [r["fdr"] <= alpha for r in cert] + [True] * n_none
        res_out[str(alpha)] = {
            "n_splits": n_splits, "delta": DELTA,
            "fraction_no_config_certified": round(n_none / n_splits, 4),
            "fraction_test_fdr_le_alpha": round(float(np.mean(holds)), 4),
            "fraction_test_fdr_le_alpha_among_certified": round(float(np.mean([r["fdr"] <= alpha for r in cert])), 4) if cert else None,
            "mean_test_fdr_certified": round(float(np.mean([r["fdr"] for r in cert])), 4) if cert else None,
            "mean_test_recall_repo_definition_certified": round(float(np.mean([r["recall_repo_definition"] for r in cert])), 4) if cert else None,
            "mean_test_recall_over_single_compound_all_splits": round(float(np.mean([r.get("recall_over_single_compound", 0.0) for r in rows])), 4),
            "mean_test_calls_certified": round(float(np.mean([r["calls"] for r in cert])), 2) if cert else None,
            "threshold_counts": {str(t): sum(1 for r in cert if r["threshold"] == t) for t in MSMS_GRID if any(r["threshold"] == t for r in cert)},
            "baseline_threshold_mean_test_fdr": round(float(np.mean([r["base_fdr"] for r in rows])), 4),
        }
    return res_out


def run_alab(data_dir: Path, n_splits: int) -> dict[str, Any]:
    recs = load_alab_gpss_summary(data_dir / "alab_gpss" / "dataset.json", fit_method=SpectralFitMethod.RIETVELD)
    cases = [{"rwp": int(r["rwp_permille"]), "overlap": int(r["precursor_overlap_permille"]),
              "pos": float(r["target_weight_fraction"]) >= 0.50} for r in recs]
    orders = {"strict_to_loose": RWP_GRID, "loose_to_strict": RWP_GRID[::-1]}

    def passes(cfg, c):
        return c["overlap"] <= MAX_PRECURSOR_OVERLAP_PERMILLE and c["rwp"] <= cfg["rietveld_max_rwp_permille"]

    kinds = ["pos" if c["pos"] else "neg" for c in cases]
    out: dict[str, Any] = {
        "n_runs": len(cases), "n_positive": kinds.count("pos"), "n_negative": kinds.count("neg"),
        "label_source": "target_weight_fraction >= 0.50 from the same Rietveld refinement the gate reads",
        "note": ("The gate's positive/negative call is the same Rietveld weight-fraction threshold used as the "
                 "label, so neither route can make an error on these records; the certificates below are limited "
                 "only by how many runs each route certifies."),
        "risks": {},
    }
    for (risk, want_pos), (order, grid) in [(rk, od) for rk in (("fdr_certified_positive", True), ("for_certified_negative", False)) for od in orders.items()]:
        configs = [{"rietveld_max_rwp_permille": float(r)} for r in grid]
        per_alpha = {}
        for alpha in (0.05, 0.10, 0.20):
            rng = np.random.default_rng(7)
            n_cert, holds, chosen, n_dec = 0, [], [], []
            for _ in range(n_splits):
                cal_i, test_i = stratified_half(kinds, rng)
                cal = [cases[i] for i in cal_i]
                res = calibrate_gate_ltt(
                    configs, lambda cfg, c: passes(cfg, c) and c["pos"] == want_pos,
                    lambda c: c["pos"] != want_pos, cal, alpha=alpha, delta=DELTA, risk_type=risk,
                    label_source=out["label_source"], benefit=lambda cfg: cfg["rietveld_max_rwp_permille"])
                if res.chosen is None:
                    continue
                n_cert += 1
                chosen.append(configs[res.chosen]["rietveld_max_rwp_permille"])
                n_dec.append(res.certificate.n_decisions)
                test = [cases[i] for i in test_i if passes(configs[res.chosen], cases[i]) and cases[i]["pos"] == want_pos]
                holds.append(sum(c["pos"] != want_pos for c in test) / max(1, len(test)) <= alpha)
            per_alpha[str(alpha)] = {
                "fraction_splits_certified": round(n_cert / n_splits, 4),
                "fraction_test_risk_le_alpha_among_certified": round(float(np.mean(holds)), 4) if holds else None,
                "median_chosen_rwp_permille": float(np.median(chosen)) if chosen else None,
                "median_certified_decisions_calibration_half": float(np.median(n_dec)) if n_dec else None,
            }
        per_alpha["smallest_certifiable_alpha_zero_errors"] = {
            str(n): round(min_certifiable_alpha(n, DELTA), 4) for n in ((5, 8, 10, 17) if not want_pos else (50, 100, 120))
        }
        out["risks"][f"{risk}__{order}"] = per_alpha
    lo = [c for c in cases if not c["pos"]]
    out["negatives_total"] = len(lo)
    out["smallest_certifiable_alpha_with_17_negatives"] = round(min_certifiable_alpha(17, DELTA), 4)
    out["hb_pvalue_17_negatives_alpha_0_05"] = round(hoeffding_bentkus_pvalue(0, 17, 0.05), 4)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    from benchmark_real_spectra import DEFAULT_DATA_DIR

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--output", default=str(REPO_ROOT / "results" / "ltt_gate_certificates.json"))
    args = ap.parse_args(argv)
    t0 = time.time()
    d = Path(args.data_dir)
    out = {"issue": 23, "delta": DELTA, "massspecgym": run_msms(d, args.splits, (0.10, 0.20)),
           "alab_gpss_rwp": run_alab(d, args.splits)}
    r = out["alab_gpss_rwp"]["risks"]
    out["decision"] = {
        **out["massspecgym"].get("decision_alpha_0_2", {}),
        "alab_positive_certificate_at_alpha_0_05_fraction_splits": {
            k.split("__")[1]: r[k]["0.05"]["fraction_splits_certified"] for k in r if k.startswith("fdr_")},
    }
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["decision"], indent=1), json.dumps({k: out["massspecgym"][k] for k in ("by_alpha", "by_alpha_loose_to_strict")}, indent=1),
          json.dumps(out["massspecgym"]["reproduces_committed_counts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
