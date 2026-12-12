"""Multi-hypothesis phase search ahead of the gate on the in-repo real cases (issue #22).

Runs ``multi_hypothesis_phase_search`` on the raw patterns behind
results/real_spectra_benchmark.json and feeds its ``hypothesis_margin_permille`` into the
gate as the extra identifiability conjunct:

* the 8 evaluated A-Lab GPSS XRDML scans (baseline ``shift_voigt_l1_nnls`` under the full
  ``diagnose_assay(fit_method="stick_nnls")`` rule): the dictionary is the scan's target spinel
  plus its precursor references, and the margin is attached to the frontier telemetry;
* the MassSpecGym 110-case suite (86 held-out single-compound queries + 24 near-isobaric
  chimeras, primary ``weighted_entropy_heldout_chimera`` gate): the dictionary is the top
  library candidates by weighted spectral entropy, peaks binned at the gate's 0.02 Da tolerance,
  and a confirmation is kept only when the margin clears the minimum.

Each suite's pinned assets are verified against the SHA-256 digests in
scripts/benchmark_real_spectra.py. Nothing is downloaded unless ``--fetch`` is given, and then
only the missing assets of these two suites. A suite whose assets cannot be verified is reported
as unavailable with the reason, and its measured fields are ``null``.

Usage::

    python scripts/benchmark_multi_hypothesis_real.py [--fetch] --output results/multi_hypothesis_real_cases.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from lab_attrib.blame import (  # noqa: E402
    MIN_HYPOTHESIS_MARGIN_PERMILLE,
    AttributionOutcome,
    SpectralFitMethod,
    attribute_assay_outcome,
)

BASELINE_PATH = REPO_ROOT / "results" / "real_spectra_benchmark.json"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "multi_hypothesis_real_cases.json"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "open_datasets" / "real_benchmark"

SEARCH_CONFIG: dict[str, Any] = {"max_phases": 3, "beam_width": 6, "top_k": 5}
MSMS_SEARCH_CONFIG: dict[str, Any] = {"max_phases": 2, "beam_width": 6, "top_k": 5}
MSMS_N_CANDIDATES = 6
MSMS_BIN_TOLERANCE_DA = 0.02
KILL_MIN_RESOLVED = 5

CP = AttributionOutcome.CERTIFIED_POSITIVE.value
AMB = AttributionOutcome.AMBIGUOUS_CHARACTERIZATION.value


# ---------------------------------------------------------------------------
# Pure bookkeeping (unit-tested without assets)
# ---------------------------------------------------------------------------


def positive_metrics(cases: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
    """tp/fp/fn, FDR and recall of ``CERTIFIED_POSITIVE`` calls under outcome field ``key``.

    Each case carries ``counts_as_fn`` (a correct call was expected) and ``call_correct`` (a
    positive call would be a true positive), matching the repo's suite definitions.
    """
    tp = fp = fn = 0
    for c in cases:
        called = c[key] == CP
        if called and c["call_correct"]:
            tp += 1
        elif called:
            fp += 1
        elif c["counts_as_fn"]:
            fn += 1
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "fdr_pct": round(100.0 * fp / (tp + fp), 2) if tp + fp else 0.0,
        "recall_pct": round(100.0 * tp / (tp + fn), 2) if tp + fn else 0.0,
    }


def transition_counts(cases: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Count before -> after gate transitions."""
    resolved = sum(1 for c in cases if c["before"] == AMB and c["after"] != AMB)
    new_fp = sum(
        1 for c in cases if c["after"] == CP and c["before"] != CP and not c["call_correct"]
    )
    demoted = sum(1 for c in cases if c["before"] != AMB and c["after"] == AMB)
    return {
        "n_cases": len(cases),
        "ambiguous_before": sum(1 for c in cases if c["before"] == AMB),
        "ambiguous_after": sum(1 for c in cases if c["after"] == AMB),
        "ambiguous_runs_resolved": resolved,
        "new_false_positives": new_fp,
        "certified_runs_demoted_to_ambiguous": demoted,
    }


def kill_read(resolved: int | None, new_fp: int | None) -> dict[str, Any]:
    """Issue #22 kill criterion: fewer than 5 ambiguous runs resolved, or any new false positive."""
    rule = f"kill if ambiguous_runs_resolved < {KILL_MIN_RESOLVED} or new_false_positives > 0"
    if resolved is None or new_fp is None:
        return {"rule": rule, "measured": False, "killed": None}
    return {
        "rule": rule,
        "measured": True,
        "killed": bool(resolved < KILL_MIN_RESOLVED or new_fp > 0),
        "fewer_than_min_resolved": bool(resolved < KILL_MIN_RESOLVED),
        "any_new_false_positive": bool(new_fp > 0),
    }


def bin_peak_lists(
    peak_lists: Sequence[tuple[Sequence[float], Sequence[float]]],
    tolerance: float = MSMS_BIN_TOLERANCE_DA,
) -> list[list[float]]:
    """Bin several centroided spectra onto shared m/z clusters (greedy merge within ``tolerance``).

    Returns one max-normalized intensity vector per input spectrum over the common clusters.
    """
    peaks = sorted(
        (float(mz), s, float(it))
        for s, (mzs, its) in enumerate(peak_lists)
        for mz, it in zip(mzs, its)
    )
    cluster_of: list[int] = []
    n_clusters = 0
    anchor = None
    for mz, _, _ in peaks:
        if anchor is None or mz - anchor > tolerance:
            n_clusters += 1
            anchor = mz
        cluster_of.append(n_clusters - 1)
    out = [[0.0] * n_clusters for _ in peak_lists]
    for (_, s, it), k in zip(peaks, cluster_of):
        out[s][k] += it
    for row in out:
        mx = max(row) if row else 0.0
        if mx > 0:
            row[:] = [v / mx for v in row]
    return out


def margin_gated_outcome(before: str, margin_permille: int) -> str:
    """A certified call survives only when the margin clears the identifiability minimum."""
    if before in (CP, AttributionOutcome.CERTIFIED_NEGATIVE.value) and (
        margin_permille < MIN_HYPOTHESIS_MARGIN_PERMILLE
    ):
        return AMB
    return before


# ---------------------------------------------------------------------------
# Baselines from the committed receipt
# ---------------------------------------------------------------------------


def committed_baselines(path: Path = BASELINE_PATH) -> dict[str, Any]:
    suites = json.loads(path.read_text(encoding="utf-8"))["suites"]
    alab = suites["alab_gpss_xrd"]
    sv = alab["methods"]["shift_voigt_l1_nnls"]
    scans = alab["scans"]
    msg = suites["massspecgym_msms"]
    gate = msg["methods"]["weighted_spectral_entropy_chimera_gate"]
    return {
        "source": "results/real_spectra_benchmark.json",
        "xrdml": {
            "method": "shift_voigt_l1_nnls",
            "decision_rule": alab["decision_rule"],
            "n_scans": len(scans),
            "tp": sv["tp"],
            "fp": sv["fp"],
            "fn": sv["fn"],
            "fdr_pct": sv["false_discovery_rate_pct"],
            "recall_pct": sv["recall_pct"],
            "ambiguous_scans": sorted(
                s["sample_id"] for s in scans if s["primary_blame_outcome"] == AMB
            ),
        },
        "massspecgym": {
            "method": "weighted_spectral_entropy_chimera_gate",
            "n_cases": gate["n_heldout_queries"] + gate["n_chimera_queries"],
            "n_single_compound": gate["n_heldout_queries"],
            "n_chimera": gate["n_chimera_queries"],
            "tp": gate["tp"],
            "fp": gate["fp"],
            "fn": gate["fn"],
            "fdr_pct": gate["false_discovery_rate_pct"],
            "recall_pct": gate["recall_pct"],
            "train_calibrated_confirm_threshold": msg["train_calibrated_confirm_threshold"],
        },
    }


# ---------------------------------------------------------------------------
# Asset-backed evaluation (runs only when the pinned cache verifies offline)
# ---------------------------------------------------------------------------


def run_xrdml(data_dir: Path) -> dict[str, Any]:
    import numpy as np

    import benchmark_real_spectra as brs
    from lab_attrib import deconvolve_frontier_spectrum, load_cif_diffractogram, load_xy_diffractogram
    from lab_attrib.multi_hypothesis import multi_hypothesis_phase_search, telemetry_with_margin

    alab_dir = data_dir / "alab_gpss"
    grid = [28.0 + 0.05 * i for i in range(761)]

    def _cif(src: Any) -> list[float]:
        ys = load_cif_diffractogram(src, grid=grid, fwhm_deg=0.22).intensities
        mx = max(ys) or 1.0
        return [v / mx for v in ys]

    refs = {
        name: _cif(alab_dir / f"{name}.cif")
        for name in ("LiCl_225", "MnCl2_166", "NiCl2_166", "Li6FeCl8_225", "TaCl5",
                     "Li5.96In1.98Cl12_12", "YCl3")
    }
    spinel_txt = (alab_dir / "000_spinel.cif").read_text(encoding="utf-8")

    def _spinel(sid: str, own: bool) -> list[float]:
        if own:
            return _cif(alab_dir / f"{sid[:3]}_spinel.cif")
        return _cif(brs._build_vegard_fd3m_spinel_cif(sid.split("_", 1)[1], spinel_txt))

    # Same scans, target CIF sources, precursors and ground truth as run_alab_gpss_suite.
    specs = [
        ("000_Li2MgCl4", True, ["LiCl_225"], True),
        ("003_Li2Mn0.5Fe0.5Cl4", True, ["LiCl_225", "MnCl2_166"], True),
        ("006_Li2Co0.5Mn0.5Cl4", True, ["LiCl_225", "MnCl2_166"], True),
        ("007_Li2Mg0.5Mn0.5Cl4", True, ["LiCl_225", "MnCl2_166"], True),
        ("010_Li2Zn0.5Mn0.5Cl4", False, ["LiCl_225", "MnCl2_166"], False),
        ("071_Li2NiCl4", True, ["LiCl_225", "NiCl2_166"], False),
        ("099_Li1.34Fe0.78Ta0.22Cl4", False, ["Li6FeCl8_225", "LiCl_225", "TaCl5"], False),
        ("271_Li1.5Ni0.5Y0.25In0.25Cl4", False,
         ["LiCl_225", "NiCl2_166", "Li5.96In1.98Cl12_12", "YCl3"], False),
    ]
    committed = {s["sample_id"]: s for s in
                 json.loads(BASELINE_PATH.read_text())["suites"]["alab_gpss_xrd"]["scans"]}

    cases: list[dict[str, Any]] = []
    seconds: list[float] = []
    for sid, own_spinel, prec_names, is_clean_hit in specs:
        obs = load_xy_diffractogram(alab_dir / f"{sid}.xrdml", resample_grid=grid).intensities
        obs_clean = brs._strip_rolling_baseline(obs, window_half=50)
        mx = max(obs_clean) or 1.0
        obs_normed = [v / mx for v in obs_clean]
        targ_y = _spinel(sid, own_spinel)
        prec_ys = [refs[n] for n in prec_names]

        front = deconvolve_frontier_spectrum(
            obs_normed, prec_ys, targ_y, two_theta_grid=grid,
            max_peak_shift_deg=0.55, max_precursor_shift_deg=0.12,
            broadening_fwhm_candidates=(0.0, 0.14, 0.28, 0.45), pseudo_voigt_eta=0.50,
            background_poly_degree=3, min_hit_amplitude=0.20, noise_sigma=0.025,
        )
        base_tel = front.to_assay_telemetry(fit_method=SpectralFitMethod.STICK_NNLS)
        before = attribute_assay_outcome(base_tel).value

        t0 = time.perf_counter()
        res = multi_hypothesis_phase_search(
            obs_normed, np.asarray([targ_y] + prec_ys, dtype=float).T, **SEARCH_CONFIG
        )
        seconds.append(time.perf_counter() - t0)
        after = attribute_assay_outcome(
            telemetry_with_margin(base_tel, res.hypothesis_margin_permille)
        ).value

        cases.append({
            "case_id": sid,
            "truth_positive": is_clean_hit,
            "call_correct": is_clean_hit,
            "counts_as_fn": is_clean_hit,
            "before": before,
            "before_matches_committed": before == committed[sid]["primary_blame_outcome"],
            "after": after,
            "hypothesis_margin_permille": res.hypothesis_margin_permille,
            "top1_phases": [(["target_spinel"] + prec_names)[j] for j in res.best.phases],
            "top1_contains_target": 0 in res.best.phases,
        })

    return _suite_block(cases, seconds)


def run_massspecgym(data_dir: Path, baseline: dict[str, Any]) -> dict[str, Any]:
    from collections import defaultdict

    import numpy as np

    from benchmark_real_spectra import run_massspecgym_suite
    from lab_attrib import MassSpecRecord, load_massspecgym_spectra, msms_entropy_similarity, spectral_entropy
    from lab_attrib.multi_hypothesis import multi_hypothesis_phase_search

    log: list[dict[str, Any]] = []
    suite = run_massspecgym_suite(data_dir, case_log=log)
    thr = float(suite["train_calibrated_confirm_threshold"])

    raw = (data_dir / "massspecgym" / "MassSpecGym_2MB.tsv").read_bytes()
    spectra = load_massspecgym_spectra(raw[: raw.rfind(b"\n") + 1].decode("utf-8"))
    by_id = {s.identifier: s for s in spectra}

    # Same reference library construction as run_massspecgym_suite.
    groups: dict[tuple[str, str, str], list[MassSpecRecord]] = defaultdict(list)
    for rec in spectra:
        if rec.inchikey and len(rec.mzs) >= 3 and rec.precursor_mz is not None:
            fold = rec.fold if rec.fold in ("train", "val", "test") else "train"
            groups[(fold, rec.inchikey[:14], rec.adduct)].append(rec)
    library = [
        sorted(scans, key=lambda s: spectral_entropy(s.intensities, weighted=False))[0]
        for _, scans in sorted(groups.items())
    ]
    lib_by_id = {r.identifier: r for r in library}

    def _chimera(case_id: str) -> tuple[MassSpecRecord, MassSpecRecord]:
        body = case_id[len("CHIM_"):]
        for cut in range(1, len(body)):
            if body[cut] == "_" and body[:cut] in lib_by_id and body[cut + 1:] in lib_by_id:
                r_a, r_b = lib_by_id[body[:cut]], lib_by_id[body[cut + 1:]]
                merged = sorted([(mz, 0.45 * i) for mz, i in zip(r_a.mzs, r_a.intensities)]
                                + [(mz, 0.55 * i) for mz, i in zip(r_b.mzs, r_b.intensities)])
                mx = max(i for _, i in merged) or 1.0
                return MassSpecRecord(
                    identifier=case_id, mzs=tuple(m for m, _ in merged),
                    intensities=tuple(i / mx for _, i in merged),
                    precursor_mz=r_a.precursor_mz, inchikey=r_a.inchikey, adduct=r_a.adduct,
                ), r_b
        raise KeyError(f"cannot resolve chimera components for {case_id}")

    cases: list[dict[str, Any]] = []
    seconds: list[float] = []
    top1_agree = 0
    for c in log:
        if c["kind"] == "chimera":
            query, interferent = _chimera(c["case_id"])
            pool = [r for r in library if r.inchikey[:14] != interferent.inchikey[:14]]
        else:
            query = by_id[c["case_id"]]
            pool = library
        scored = sorted(
            pool,
            key=lambda r: msms_entropy_similarity(query, r, mz_tolerance_da=0.02, weighted=True),
            reverse=True,
        )[:MSMS_N_CANDIDATES]
        binned = bin_peak_lists(
            [(query.mzs, query.intensities)] + [(r.mzs, r.intensities) for r in scored]
        )
        t0 = time.perf_counter()
        res = multi_hypothesis_phase_search(
            np.asarray(binned[0]), np.asarray(binned[1:], dtype=float).T, **MSMS_SEARCH_CONFIG
        )
        seconds.append(time.perf_counter() - t0)

        before = CP if (c["score"] >= thr and not c["chimera_flag"]) else AMB
        after = margin_gated_outcome(before, res.hypothesis_margin_permille)
        single = c["kind"] == "single_compound"
        if single and len(res.best.phases) == 1:
            top1_agree += int(scored[res.best.phases[0]].inchikey[:14] == query.inchikey[:14])
        cases.append({
            "case_id": c["case_id"],
            "kind": c["kind"],
            "call_correct": bool(single and c["top1_correct"]),
            "counts_as_fn": single,
            "before": before,
            "after": after,
            "hypothesis_margin_permille": res.hypothesis_margin_permille,
            "top1_n_compounds": len(res.best.phases),
        })

    block = _suite_block(cases, seconds)
    block["train_calibrated_confirm_threshold"] = thr
    block["threshold_matches_committed"] = thr == baseline["train_calibrated_confirm_threshold"]
    block["before_matches_committed"] = all(
        block["before"][k] == baseline[k] for k in ("tp", "fp", "fn")
    )
    block["single_compound_top1_singleton_correct"] = top1_agree
    return block


def _suite_block(cases: list[dict[str, Any]], seconds: Sequence[float]) -> dict[str, Any]:
    return {
        "before": positive_metrics(cases, "before"),
        "after": positive_metrics(cases, "after"),
        "transitions": transition_counts(cases),
        "search_seconds_max": round(max(seconds), 4) if seconds else None,
        "search_seconds_mean": round(sum(seconds) / len(seconds), 4) if seconds else None,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Receipt
# ---------------------------------------------------------------------------


STRUCTURAL_NOTE = (
    "hypothesis_margin_permille enters characterization_identifiable (and "
    "LabAttribLean.characterizationIdentifiable) only as an extra conjunct, and the search "
    "overwrites only that field of the existing telemetry. A conjunct can turn an identifiable "
    "run into AMBIGUOUS_CHARACTERIZATION but never the reverse, so on any data this wiring "
    "resolves 0 ambiguous runs and adds 0 false positives; it can only demote certified calls."
)


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return "<outside repository>"


# Pinned assets each suite reads (A-Lab dataset.json is not used by this script).
SUITE_ASSET_IDS: dict[str, tuple[str, ...]] = {
    "xrdml": tuple(
        f"alab_{n}" for n in (
            "000_xrdml", "000_spinel_cif", "003_xrdml", "003_spinel_cif", "006_xrdml",
            "006_spinel_cif", "007_xrdml", "007_spinel_cif", "010_xrdml", "010_licl_cif",
            "010_mncl2_cif", "071_xrdml", "071_nicl2_cif", "071_spinel_cif", "099_xrdml",
            "099_li6fecl8_cif", "099_tacl5_cif", "271_xrdml", "271_li6incl12_cif", "271_ycl3_cif",
        )
    ),
    "massspecgym": ("massspecgym_slice",),
}


def suite_assets_ready(data_dir: Path, suite: str, *, fetch: bool) -> tuple[bool, str]:
    """Verify one suite's pinned assets by SHA-256; with ``fetch``, download only missing ones.

    Downloads go through ``ensure_pinned_assets`` restricted to this suite's assets, so an
    unrelated pinned asset whose upstream changed cannot block the suite.
    """
    import benchmark_real_spectra as brs

    wanted = [a for a in brs.PINNED_REAL_SPECTRA_ASSETS if a.asset_id in SUITE_ASSET_IDS[suite]]
    assert len(wanted) == len(SUITE_ASSET_IDS[suite])

    def _bad() -> list[str]:
        out = []
        for a in wanted:
            path = data_dir / a.relative_path
            if not path.is_file():
                out.append(f"{a.asset_id} ({a.relative_path}): file missing")
            elif brs._sha256_file(path) != a.sha256:
                out.append(f"{a.asset_id} ({a.relative_path}): SHA-256 mismatch")
        return out

    bad = _bad()
    if bad and fetch:
        missing = tuple(a for a in wanted if not (data_dir / a.relative_path).is_file())
        saved = brs.PINNED_REAL_SPECTRA_ASSETS
        brs.PINNED_REAL_SPECTRA_ASSETS = missing
        try:
            brs.ensure_pinned_assets(data_dir, offline=False)
        except Exception as exc:  # network or digest failure: report it, do not guess
            return False, f"fetch failed: {type(exc).__name__}: {exc}"
        finally:
            brs.PINNED_REAL_SPECTRA_ASSETS = saved
        bad = _bad()
    if bad:
        return False, "; ".join(bad)
    return True, f"{len(wanted)} pinned asset(s) SHA-256 verified"


def build_receipt(data_dir: Path, *, fetch: bool = False) -> dict[str, Any]:
    baselines = committed_baselines()
    receipt: dict[str, Any] = {
        "issue": 22,
        "benchmark": "multi_hypothesis_real_cases",
        "min_hypothesis_margin_permille": MIN_HYPOTHESIS_MARGIN_PERMILLE,
        "search_config": {
            "xrdml": SEARCH_CONFIG,
            "massspecgym": {**MSMS_SEARCH_CONFIG, "n_candidates": MSMS_N_CANDIDATES,
                            "bin_tolerance_da": MSMS_BIN_TOLERANCE_DA},
        },
        "baseline": baselines,
        "structural_bound": {
            "margin_is_conjunct_only": True,
            "max_ambiguous_runs_resolvable": 0,
            "max_new_false_positives": 0,
            "note": STRUCTURAL_NOTE,
        },
    }
    assets: dict[str, Any] = {"data_dir": _relative(data_dir)}
    after: dict[str, Any] = {}
    t0 = time.perf_counter()
    for suite, runner in (
        ("xrdml", lambda: run_xrdml(data_dir)),
        ("massspecgym", lambda: run_massspecgym(data_dir, baselines["massspecgym"])),
    ):
        ok, detail = suite_assets_ready(data_dir, suite, fetch=fetch)
        assets[suite] = {"verified": ok, "detail": detail}
        after[suite] = runner() if ok else None

    measured = [k for k, v in after.items() if v is not None]
    if measured:
        resolved = sum(after[k]["transitions"]["ambiguous_runs_resolved"] for k in measured)
        new_fp = sum(after[k]["transitions"]["new_false_positives"] for k in measured)
    else:
        resolved = new_fp = None
    receipt.update({
        "status": ("evaluated" if len(measured) == len(after)
                   else "partial" if measured else "assets_unavailable_offline"),
        "suites_measured": measured,
        "assets": assets,
        "after": after,
        "ambiguous_runs_resolved": resolved,
        "new_false_positives": new_fp,
        "kill_criterion": {
            **kill_read(resolved, new_fp),
            "measured_on": measured,
            "structural_read": "killed: the conjunct-only wiring cannot resolve any "
                               f"ambiguous run (0 < {KILL_MIN_RESOLVED})",
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    })
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--fetch", action="store_true",
                    help="download missing pinned assets for these suites (SHA-256 verified)")
    args = ap.parse_args(argv)
    receipt = build_receipt(Path(args.data_dir), fetch=args.fetch)
    out = Path(args.output)
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"status={receipt['status']} resolved={receipt['ambiguous_runs_resolved']} "
          f"new_fp={receipt['new_false_positives']} -> {_relative(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
