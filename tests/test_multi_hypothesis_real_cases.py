"""Committed receipt for the multi-hypothesis search on the in-repo real cases (issue #22)."""

import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from lab_attrib.blame import (
    MIN_HYPOTHESIS_MARGIN_PERMILLE,
    AssayTelemetry,
    AttributionOutcome,
    SpectralFitMethod,
    attribute_assay_outcome,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import benchmark_multi_hypothesis_real as mhr  # noqa: E402

RECEIPT = REPO_ROOT / "results" / "multi_hypothesis_real_cases.json"
CP = AttributionOutcome.CERTIFIED_POSITIVE.value
AMB = AttributionOutcome.AMBIGUOUS_CHARACTERIZATION.value


@pytest.fixture(scope="module")
def receipt() -> dict:
    return json.loads(RECEIPT.read_text(encoding="utf-8"))


def test_receipt_shape(receipt: dict) -> None:
    for key in ("issue", "benchmark", "status", "min_hypothesis_margin_permille", "search_config",
                "baseline", "structural_bound", "assets", "after", "ambiguous_runs_resolved",
                "new_false_positives", "kill_criterion"):
        assert key in receipt, key
    assert receipt["issue"] == 22
    assert receipt["status"] in ("assets_unavailable_offline", "partial", "evaluated")
    assert receipt["min_hypothesis_margin_permille"] == MIN_HYPOTHESIS_MARGIN_PERMILLE
    assert set(receipt["after"]) == {"xrdml", "massspecgym"}
    assert not receipt["assets"]["data_dir"].startswith("/")
    for suite in ("xrdml", "massspecgym"):
        assert receipt["assets"][suite]["verified"] is (receipt["after"][suite] is not None)
    assert receipt["suites_measured"] == [k for k, v in receipt["after"].items() if v is not None]


def test_baselines_match_committed_benchmark(receipt: dict) -> None:
    assert receipt["baseline"] == mhr.committed_baselines()
    msg = receipt["baseline"]["massspecgym"]
    xrd = receipt["baseline"]["xrdml"]
    assert msg["n_cases"] == msg["n_single_compound"] + msg["n_chimera"] == 110
    assert msg["fdr_pct"] == round(100.0 * msg["fp"] / (msg["tp"] + msg["fp"]), 2) == 36.73
    assert xrd["recall_pct"] == round(100.0 * xrd["tp"] / (xrd["tp"] + xrd["fn"]), 2) == 75.0
    assert len(xrd["ambiguous_scans"]) <= xrd["n_scans"] == 8


def test_measured_fields_consistent_with_status(receipt: dict) -> None:
    kill = receipt["kill_criterion"]
    measured = receipt["suites_measured"]
    assert kill["measured_on"] == measured
    if not measured:
        assert receipt["status"] == "assets_unavailable_offline"
        assert receipt["ambiguous_runs_resolved"] is None
        assert receipt["new_false_positives"] is None
        assert kill["measured"] is False and kill["killed"] is None
        return

    n_expected = {"xrdml": receipt["baseline"]["xrdml"]["n_scans"],
                  "massspecgym": receipt["baseline"]["massspecgym"]["n_cases"]}
    for suite in measured:
        block = receipt["after"][suite]
        assert block["transitions"]["n_cases"] == n_expected[suite]
        assert block["before"] == mhr.positive_metrics(block["cases"], "before")
        assert block["after"] == mhr.positive_metrics(block["cases"], "after")
        assert block["transitions"] == mhr.transition_counts(block["cases"])
        # The rerun gate must reproduce the committed baseline before the margin is applied.
        for k in ("tp", "fp", "fn", "fdr_pct", "recall_pct"):
            assert block["before"][k] == receipt["baseline"][suite][k], (suite, k)
    assert receipt["ambiguous_runs_resolved"] == sum(
        receipt["after"][s]["transitions"]["ambiguous_runs_resolved"] for s in measured
    )
    assert receipt["new_false_positives"] == sum(
        receipt["after"][s]["transitions"]["new_false_positives"] for s in measured
    )
    assert {k: v for k, v in kill.items() if k in mhr.kill_read(0, 0)} == mhr.kill_read(
        receipt["ambiguous_runs_resolved"], receipt["new_false_positives"]
    )
    bound = receipt["structural_bound"]
    assert receipt["ambiguous_runs_resolved"] <= bound["max_ambiguous_runs_resolvable"]
    assert receipt["new_false_positives"] <= bound["max_new_false_positives"]


def test_committed_measurement_values(receipt: dict) -> None:
    # Values measured on the SHA-256-verified pinned cache (both suites).
    assert receipt["status"] == "evaluated"
    assert receipt["suites_measured"] == ["xrdml", "massspecgym"]
    xrd, msg = receipt["after"]["xrdml"], receipt["after"]["massspecgym"]
    assert all(c["before_matches_committed"] for c in xrd["cases"])
    assert msg["before_matches_committed"] and msg["threshold_matches_committed"]

    assert xrd["after"] == {"tp": 3, "fp": 0, "fn": 1, "fdr_pct": 0.0, "recall_pct": 75.0}
    assert xrd["transitions"]["ambiguous_before"] == xrd["transitions"]["ambiguous_after"] == 5
    assert msg["after"] == {"tp": 12, "fp": 6, "fn": 69, "fdr_pct": 33.33, "recall_pct": 14.81}
    assert msg["transitions"]["certified_runs_demoted_to_ambiguous"] == 31

    assert receipt["ambiguous_runs_resolved"] == 0
    assert receipt["new_false_positives"] == 0
    kill = receipt["kill_criterion"]
    assert kill["killed"] is True
    assert kill["fewer_than_min_resolved"] is True
    assert kill["any_new_false_positive"] is False


def test_structural_bound_margin_conjunct_never_resolves_ambiguity() -> None:
    # The margin is the only field the search writes; raising or lowering it must never move a
    # run out of AMBIGUOUS_CHARACTERIZATION or create a certified call that the default lacked.
    count = 0
    for det, prec, rwp, snr, sig, fit in itertools.product(
        (True, False), (0, 151), (35, 150, 201), (40, 60), (True, False),
        (SpectralFitMethod.RIETVELD, SpectralFitMethod.STICK_NNLS),
    ):
        base = AssayTelemetry(
            dispense_error_permille=0, aspiration_clean=True, incubation_window_clean=True,
            seal_intact=True, positive_control_passed=True, blank_uncontaminated=True,
            detector_calibrated=det, precursor_overlap_permille=prec,
            spectral_residual_permille=rwp, snr_tenths=snr, target_signal_present=sig,
            fit_method=fit,
        )
        before = attribute_assay_outcome(base).value
        for m in (0, MIN_HYPOTHESIS_MARGIN_PERMILLE - 1, MIN_HYPOTHESIS_MARGIN_PERMILLE, 1000):
            after = attribute_assay_outcome(replace(base, hypothesis_margin_permille=m)).value
            assert after in (before, AMB)
            count += 1
    assert count == 384


def test_bookkeeping_helpers() -> None:
    cases = [
        {"before": AMB, "after": CP, "call_correct": True, "counts_as_fn": True},
        {"before": AMB, "after": CP, "call_correct": False, "counts_as_fn": False},
        {"before": CP, "after": AMB, "call_correct": True, "counts_as_fn": True},
        {"before": CP, "after": CP, "call_correct": False, "counts_as_fn": True},
    ]
    assert mhr.positive_metrics(cases, "before") == {
        "tp": 1, "fp": 1, "fn": 1, "fdr_pct": 50.0, "recall_pct": 50.0}
    assert mhr.positive_metrics(cases, "after") == {
        "tp": 1, "fp": 2, "fn": 1, "fdr_pct": 66.67, "recall_pct": 50.0}
    t = mhr.transition_counts(cases)
    assert t["ambiguous_runs_resolved"] == 2
    assert t["new_false_positives"] == 1
    assert t["certified_runs_demoted_to_ambiguous"] == 1
    assert mhr.kill_read(2, 1)["killed"] is True
    assert mhr.kill_read(5, 0)["killed"] is False
    assert mhr.kill_read(None, 0)["killed"] is None
    assert mhr.margin_gated_outcome(CP, MIN_HYPOTHESIS_MARGIN_PERMILLE - 1) == AMB
    assert mhr.margin_gated_outcome(CP, MIN_HYPOTHESIS_MARGIN_PERMILLE) == CP
    assert mhr.margin_gated_outcome(AMB, 1000) == AMB


def test_bin_peak_lists_merges_within_tolerance() -> None:
    binned = mhr.bin_peak_lists([
        ((100.00, 150.0), (2.0, 1.0)),
        ((100.015, 200.0), (4.0, 4.0)),
    ])
    # 100.00 / 100.015 share a cluster; 150 and 200 are separate.
    assert binned == [[1.0, 0.5, 0.0], [1.0, 0.0, 1.0]]
