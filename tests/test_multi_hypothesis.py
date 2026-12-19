"""Multi-hypothesis phase search ahead of the identifiability gate (issue #22)."""

import math

import numpy as np
import pytest

from lab_attrib.blame import (
    MIN_HYPOTHESIS_MARGIN_PERMILLE,
    AssayTelemetry,
    AttributionOutcome,
    attribute_assay_outcome,
    characterization_identifiable,
)
from lab_attrib.multi_hypothesis import (
    bic_score,
    multi_hypothesis_phase_search,
    resolve_multi_hypothesis,
    telemetry_with_margin,
)
from lab_attrib.xrd_deconvolve import build_gaussian_spectrum

GRID = np.linspace(10.0, 80.0, 350)


def _peak(center: float, width: float = 1.2) -> np.ndarray:
    return np.asarray(build_gaussian_spectrum(GRID, [(center, 1.0, width)]), dtype=float)


def _clean_telemetry(margin: int) -> AssayTelemetry:
    return AssayTelemetry(
        dispense_error_permille=0, aspiration_clean=True, incubation_window_clean=True,
        seal_intact=True, positive_control_passed=True, blank_uncontaminated=True,
        detector_calibrated=True, precursor_overlap_permille=0, spectral_residual_permille=0,
        snr_tenths=100, target_signal_present=True, hypothesis_margin_permille=margin,
    )


def test_bic_score_rewards_lower_sse_and_penalizes_params():
    assert bic_score(1.0, 100, 1) < bic_score(10.0, 100, 1)
    assert bic_score(1.0, 100, 1) < bic_score(1.0, 100, 3)
    with pytest.raises(ValueError):
        bic_score(1.0, 0, 1)


def test_degenerate_duplicate_phase_yields_zero_margin():
    # Two identical dictionary columns -> {dup0, C} and {dup1, C} fit identically -> margin 0.
    a = _peak(30.0)
    c = _peak(50.0)
    d = _peak(65.0)
    dictionary = np.stack([a, a.copy(), c, d], axis=1)
    rng = np.random.default_rng(0)
    y = a + c + rng.normal(0.0, 0.05, size=GRID.size)
    res = multi_hypothesis_phase_search(y, dictionary, max_phases=2)
    assert res.hypothesis_margin_permille == 0
    assert res.hypothesis_margin_permille < MIN_HYPOTHESIS_MARGIN_PERMILLE


def test_distinct_phases_give_high_margin():
    a = _peak(30.0)
    b = _peak(40.0)
    c = _peak(50.0)
    d = _peak(65.0)
    dictionary = np.stack([a, b, c, d], axis=1)
    y = c + d
    res = multi_hypothesis_phase_search(y, dictionary, max_phases=2)
    assert set(res.best.phases) == {2, 3}
    assert res.hypothesis_margin_permille >= MIN_HYPOTHESIS_MARGIN_PERMILLE
    assert 0 <= res.hypothesis_margin_permille <= 1000


def test_single_phase_dictionary_is_fully_identifiable():
    a = _peak(30.0)
    res = multi_hypothesis_phase_search(a, a[:, None], max_phases=1)
    assert res.hypothesis_margin_permille == 1000
    assert len(res.hypotheses) == 1


def test_margin_feeds_identifiability_gate():
    # Low margin fails the gate even when every other analytical check is clean.
    low = _clean_telemetry(MIN_HYPOTHESIS_MARGIN_PERMILLE - 1)
    high = _clean_telemetry(MIN_HYPOTHESIS_MARGIN_PERMILLE)
    assert not characterization_identifiable(low)
    assert attribute_assay_outcome(low) is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION
    assert characterization_identifiable(high)
    assert attribute_assay_outcome(high) is AttributionOutcome.CERTIFIED_POSITIVE
    assert "AMBIGUOUS_MULTI_HYPOTHESIS_PHASE_SET" in low.violated_characterization_clauses()


def test_resolve_multi_hypothesis_routes_ambiguous_to_gate():
    a = _peak(30.0)
    c = _peak(50.0)
    d = _peak(65.0)
    dictionary = np.stack([a, a.copy(), c, d], axis=1)
    rng = np.random.default_rng(1)
    y = a + c + rng.normal(0.0, 0.05, size=GRID.size)
    base = _clean_telemetry(1000)
    res, telemetry = resolve_multi_hypothesis(y, dictionary, base_telemetry=base, max_phases=2)
    assert telemetry.hypothesis_margin_permille == res.hypothesis_margin_permille == 0
    assert attribute_assay_outcome(telemetry) is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION


def test_telemetry_with_margin_preserves_other_fields():
    base = _clean_telemetry(1000)
    out = telemetry_with_margin(base, 5)
    assert out.hypothesis_margin_permille == 5
    assert out.detector_calibrated == base.detector_calibrated
    assert out.snr_tenths == base.snr_tenths


def test_result_to_dict_roundtrips():
    a = _peak(30.0)
    b = _peak(40.0)
    dictionary = np.stack([a, b], axis=1)
    res = multi_hypothesis_phase_search(a + b, dictionary, max_phases=2)
    payload = res.to_dict()
    assert payload["n_points"] == GRID.size
    assert payload["hypotheses"]
    assert all("bic" in h for h in payload["hypotheses"])
    assert math.isfinite(payload["hypotheses"][0]["bic"])


def test_default_telemetry_margin_keeps_existing_cases_identifiable():
    # Telemetry built without a margin defaults to 1000 and still certifies.
    t = AssayTelemetry(
        dispense_error_permille=0, aspiration_clean=True, incubation_window_clean=True,
        seal_intact=True, positive_control_passed=True, blank_uncontaminated=True,
        detector_calibrated=True, precursor_overlap_permille=0, spectral_residual_permille=0,
        snr_tenths=100, target_signal_present=False,
    )
    assert t.hypothesis_margin_permille == 1000
    assert characterization_identifiable(t)


def test_committed_demo_receipt():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / "multi_hypothesis_demo.json"
    d = json.loads(path.read_text())
    by_case = {c["case"]: c for c in d["cases"]}
    assert by_case["degenerate_duplicate_phase"]["result"]["hypothesis_margin_permille"] == 0
    assert by_case["degenerate_duplicate_phase"]["gate_outcome"] == "AMBIGUOUS_CHARACTERIZATION"
    assert by_case["identifiable_two_phase"]["gate_outcome"] == "CERTIFIED_POSITIVE"
    assert d["min_hypothesis_margin_permille"] == MIN_HYPOTHESIS_MARGIN_PERMILLE


def test_zero_weight_superset_does_not_collapse_margin():
    """Issue #26: superset with zero-weight extra phase must not zero out hypothesis margin."""
    import numpy as np
    from lab_attrib.multi_hypothesis import multi_hypothesis_phase_search

    n = 60
    d = np.zeros((n, 3))
    d[5:10, 0] = 1.0
    d[25:30, 1] = 1.0
    d[45:50, 2] = 1.0
    y = d[:, 0].copy()
    y[35:40] += 0.05
    res = multi_hypothesis_phase_search(y, d, max_phases=2)
    assert res.hypotheses[0].phases == (0,)
    assert res.hypothesis_margin_permille > 500
