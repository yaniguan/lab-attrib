"""Tests for Pipeline 7: Autonomous Synthesis Execution + Spectral Residual Attribution Pipeline."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pytest

from lab_attrib import (
    ALL_ATTRIBUTION_HYPOTHESES,
    BUNDLED_AUNP_ATTRIB_CSV,
    FAILURE_HYPOTHESES,
    SYNTHESIS_LOG_DATASETS,
    AttributionOutcome,
    AttributionThresholds,
    DiagnosticAction,
    analyze_uv_vis_spectrum_stdlib,
    attribute_synthesis_run,
    build_alab_reference_synthesis_fixtures,
    load_bundled_aunp_synthesis_records,
    parse_alab_synthesis_record,
    parse_aunp_execution_json,
    quantify_operational_deviations,
    run_synthesis_attribution_pipeline,
)
from lab_attrib.synthesis_log_pipeline import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_RESOURCE_BYTES = 45 * 1024


def _load_fetch_synthesis_script() -> Any:
    script_path = REPO_ROOT / "scripts" / "fetch_synthesis_logs.py"
    spec = importlib.util.spec_from_file_location("_fetch_synth_logs_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bundled_aunp_cc_by_resource_provenance_and_size() -> None:
    assert BUNDLED_AUNP_ATTRIB_CSV.is_file()
    n_bytes = BUNDLED_AUNP_ATTRIB_CSV.stat().st_size
    assert 1024 < n_bytes <= MAX_RESOURCE_BYTES

    header_lines = BUNDLED_AUNP_ATTRIB_CSV.read_text(encoding="utf-8").splitlines()[:7]
    header_text = "\n".join(header_lines)
    assert "10.5281/zenodo.17786205" in header_text
    assert "CC-BY-4.0" in header_text
    assert "SHA-256" in header_text

    for ds_id, meta in SYNTHESIS_LOG_DATASETS.items():
        assert meta["dataset_id"] == ds_id
        assert meta["commercial_use_ok"] is True
        assert meta["spdx_license"] == "CC-BY-4.0"


def test_aunp_raw_json_ingestor_and_stdlib_uv_vis_analyzer() -> None:
    wl = [280.0 + 1.0 * i for i in range(570)]
    # Clean longitudinal AuNR plasmon peak at 740 nm
    spec_clean = [
        0.03
        + 0.24 * math.exp(-0.5 * ((w - 520.0) / 20.0) ** 2)
        + 1.05 * math.exp(-0.5 * ((w - 740.0) / 36.0) ** 2)
        for w in wl
    ]
    summary = analyze_uv_vis_spectrum_stdlib(wl, spec_clean)
    assert summary.target_signal_present is True
    assert abs(summary.peak_position - 740.0) <= 2.0
    assert summary.primary_metric_value == pytest.approx(1.08, abs=0.05)
    assert summary.detector_saturated_or_corrupt is False

    raw_json = {
        "metadata": {
            "temperature": 25,
            "humidity": "68%",
            "jobSubmitTime": "2025-03-10 10:37:46",
            "jobStartTime": "2025-03-10 10:37:46",
            "jobWaitingTime(sec)": 0.02,
            "jobFinishTime": "2025-03-10 12:19:41",
        },
        "algorithm": {"surrogateModel": "GPC", "sampling_method": "latin"},
        "process": {
            "Synthesis": [
                {
                    "Module": "BatchSynthesis",
                    "Data": [
                        {"Task": "BatchSynthesis_Heat", "Data": {"Temperature": {"Value": 30}, "Device": {"Stirrer_0": {"Temperature": 28}}}},
                        {"Task": "BatchSynthesis_AddSolution", "Data": {"Solution": "gold", "Volume": 400.0}},
                        {"Task": "BatchSynthesis_AddSolution", "Data": {"Solution": "AgNO3", "Volume": 80.0}},
                        {"Task": "BatchSynthesis_AddSolution", "Data": {"Solution": "HCl", "Volume": 150.0}},
                        {"Task": "BatchSynthesis_AddSolution", "Data": {"Solution": "AscorbicAcid", "Volume": {"Value": 80}}},
                        {"Task": "BatchSynthesis_AddSolution", "Data": {"Solution": "goldSeed", "Volume": 2000.0}},
                    ],
                }
            ]
        },
        "result": {
            "UV_GetAbs": {
                "Data": {
                    "Name": "C:/Data/20250310_121941_Abs_AgNP.json",
                    "Wavelength": wl,
                    "RawSpectrum": spec_clean,
                }
            }
        },
    }
    rec = parse_aunp_execution_json(raw_json, sample_id="AUNP_TEST_01")
    pkt = attribute_synthesis_run(rec)
    assert pkt.primary_hypothesis == "nominal_certified_positive"
    assert pkt.attribution_report.outcome is AttributionOutcome.CERTIFIED_POSITIVE
    assert pkt.attribution_report.admit_to_memory is True
    assert pkt.attribution_report.lean_theorem_tag == "LabAttribLean.certified_positive_sound"
    assert sum(pkt.hypothesis_scores.values()) == pytest.approx(1.0)


def test_all_five_failure_hypotheses_and_certified_ledger_on_alab_fixtures() -> None:
    alab_records = build_alab_reference_synthesis_fixtures()
    assert len(alab_records) == 6

    result = run_synthesis_attribution_pipeline(alab_records)
    # Exactly 1 of each of the 5 failure hypotheses + 1 nominal certified positive hit
    for hyp in ALL_ATTRIBUTION_HYPOTHESES:
        assert result["hypothesis_counts"][hyp] == 1, f"Expected 1 {hyp}, got {result['hypothesis_counts']}"

    # Only CERTIFIED_NEGATIVE (intrinsic_chemistry_infeasible) and CERTIFIED_POSITIVE enter ledger
    assert result["certified_ledger"]["n_admitted"] == 2
    assert result["certified_ledger"]["n_quarantined"] == 4
    assert result["certified_ledger"]["chain_valid"] is True

    by_id = {p["sample_id"]: p for p in result["packets"]}
    assert by_id["ALAB-SYNTH-DOSING-001"]["primary_hypothesis"] == "dosing_fault"
    assert by_id["ALAB-SYNTH-DOSING-001"]["attribution"]["action"] == DiagnosticAction.RETRY_ROBOT.value
    assert by_id["ALAB-SYNTH-DOSING-001"]["operational_deviations"]["dosing_error_pct"] > 20.0

    assert by_id["ALAB-SYNTH-THERMAL-002"]["primary_hypothesis"] == "thermal_fault"
    assert by_id["ALAB-SYNTH-THERMAL-002"]["operational_deviations"]["thermal_overshoot_c"] == pytest.approx(42.0)

    assert by_id["ALAB-SYNTH-TRANSFER-003"]["primary_hypothesis"] == "transfer_delay_oxidation"
    assert by_id["ALAB-SYNTH-TRANSFER-003"]["operational_deviations"]["queue_stall_s"] == pytest.approx(3300.0)

    assert by_id["ALAB-SYNTH-GHOST-004"]["primary_hypothesis"] == "instrument_artifact"
    assert by_id["ALAB-SYNTH-GHOST-004"]["attribution"]["outcome"] == AttributionOutcome.AMBIGUOUS_CHARACTERIZATION.value
    assert by_id["ALAB-SYNTH-GHOST-004"]["orthogonal_routing"]["selected_modality"] == "Raman"

    assert by_id["ALAB-SYNTH-INFEASIBLE-005"]["primary_hypothesis"] == "intrinsic_chemistry_infeasible"
    assert by_id["ALAB-SYNTH-INFEASIBLE-005"]["attribution"]["outcome"] == AttributionOutcome.CERTIFIED_NEGATIVE.value
    assert by_id["ALAB-SYNTH-INFEASIBLE-005"]["attribution"]["lean_theorem_tag"] == "LabAttribLean.certified_negative_sound"

    assert by_id["ALAB-SYNTH-HIT-006"]["primary_hypothesis"] == "nominal_certified_positive"
    assert by_id["ALAB-SYNTH-HIT-006"]["attribution"]["outcome"] == AttributionOutcome.CERTIFIED_POSITIVE.value


def test_real_extracted_119_aunp_synthesis_attribution_end_to_end() -> None:
    aunp_records = load_bundled_aunp_synthesis_records()
    assert len(aunp_records) == 119

    summary = run_synthesis_attribution_pipeline(aunp_records)
    assert summary["n_records"] == 119
    assert summary["certified_ledger"]["chain_valid"] is True
    # Real dataset contains prolonged >4h queue-stall runs, spectral shoulder artifacts,
    # clean non-nucleating negatives, and clean plasmonic AuNP hits
    assert summary["hypothesis_counts"]["transfer_delay_oxidation"] >= 8
    assert summary["hypothesis_counts"]["instrument_artifact"] >= 10
    assert summary["hypothesis_counts"]["intrinsic_chemistry_infeasible"] >= 20
    assert summary["hypothesis_counts"]["nominal_certified_positive"] >= 50
    assert (
        summary["certified_ledger"]["n_admitted"]
        == summary["outcome_counts"]["CERTIFIED_POSITIVE"]
        + summary["outcome_counts"]["CERTIFIED_NEGATIVE"]
    )


def test_operational_deviation_quantifier_edge_cases() -> None:
    rec = parse_alab_synthesis_record(
        {
            "sample_id": "ALAB-MISSING-DOSE",
            "powder_dosing": {
                "target_masses_mg": {"LiCl": 100.0, "MgCl2": 100.0},
                "actual_masses_mg": {"LiCl": 100.0, "MgCl2": 0.0},
            },
            "furnace": {"setpoint_temp_c": 550.0, "actual_peak_temp_c": 550.0},
            "transfer": {"queue_or_air_exposure_s": 10.0},
            "xrd": {"weight_fractions_of_each_phases": {"LiCl": 1.0}, "Rwp (%)": "5.0%"},
        }
    )
    dev = quantify_operational_deviations(rec, AttributionThresholds())
    assert dev.missing_reagent_dispense is True
    assert dev.dosing_error_pct == 100.0
    pkt = attribute_synthesis_run(rec)
    assert pkt.primary_hypothesis == "dosing_fault"
    assert "ASPIRATION_CAVITATION_OR_CLOG" in pkt.attribution_report.violated_execution_clauses


def test_cli_and_fetch_script_entrypoints(capsys: pytest.CaptureFixture[str]) -> None:
    assert set(FAILURE_HYPOTHESES) == {
        "dosing_fault",
        "thermal_fault",
        "transfer_delay_oxidation",
        "instrument_artifact",
        "intrinsic_chemistry_infeasible",
    }

    rc_list = cli_main(["--list-datasets", "--json"])
    assert rc_list == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 2

    rc_run = cli_main(["--json"])
    assert rc_run == 0
    payload = json.loads(capsys.readouterr().out)
    assert "aunp_autonomous_17786205" in payload
    assert "alab_solid_state_synthesis" in payload
    assert payload["aunp_autonomous_17786205"]["n_records"] == 119

    fetch_mod = _load_fetch_synthesis_script()
    rc_flist = fetch_mod.main(["--list", "--json"])
    assert rc_flist == 0
    flisted = json.loads(capsys.readouterr().out)
    assert {d["dataset_id"] for d in flisted} == set(SYNTHESIS_LOG_DATASETS.keys())
