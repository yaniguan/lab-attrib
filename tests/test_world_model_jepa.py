"""Tests for `AttribJEPA` Joint Execution-Spectrum World Model & Orthogonal Assay Router."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from lab_attrib.world_model_jepa import (
    ATTRIBUTION_VERDICTS,
    BUNDLED_AUNP_CSV,
    EXECUTION_STEP_NAMES,
    ORTHOGONAL_ASSAY_ACTIONS,
    AttribJEPA,
    AttribJEPASpec,
    DiagnosticDisambiguationIntent,
    effective_rank,
    evaluate_attrib_jepa_loao,
    load_aunp_and_multimodal_attribution_dataset,
    sliced_w2_distance,
    split_conformal_quantile,
)


def test_attrib_jepa_spec_immutability_and_validation() -> None:
    spec = AttribJEPASpec()
    with pytest.raises(FrozenInstanceError):
        spec.d_model = 128  # type: ignore[misc]

    with pytest.raises(ValueError, match="conformal_alpha"):
        AttribJEPASpec(conformal_alpha=0.0)
    with pytest.raises(ValueError, match="min_cf_snr_over_null"):
        AttribJEPASpec(min_cf_snr_over_null=1.0)
    with pytest.raises(ValueError, match="backend"):
        AttribJEPASpec(backend="tensorflow")


def test_real_aunp_csv_ingestion_and_strict_loao_cohort_splits() -> None:
    assert BUNDLED_AUNP_CSV.is_file(), f"Expected real AuNP CSV at {BUNDLED_AUNP_CSV}"
    bundle = load_aunp_and_multimodal_attribution_dataset(
        test_group_id=4,
        calib_group_id=3,
        seed=42,
    )
    assert bundle["n_real_aunp_rows"] == 119
    assert any(sid.startswith("AUNP_EVAL_") for sid in bundle["sample_ids"])
    assert any(sid.startswith("AUNP_AL_") for sid in bundle["sample_ids"])

    gids = bundle["group_ids"]
    splits = bundle["split_ids"]
    tr_g = set(gids[splits == 0].tolist())
    ca_g = set(gids[splits == 1].tolist())
    te_g = set(gids[splits == 2].tolist())

    assert ca_g == {3}
    assert te_g == {4}
    assert tr_g.isdisjoint(ca_g)
    assert tr_g.isdisjoint(te_g)

    with pytest.raises(ValueError, match="disjoint"):
        load_aunp_and_multimodal_attribution_dataset(test_group_id=2, calib_group_id=2)


def test_counterfactual_step_intervention_disentangles_artifact_from_true_negative() -> None:
    spec = AttribJEPASpec(epochs=60, seed=42)
    bundle = load_aunp_and_multimodal_attribution_dataset(
        test_group_id=4,
        calib_group_id=3,
        seed=42,
    )
    model = AttribJEPA(spec=spec)
    fit_stats = model.fit(
        bundle["recipes"],
        bundle["exec_actions"],
        bundle["spectra"],
        bundle["verdict_ids"],
        bundle["split_ids"],
        batch_ids=bundle["batch_ids"],
        optimal_assays=bundle["optimal_assays"],
    )
    assert np.isfinite(fit_stats["final_train_loss"])
    assert np.isfinite(model.conformal_q)

    te = bundle["split_ids"] == 2
    # Batch metatoken zeroing invariance at inference
    z_b0 = model.encode_spectrum(
        bundle["spectra"][te],
        batch_ids=np.zeros(int(np.sum(te)), dtype=np.int64),
        inference_zero_metatoken=True,
    )
    z_b3 = model.encode_spectrum(
        bundle["spectra"][te],
        batch_ids=np.full(int(np.sum(te)), 3, dtype=np.int64),
        inference_zero_metatoken=True,
    )
    np.testing.assert_allclose(z_b0, z_b3, atol=1e-6)
    assert effective_rank(z_b0) >= spec.min_erank

    # Pick held-out EXECUTION_ARTIFACT (dosing_step fault) and TRUE_CHEMICAL_NEGATIVE samples
    te_idxs = np.where(te)[0]
    art_idxs = [i for i in te_idxs if bundle["verdict_ids"][i] == 1 and bundle["fault_steps"][i] == 0]
    neg_idxs = [i for i in te_idxs if bundle["verdict_ids"][i] == 0]
    assert art_idxs and neg_idxs

    res_art = model.attribute_run_counterfactual(
        bundle["recipes"][art_idxs[0]],
        bundle["exec_actions"][art_idxs[0]],
        bundle["spectra"][art_idxs[0]],
        sample_id=bundle["sample_ids"][art_idxs[0]],
        seed=11,
    )
    assert res_art.verdict == "EXECUTION_ARTIFACT"
    assert res_art.dominant_fault_step == "dosing_step"
    assert res_art.dominant_step_w2 > res_art.inert_step_null_w2
    assert res_art.dominant_step_w2 > res_art.random_perm_null_w2
    assert res_art.counterfactual_snr >= spec.min_cf_snr_over_null

    res_neg = model.attribute_run_counterfactual(
        bundle["recipes"][neg_idxs[0]],
        bundle["exec_actions"][neg_idxs[0]],
        bundle["spectra"][neg_idxs[0]],
        sample_id=bundle["sample_ids"][neg_idxs[0]],
        seed=12,
    )
    assert res_neg.verdict == "TRUE_CHEMICAL_NEGATIVE"
    assert res_neg.dominant_fault_step is None


def test_orthogonal_assay_intent_router_lcms_pxrd_raman_and_feasibility_shields() -> None:
    bundle = load_aunp_and_multimodal_attribution_dataset(seed=42)
    model = AttribJEPA(spec=AttribJEPASpec(epochs=50, seed=42))
    model.fit(
        bundle["recipes"],
        bundle["exec_actions"],
        bundle["spectra"],
        bundle["verdict_ids"],
        bundle["split_ids"],
        batch_ids=bundle["batch_ids"],
        optimal_assays=bundle["optimal_assays"],
    )
    te_idxs = np.where(bundle["split_ids"] == 2)[0]
    solid_amb = next(
        i for i in te_idxs if bundle["verdict_ids"][i] == 2 and bundle["recipes"][i, 8] > 0.5
    )
    soln_amb = next(
        i for i in te_idxs if bundle["verdict_ids"][i] == 2 and bundle["recipes"][i, 8] < 0.5
    )

    # 1. Solid-state centrosymmetric crystal ambiguity -> Raman & LC-MS blocked -> routes to PXRD
    plan_pxrd = model.plan_orthogonal_assay_action(
        bundle["recipes"][solid_amb],
        bundle["spectra"][solid_amb],
        intent=DiagnosticDisambiguationIntent(
            available_sample_volume_ul=8.0,
            is_solid_state=True,
            centrosymmetric_crystal=True,
            multiphase_lattice_ambiguity=True,
        ),
        seed=21,
    )
    assert plan_pxrd.selected_assay == "PXRD"
    assert plan_pxrd.assay_snr_over_null > 1.5

    # 2. Solution-phase fluorescent mixture (>= 4 uL) -> Raman blocked by fluorescence -> LC-MS
    plan_lcms = model.plan_orthogonal_assay_action(
        bundle["recipes"][soln_amb],
        bundle["spectra"][soln_amb],
        intent=DiagnosticDisambiguationIntent(
            available_sample_volume_ul=10.0,
            is_solid_state=False,
            high_fluorescence=True,
        ),
        seed=22,
    )
    assert plan_lcms.selected_assay == "LC-MS"
    assert plan_lcms.selected_assay in ORTHOGONAL_ASSAY_ACTIONS

    # 3. Ultra-low sample volume (2.0 uL < 4.0 uL LC-MS minimum), non-fluorescent solution -> Raman
    plan_raman = model.plan_orthogonal_assay_action(
        bundle["recipes"][soln_amb],
        bundle["spectra"][soln_amb],
        intent=DiagnosticDisambiguationIntent(
            available_sample_volume_ul=2.0,
            is_solid_state=False,
            high_fluorescence=False,
        ),
        seed=23,
    )
    assert plan_raman.selected_assay == "Raman"

    # 4. Zero volume (0.5 uL) -> default-deny None
    plan_none = model.plan_orthogonal_assay_action(
        bundle["recipes"][soln_amb],
        bundle["spectra"][soln_amb],
        intent=DiagnosticDisambiguationIntent(available_sample_volume_ul=0.5),
        seed=24,
    )
    assert plan_none.selected_assay is None
    assert plan_none.feasible_assays == ()


def test_loao_benchmark_beats_dumb_and_classical_baselines() -> None:
    report = evaluate_attrib_jepa_loao(
        test_group_id=4,
        calib_group_id=3,
        spec=AttribJEPASpec(epochs=60, seed=42),
    )
    dumb = report["arms"]["dumb_majority"]
    ridge = report["arms"]["classical_ridge_attribution"]
    jepa = report["arms"]["attrib_jepa_counterfactual_router"]

    assert len(ATTRIBUTION_VERDICTS) == 4
    assert len(EXECUTION_STEP_NAMES) == 5
    assert jepa["verdict_accuracy"] > dumb["verdict_accuracy"]
    assert jepa["artifact_vs_negative_acc"] > dumb["artifact_vs_negative_acc"]
    assert jepa["orthogonal_assay_routing_acc"] > ridge["orthogonal_assay_routing_acc"]
    assert jepa["fault_step_localization_acc"] >= 0.75
    assert jepa["mean_artifact_cf_snr"] > jepa["mean_true_negative_cf_snr"]
    assert jepa["erank"] >= 3.5
    assert jepa["heldout_conformal_coverage"] >= 0.75


def test_w2_and_conformal_helpers() -> None:
    scores = np.linspace(0.1, 1.9, 19)
    assert split_conformal_quantile(scores, alpha=0.10) == pytest.approx(1.8)
    a = np.zeros((10, 8), dtype=np.float32)
    b = np.ones((10, 8), dtype=np.float32)
    assert sliced_w2_distance(a, b, n_projections=32, seed=0) > 0.5
