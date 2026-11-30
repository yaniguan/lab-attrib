"""Round 14 (`R14`) unit, parity, and performance tests for `deconvolve_batch_fista` & `plate_spatial`."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import pytest

from lab_attrib import (
    AttributionOutcome,
    BatchFISTAResult,
    DiagnosticAction,
    PlateFaultAttributionResult,
    PlateHardwareFault,
    attribute_assay_outcome,
    attribute_plate_batch,
    attribute_plate_hardware_faults,
    build_gaussian_spectrum,
    build_pseudo_voigt_spectrum,
    deconvolve_batch_fista,
    deconvolve_spectrum,
    deconvolve_spectrum_batch,
    diagnose_assay,
    elastic_nnls,
    well_index_to_label,
)
from lab_attrib.xrd_deconvolve import _build_bernstein_background_columns

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deconvolve_batch_fista_gram_lipschitz_mse_and_backend_parity() -> None:
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(1401)
    m_wells = 384
    n_chan = 512
    n_phases = 14
    grid = np.linspace(12.0, 72.0, n_chan).tolist()

    phase_cols = [
        build_pseudo_voigt_spectrum(
            grid,
            [
                (15.0 + 3.6 * j + 11.5 * k, max(0.25, 1.0 - 0.25 * k), 0.40, 0.45)
                for k in range(3)
                if 15.0 + 3.6 * j + 11.5 * k < 70.0
            ],
        )
        for j in range(n_phases)
    ]
    bg_cols = _build_bernstein_background_columns(n_chan, 2)
    all_cols = phase_cols + bg_cols
    k_tot = len(all_cols)
    d_mat = np.asarray(all_cols, dtype=np.float64).T  # (N_chan, K)

    c_true = np.zeros((m_wells, k_tot), dtype=np.float64)
    for m in range(m_wells):
        act = rng.choice(n_phases, size=3, replace=False)
        c_true[m, act] = rng.uniform(0.20, 1.35, size=3)
        c_true[m, n_phases:] = rng.uniform(0.01, 0.05, size=len(bg_cols))

    y_batch = np.clip(c_true @ d_mat.T + rng.normal(0.0, 0.012, size=(m_wells, n_chan)), 0.0, None)
    l1_vec = [0.035] * n_phases + [0.0] * len(bg_cols)
    l2_vec = [1e-6] * n_phases + [1e-4] * len(bg_cols)

    # Baseline per-well active-set elastic_nnls on a representative subset & full-batch timing
    t0 = time.perf_counter()
    base_mses = []
    base_objs = []
    base_weights = []
    for m in range(m_wells):
        r_el = elastic_nnls(
            all_cols, y_batch[m], l1_alpha=l1_vec, l2_alpha=l2_vec, tol=1e-8, use_numpy=True
        )
        err = y_batch[m] - np.asarray(r_el.fitted, dtype=np.float64)
        base_mses.append(float(np.mean(err * err)))
        base_objs.append(r_el.objective)
        base_weights.append(r_el.weights)
    t_per_well = time.perf_counter() - t0
    baseline_mean_mse = float(np.mean(base_mses))

    # Warmup + timed batched Gram-FISTA
    deconvolve_batch_fista(y_batch[:8], d_mat, l1_alpha=l1_vec, l2_alpha=l2_vec, tol=1e-8)
    t0 = time.perf_counter()
    fista_res = deconvolve_batch_fista(
        y_batch,
        d_mat,
        l1_alpha=l1_vec,
        l2_alpha=l2_vec,
        tol=1e-8,
        max_iter=600,
        backend="numpy",
    )
    t_fista = time.perf_counter() - t0

    assert isinstance(fista_res, BatchFISTAResult)
    assert fista_res.converged is True
    assert fista_res.kkt_max_violation <= 1e-7
    assert fista_res.weights.shape == (m_wells, k_tot)
    assert fista_res.fitted.shape == (m_wells, n_chan)
    assert fista_res.gram_matrix.shape == (k_tot, k_tot)
    assert bool(np.all(fista_res.weights >= 0.0))

    # Exact Gram matrix G = D^T D + diag(l2) and exact spectral norm L = ||G||_2
    expected_gram = (d_mat.T @ d_mat) + np.diag(np.asarray(l2_vec))
    np.testing.assert_allclose(fista_res.gram_matrix, expected_gram, atol=1e-12)
    expected_l = float(np.linalg.norm(expected_gram, ord=2))
    assert fista_res.lipschitz_constant == pytest.approx(expected_l, rel=1e-11)

    # MSE <= baseline MSE (within floating-point solver tolerance) and exact objective parity
    assert fista_res.mean_mse <= baseline_mean_mse + 1e-10
    np.testing.assert_allclose(fista_res.objectives, base_objs, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(fista_res.weights, np.asarray(base_weights), atol=1e-5)
    assert t_fista < t_per_well  # Strictly faster even vs C-fastpathed single-well loop

    # Verify equilibrate=False, adaptive_restart=False, sample_weights, debias_support, and stdlib
    w_chan = [1.0 + 0.4 * (i % 4) for i in range(n_chan)]
    res_uneq = deconvolve_batch_fista(
        y_batch[:12],
        d_mat,
        l1_alpha=l1_vec,
        l2_alpha=l2_vec,
        sample_weights=w_chan,
        tol=1e-7,
        max_iter=1500,
        equilibrate=False,
        backend="numpy",
    )
    res_eq = deconvolve_batch_fista(
        y_batch[:12],
        d_mat,
        l1_alpha=l1_vec,
        l2_alpha=l2_vec,
        sample_weights=w_chan,
        tol=1e-7,
        equilibrate=True,
        backend="numpy",
    )
    res_std = deconvolve_batch_fista(
        y_batch[:4].tolist(),
        d_mat.tolist(),
        l1_alpha=l1_vec,
        l2_alpha=l2_vec,
        sample_weights=w_chan,
        tol=1e-7,
        backend="stdlib",
    )
    assert res_uneq.converged and res_eq.converged and res_std.converged
    np.testing.assert_allclose(res_uneq.weights, res_eq.weights, atol=1e-4)
    np.testing.assert_allclose(np.asarray(res_std.weights), res_eq.weights[:4], atol=1e-5)
    assert res_std.lipschitz_constant == pytest.approx(res_eq.lipschitz_constant, rel=1e-9)

    # Debias support mode + 1D single-spectrum promotion + empty K=0 dictionary
    res_deb = deconvolve_batch_fista(
        y_batch[0],
        d_mat,
        l1_alpha=l1_vec,
        l2_alpha=l2_vec,
        debias_support=True,
        unpenalized_debias_mask=[False] * n_phases + [True] * len(bg_cols),
    )
    assert res_deb.weights.shape == (1, k_tot)
    assert res_deb.to_dict()["n_spectra"] == 1

    res_empty = deconvolve_batch_fista(y_batch[:3], np.zeros((n_chan, 0)), backend="numpy")
    assert res_empty.weights.shape == (3, 0)
    assert res_empty.converged is True


def test_deconvolve_batch_fista_and_plate_spatial_pytorch_parity() -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(909)
    n_chan, k_comp, m_spec = 256, 10, 96
    grid = np.linspace(15.0, 65.0, n_chan).tolist()
    d_mat = np.column_stack(
        [
            build_gaussian_spectrum(grid, [(18.0 + 4.2 * j, 1.0, 0.55), (30.0 + 3.1 * j, 0.6, 0.55)])
            for j in range(k_comp)
        ]
    )
    c_true = rng.uniform(0.0, 0.9, size=(m_spec, k_comp)) * (rng.random((m_spec, k_comp)) < 0.35)
    y_np = np.clip(c_true @ d_mat.T + rng.normal(0.0, 0.01, size=(m_spec, n_chan)), 0.0, None)

    res_np = deconvolve_batch_fista(y_np, d_mat, l1_alpha=0.03, l2_alpha=1e-5, tol=1e-8, backend="numpy")
    res_t64 = deconvolve_batch_fista(
        torch.as_tensor(y_np, dtype=torch.float64),
        torch.as_tensor(d_mat, dtype=torch.float64),
        l1_alpha=0.03,
        l2_alpha=1e-5,
        tol=1e-8,
        backend="torch",
        device="cpu",
        dtype="float64",
    )
    res_t32 = deconvolve_batch_fista(
        y_np,
        d_mat,
        l1_alpha=0.03,
        l2_alpha=1e-5,
        tol=1e-5,
        backend="torch",
        device="cpu",
        dtype="float32",
    )
    assert res_t64.backend_used.startswith("torch:cpu")
    assert res_t64.lipschitz_constant == pytest.approx(res_np.lipschitz_constant, rel=1e-11)
    np.testing.assert_allclose(res_t64.weights, res_np.weights, atol=1e-6)
    np.testing.assert_allclose(res_t32.weights, res_np.weights, atol=2e-4)

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            deconvolve_batch_fista(y_np, d_mat, backend="torch", device="cuda")

    # Verify PyTorch backend on 384-well plate spatial attribution matches NumPy exactly
    plate = 1.15 + rng.normal(0.0, 0.015, size=(16, 24))
    plate[4:6, :] -= 0.32  # Nozzle 2 clog
    plate[2, 19] += 0.75   # Biological compound hit
    p_np = attribute_plate_hardware_faults(plate, backend="numpy")
    p_th = attribute_plate_hardware_faults(
        torch.as_tensor(plate, dtype=torch.float64), backend="torch", device="cpu"
    )
    assert p_th.dominant_fault is p_np.dominant_fault is PlateHardwareFault.ROW_STRIPE_CLOG_OR_GAIN
    assert p_th.candidate_hit_wells == p_np.candidate_hit_wells
    np.testing.assert_allclose(p_th.row_stripe_grid, p_np.row_stripe_grid, atol=1e-9)


def test_whole_plate_deconvolve_spectrum_batch_blame_parity() -> None:
    np = pytest.importorskip("numpy")
    grid = [10.0 + 0.5 * i for i in range(100)]
    p_clean = build_gaussian_spectrum(grid, [(18.0, 1.0, 1.2), (44.0, 0.7, 1.2)])
    p_ghost = build_gaussian_spectrum(grid, [(32.0, 0.96, 1.3), (50.0, 0.88, 1.3), (22.0, 0.35, 1.1)])
    target = build_gaussian_spectrum(grid, [(32.0, 1.0, 1.25), (50.0, 0.90, 1.25)])

    obs_hit = [0.15 * p_clean[i] + 1.10 * target[i] for i in range(len(grid))]
    obs_ghost = [0.20 * p_clean[i] + 1.05 * p_ghost[i] for i in range(len(grid))]
    obs_neg = [0.90 * p_clean[i] for i in range(len(grid))]
    obs_impure = [0.70 * target[i] + v for i, v in enumerate(build_gaussian_spectrum(grid, [(40.0, 1.4, 1.3)]))]
    batch = np.asarray([obs_hit, obs_ghost, obs_neg, obs_impure], dtype=np.float64)

    batch_res = deconvolve_spectrum_batch(
        batch,
        [p_clean, p_ghost],
        target,
        min_hit_amplitude=0.25,
        noise_sigma=0.03,
        tol=1e-8,
    )
    single_res = [
        deconvolve_spectrum(row, [p_clean, p_ghost], target, min_hit_amplitude=0.25, noise_sigma=0.03)
        for row in batch.tolist()
    ]
    expected_outcomes = [
        AttributionOutcome.CERTIFIED_POSITIVE,
        AttributionOutcome.AMBIGUOUS_CHARACTERIZATION,
        AttributionOutcome.CERTIFIED_NEGATIVE,
        AttributionOutcome.AMBIGUOUS_CHARACTERIZATION,
    ]
    for b_r, s_r, exp_out in zip(batch_res, single_res, expected_outcomes):
        assert b_r.target_amplitude == pytest.approx(s_r.target_amplitude, abs=1e-4)
        assert abs(b_r.precursor_overlap_permille - s_r.precursor_overlap_permille) <= 2
        assert abs(b_r.spectral_residual_permille - s_r.spectral_residual_permille) <= 2
        assert attribute_assay_outcome(b_r.to_assay_telemetry()) is exp_out


def test_plate_spatial_hardware_faults_96_and_384_conservation_accuracy_and_sub_2ms() -> None:
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(38496)

    assert well_index_to_label(0, 0) == "A01"
    assert well_index_to_label(15, 23) == "P24"

    # 1. Clean 384-well plate (`16x24`) with 6 sparse compound hits -> NONE & CERTIFIED_POSITIVE
    clean_384 = 1.0 + rng.normal(0.0, 0.012, size=(16, 24))
    planted_hits = {(2, 5), (4, 18), (7, 11), (10, 3), (12, 20), (14, 9)}
    for r, c in planted_hits:
        clean_384[r, c] += 0.55

    res_clean = attribute_plate_hardware_faults(clean_384)
    assert isinstance(res_clean, PlateFaultAttributionResult)
    assert res_clean.plate_shape == (16, 24)
    assert res_clean.dominant_fault is PlateHardwareFault.NONE
    assert res_clean.detected_faults == ()
    assert res_clean.execution_clean is True
    assert set(res_clean.candidate_hit_wells) == planted_hits
    assert "C06" in res_clean.candidate_hit_labels
    assert attribute_assay_outcome(res_clean.to_assay_telemetry()) is AttributionOutcome.CERTIFIED_POSITIVE

    # Verify exact 6-component additive conservation identity & zero-mean spatial projections
    reconstructed = (
        res_clean.baseline_level
        + res_clean.row_stripe_grid
        + res_clean.col_drift_grid
        + res_clean.edge_evaporation_grid
        + res_clean.biological_signal_grid
        + res_clean.inlier_noise_grid
    )
    np.testing.assert_allclose(reconstructed, clean_384, atol=1e-13)
    np.testing.assert_allclose(
        res_clean.corrected_plate_grid,
        res_clean.baseline_level + res_clean.huber_residual_grid,
        atol=1e-13,
    )
    assert float(np.mean(res_clean.row_stripe_grid)) == pytest.approx(0.0, abs=1e-13)
    assert float(np.mean(res_clean.col_drift_grid)) == pytest.approx(0.0, abs=1e-13)
    assert float(np.mean(res_clean.edge_evaporation_grid)) == pytest.approx(0.0, abs=1e-13)

    # 2. (a) 8-channel pipette nozzle clog on 96-well (`8x12`) AND interleaved 384-well (`16x24`)
    clog_96 = 1.20 + rng.normal(0.0, 0.015, size=(8, 12))
    clog_96[5, :] -= 0.42  # Channel 5 (`Row F`) clogged
    clog_96[5, 8] += 0.65  # True compound hit sitting INSIDE the clogged row!
    res_clog96 = attribute_plate_hardware_faults(clog_96)
    assert res_clog96.dominant_fault is PlateHardwareFault.ROW_STRIPE_CLOG_OR_GAIN
    assert 5 in res_clog96.implicated_pipette_channels
    assert (5, 8) in res_clog96.candidate_hit_wells
    diag_clog = diagnose_assay(res_clog96.to_assay_telemetry())
    assert diag_clog.outcome is AttributionOutcome.EXECUTION_ARTIFACT
    assert diag_clog.action is DiagnosticAction.RETRY_ROBOT
    assert "ASPIRATION_CAVITATION_OR_CLOG" in diag_clog.violated_execution_clauses

    clog_384 = 1.0 + rng.normal(0.0, 0.015, size=(16, 24))
    clog_384[6, :] -= 0.35  # Nozzle 3 -> rows (6, 7) on 4.5mm 384-well pitch
    clog_384[7, :] -= 0.33
    res_clog384 = attribute_plate_hardware_faults(clog_384)
    assert res_clog384.dominant_fault is PlateHardwareFault.ROW_STRIPE_CLOG_OR_GAIN
    assert 3 in res_clog384.implicated_pipette_channels

    # 3. (b) Column dispensing drift: smooth linear ramp AND discrete Col 1 prime bubble
    u_24 = np.linspace(-1.0, 1.0, 24)
    drift_384 = 1.0 + (-0.28 * u_24)[None, :] + rng.normal(0.0, 0.014, size=(16, 24))
    res_drift = attribute_plate_hardware_faults(drift_384)
    assert res_drift.dominant_fault is PlateHardwareFault.COLUMN_DISPENSING_DRIFT
    assert res_drift.col_linear_slope == pytest.approx(-0.28, abs=0.025)

    prime_bubble_96 = 1.0 + rng.normal(0.0, 0.014, size=(8, 12))
    prime_bubble_96[:, 0] -= 0.36  # First column under-dispensed during manifold prime
    res_prime = attribute_plate_hardware_faults(prime_bubble_96)
    assert res_prime.dominant_fault is PlateHardwareFault.COLUMN_DISPENSING_DRIFT
    assert 0 in res_prime.implicated_columns

    # 4. (c) Perimeter & 4-corner evaporation edge effect
    rr, cc = np.meshgrid(np.arange(16), np.arange(24), indexing="ij")
    dr = np.minimum(rr, 15 - rr).astype(np.float64)
    dc = np.minimum(cc, 23 - cc).astype(np.float64)
    evap_384 = (
        1.0
        + 0.24 * (np.minimum(dr, dc) == 0).astype(np.float64)
        + 0.20 * np.exp(-(dr + dc) / 1.0)
        + rng.normal(0.0, 0.015, size=(16, 24))
    )
    evap_384[8, 12] += 0.60  # Single interior biological hit
    res_evap = attribute_plate_hardware_faults(evap_384)
    assert res_evap.dominant_fault is PlateHardwareFault.PERIMETER_EVAPORATION_EDGE
    assert res_evap.perimeter_minus_core_delta > 0.20
    assert res_evap.corner_minus_core_delta > res_evap.perimeter_minus_core_delta
    assert (8, 12) in res_evap.candidate_hit_wells
    # Corner/perimeter evaporation wells must NOT pollute candidate_hit_wells
    assert (0, 0) not in res_evap.candidate_hit_wells
    diag_evap = diagnose_assay(res_evap.to_assay_telemetry())
    assert diag_evap.outcome is AttributionOutcome.EXECUTION_ARTIFACT
    assert "SEAL_INTEGRITY_BREACH" in diag_evap.violated_execution_clauses

    # 5. Multi-fault simultaneous detection + 1D flat array + stdlib fallback + batch helper
    multi_384 = evap_384.copy()
    multi_384[10:12, :] -= 0.48  # Stronger nozzle-5 clog atop perimeter evaporation
    res_multi = attribute_plate_hardware_faults(multi_384.ravel())
    assert res_multi.dominant_fault is PlateHardwareFault.ROW_STRIPE_CLOG_OR_GAIN
    assert PlateHardwareFault.PERIMETER_EVAPORATION_EDGE in res_multi.detected_faults

    res_std = attribute_plate_hardware_faults(clog_96.tolist(), backend="stdlib")
    assert res_std.dominant_fault is PlateHardwareFault.ROW_STRIPE_CLOG_OR_GAIN
    assert len(attribute_plate_batch([clean_384, clog_384])) == 2

    # 6. Strict sub-2ms per 384-well plate latency check (median across 100 runs)
    attribute_plate_hardware_faults(multi_384)
    times_ms = []
    for _ in range(100):
        t0 = time.perf_counter()
        attribute_plate_hardware_faults(multi_384)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    median_ms = times_ms[50]
    assert median_ms < 2.0, f"Expected < 2.0 ms per 384-well plate, got median {median_ms:.3f} ms"


def test_r14_validation_guards_and_benchmark_receipt_schema() -> None:
    np = pytest.importorskip("numpy")
    with pytest.raises(ValueError, match="finite"):
        attribute_plate_hardware_faults([[float("nan")] * 12 for _ in range(8)])
    with pytest.raises(ValueError, match="bool"):
        attribute_plate_hardware_faults(np.ones((8, 12), dtype=bool))
    with pytest.raises(ValueError, match="at least"):
        attribute_plate_hardware_faults([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="finite"):
        deconvolve_batch_fista([[1.0, float("inf"), 0.5]], [[1.0], [0.5], [0.2]])
    with pytest.raises(ValueError, match="bool"):
        deconvolve_batch_fista(np.ones((4, 8), dtype=bool), np.ones((8, 2)))

    receipt_path = REPO_ROOT / "results" / "r14_plate_and_fista_squeeze.json"
    assert receipt_path.is_file(), "Missing results/r14_plate_and_fista_squeeze.json"
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert payload["benchmark_schema"] == "lab-attrib-r14-squeeze/v1"
    assert payload["round"] == "R14"

    f512 = payload["batched_fista_spectral_deconvolution"]["plate384_512ch_20basis"]
    assert f512["after_batched_gram_fista_numpy"]["speedup_vs_legacy_per_well"] >= 10.0
    assert f512["after_batched_gram_fista_numpy"]["mse_leq_baseline"] is True

    p384 = payload["plate_spatial_hardware_attribution"]["plate_384_16x24"]
    assert p384["latency_ms"]["p50_ms"] < 2.0
    assert p384["dominant_fault_attribution"]["macro_f1"] >= 0.95
