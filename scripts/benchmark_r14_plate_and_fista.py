"""Round 14 (`R14`) Performance & Accuracy Squeeze Benchmark for `lab-attrib`.

Benchmarks:
1. Batched Lipschitz-Exact Nesterov FISTA Non-Negative Deconvolution (`deconvolve_batch_fista`
   & `deconvolve_spectrum_batch`) vs per-spectrum iterative active-set NNLS solvers across
   whole-plate `M = 384` XRD / Raman mixtures (`N = 512` and `N = 1024` channels, CPU NumPy BLAS
   & PyTorch Tensor `float64`/`float32`).
2. Sub-2ms 96-Well (`8x12`) & 384-Well (`16x24`) Robotic Plate Hardware Spatial Artifact
   Deconvolver (`attribute_plate_hardware_faults`) across single-fault, compound multi-fault,
   and clean biological hit screening plates (latency `p50`/`mean`/`p99` in `ms/plate`,
   dominant-fault F1, multi-label fault F1, and true biological compound hit F1 recovery).

Writes structured receipt to `results/r14_plate_and_fista_squeeze.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_attrib.blame import attribute_assay_outcome  # noqa: E402
from lab_attrib.deconvolution import (  # noqa: E402
    _solve_elastic_nnls_numpy,
    build_pseudo_voigt_spectrum,
    deconvolve_batch_fista,
    elastic_nnls,
)
from lab_attrib.plate_spatial import (  # noqa: E402
    PlateHardwareFault,
    attribute_plate_hardware_faults,
)
from lab_attrib.xrd_deconvolve import (  # noqa: E402
    _build_bernstein_background_columns,
    deconvolve_spectrum,
    deconvolve_spectrum_batch,
)

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _torch = None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _build_whole_plate_spectral_suite(
    m_wells: int = 384,
    n_channels: int = 512,
    n_phases: int = 16,
    bg_degree: int = 3,
    seed: int = 202614,
) -> tuple[np.ndarray, np.ndarray, list[list[float]], list[float], list[float]]:
    """Synthesize `M = 384` realistic multiphase Pseudo-Voigt + Bernstein-halo spectra."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(10.0, 75.0, n_channels).tolist()

    phase_cols: list[list[float]] = []
    for j in range(n_phases):
        base_ang = 12.5 + (46.0 * j) / float(max(1, n_phases - 1))
        peaks = []
        for k in range(4):
            ang = 12.0 + ((base_ang - 12.0 + 13.5 * k) % 59.5)
            peaks.append((ang, max(0.22, 1.0 - 0.22 * k), 0.38 + 0.03 * (j % 3), 0.45))
        phase_cols.append(build_pseudo_voigt_spectrum(grid, peaks))

    bg_cols = _build_bernstein_background_columns(n_channels, bg_degree)
    all_cols = phase_cols + bg_cols
    k_total = len(all_cols)
    d_mat = np.asarray(all_cols, dtype=np.float64).T  # (N_chan, K_total)

    c_true = np.zeros((m_wells, k_total), dtype=np.float64)
    for m in range(m_wells):
        n_act = int(rng.integers(1, 5))
        act_idx = rng.choice(n_phases, size=n_act, replace=False)
        c_true[m, act_idx] = rng.uniform(0.18, 1.45, size=n_act)
        # Smooth amorphous glass/solvent scattering halo
        c_true[m, n_phases:] = rng.uniform(0.01, 0.07, size=len(bg_cols))

    noise = rng.normal(0.0, 0.014, size=(m_wells, n_channels))
    y_batch = np.clip(c_true @ d_mat.T + noise, 0.0, None)
    l1_vec = [0.04] * n_phases + [0.0] * len(bg_cols)
    l2_vec = [1e-6] * n_phases + [1e-4] * len(bg_cols)
    return y_batch, d_mat, all_cols, l1_vec, l2_vec


def _legacy_per_spectrum_elastic_nnls(
    cols: list[list[float]],
    y_row: list[float],
    l1_vec: list[float],
    l2_vec: list[float],
    tol: float = 1e-7,
    max_iter: int = 2000,
) -> tuple[list[float], list[float], float]:
    """Exact pre-R14 per-well `elastic_nnls` execution path (`origin/main` baseline)."""
    m = len(y_row)
    p = len(cols)
    y_clean = [max(0.0, float(v)) for v in y_row]
    cols_clean = [[float(v) for v in col] for col in cols]
    weights, fitted, _, _ = _solve_elastic_nnls_numpy(
        cols_clean, y_clean, l1_vec, l2_vec, tol, max_iter
    )
    mse = sum((y_clean[i] - fitted[i]) ** 2 for i in range(m)) / float(m)
    obj = (
        0.5 * mse * float(m)
        + sum(l1_vec[j] * weights[j] for j in range(p))
        + 0.5 * sum(l2_vec[j] * (weights[j] ** 2) for j in range(p))
    )
    return weights, fitted, obj


def benchmark_fista_deconvolution(n_repeats: int = 7) -> dict[str, Any]:
    """Benchmark Before (per-spectrum NNLS) vs After (`deconvolve_batch_fista`) on M=384 plates."""
    configs = [
        {"config_id": "plate384_512ch_20basis", "m_wells": 384, "n_channels": 512, "n_phases": 16, "bg_degree": 3},
        {"config_id": "plate384_1024ch_28basis", "m_wells": 384, "n_channels": 1024, "n_phases": 24, "bg_degree": 3},
    ]
    config_reports: dict[str, Any] = {}

    for cfg in configs:
        m_wells = int(cfg["m_wells"])
        n_chan = int(cfg["n_channels"])
        n_phases = int(cfg["n_phases"])
        bg_deg = int(cfg["bg_degree"])
        y_batch, d_mat, all_cols, l1_vec, l2_vec = _build_whole_plate_spectral_suite(
            m_wells=m_wells, n_channels=n_chan, n_phases=n_phases, bg_degree=bg_deg
        )
        y_list = y_batch.tolist()
        prec_cols = all_cols[: n_phases - 1]
        target_col = all_cols[n_phases - 1]

        # 1. Baseline A: Pre-R14 per-well `elastic_nnls` loop across M=384 spectra
        _legacy_per_spectrum_elastic_nnls(all_cols, y_list[0], l1_vec, l2_vec)
        t0 = time.perf_counter()
        base_mse_list: list[float] = []
        base_obj_list: list[float] = []
        for m in range(m_wells):
            _, fit_m, obj_m = _legacy_per_spectrum_elastic_nnls(
                all_cols, y_list[m], l1_vec, l2_vec, tol=1e-7
            )
            err_m = y_batch[m] - np.asarray(fit_m, dtype=np.float64)
            base_mse_list.append(float(np.mean(err_m * err_m)))
            base_obj_list.append(obj_m)
        before_legacy_s = time.perf_counter() - t0
        baseline_mean_mse = float(np.mean(base_mse_list))
        baseline_mean_obj = float(np.mean(base_obj_list))

        # 2. Baseline B: Fastpathed single-spectrum `elastic_nnls` loop across M=384 spectra
        elastic_nnls(all_cols, y_batch[0], l1_alpha=l1_vec, l2_alpha=l2_vec, tol=1e-7, use_numpy=True)
        t0 = time.perf_counter()
        for m in range(m_wells):
            elastic_nnls(
                all_cols, y_batch[m], l1_alpha=l1_vec, l2_alpha=l2_vec, tol=1e-7, use_numpy=True
            )
        before_fast_single_s = time.perf_counter() - t0

        # 3. Baseline C: Per-spectrum `deconvolve_spectrum` whole-plate XRD attribution loop
        deconvolve_spectrum(
            y_list[0], prec_cols, target_col, background_poly_degree=bg_deg, l1_alpha=0.04, use_numpy=True
        )
        t0 = time.perf_counter()
        single_xrd_outcomes = []
        for m in range(m_wells):
            r_single = deconvolve_spectrum(
                y_list[m],
                prec_cols,
                target_col,
                background_poly_degree=bg_deg,
                l1_alpha=0.04,
                tol=1e-7,
                use_numpy=True,
            )
            single_xrd_outcomes.append(attribute_assay_outcome(r_single.to_assay_telemetry()).value)
        before_xrd_loop_s = time.perf_counter() - t0

        # 4. After A: `deconvolve_batch_fista` (NumPy BLAS CPU)
        deconvolve_batch_fista(y_batch, d_mat, l1_alpha=l1_vec, l2_alpha=l2_vec, tol=1e-7, backend="numpy")
        np_times: list[float] = []
        fista_np_res = None
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            fista_np_res = deconvolve_batch_fista(
                y_batch,
                d_mat,
                l1_alpha=l1_vec,
                l2_alpha=l2_vec,
                tol=1e-7,
                backend="numpy",
            )
            np_times.append(time.perf_counter() - t0)
        assert fista_np_res is not None
        np_times.sort()
        after_fista_np_s = _percentile(np_times, 50.0)
        fista_np_mean_obj = float(np.mean(fista_np_res.objectives))
        max_obj_diff_np = float(
            np.max(np.abs(np.asarray(fista_np_res.objectives) - np.asarray(base_obj_list)))
        )

        # 5. After B: Whole-plate `deconvolve_spectrum_batch` (end-to-end blame metrics + FISTA)
        deconvolve_spectrum_batch(
            y_batch, prec_cols, target_col, background_poly_degree=bg_deg, l1_alpha=0.04, tol=1e-7
        )
        xrd_batch_times: list[float] = []
        batch_xrd_res = None
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            batch_xrd_res = deconvolve_spectrum_batch(
                y_batch,
                prec_cols,
                target_col,
                background_poly_degree=bg_deg,
                l1_alpha=0.04,
                tol=1e-7,
            )
            xrd_batch_times.append(time.perf_counter() - t0)
        assert batch_xrd_res is not None
        xrd_batch_times.sort()
        after_xrd_batch_s = _percentile(xrd_batch_times, 50.0)
        batch_xrd_outcomes = [
            attribute_assay_outcome(r.to_assay_telemetry()).value for r in batch_xrd_res
        ]
        outcome_agreement_pct = (
            100.0
            * sum(1 for a, b in zip(single_xrd_outcomes, batch_xrd_outcomes) if a == b)
            / float(m_wells)
        )

        # 6. After C: PyTorch Tensor (`CPU` and `CUDA` if present, `float64` & `float32`)
        torch_metrics: dict[str, Any] = {"available": _torch is not None}
        if _torch is not None:
            devices_to_bench = ["cpu"]
            if _torch.cuda.is_available():
                devices_to_bench.append("cuda")
            for dev_name in devices_to_bench:
                for dt_name in ("float64", "float32"):
                    t_dtype = _torch.float32 if dt_name == "float32" else _torch.float64
                    y_t = _torch.as_tensor(y_batch, dtype=t_dtype, device=dev_name)
                    d_t = _torch.as_tensor(d_mat, dtype=t_dtype, device=dev_name)
                    tol_dt = 1e-5 if dt_name == "float32" else 1e-7
                    deconvolve_batch_fista(
                        y_t, d_t, l1_alpha=l1_vec, l2_alpha=l2_vec, tol=tol_dt, backend="torch", device=dev_name, dtype=dt_name
                    )
                    if dev_name == "cuda":
                        _torch.cuda.synchronize()
                    t_runs: list[float] = []
                    res_t = None
                    for _ in range(n_repeats):
                        t0 = time.perf_counter()
                        res_t = deconvolve_batch_fista(
                            y_t,
                            d_t,
                            l1_alpha=l1_vec,
                            l2_alpha=l2_vec,
                            tol=tol_dt,
                            backend="torch",
                            device=dev_name,
                            dtype=dt_name,
                        )
                        if dev_name == "cuda":
                            _torch.cuda.synchronize()
                        t_runs.append(time.perf_counter() - t0)
                    assert res_t is not None
                    t_runs.sort()
                    med_s = _percentile(t_runs, 50.0)
                    torch_metrics[f"{dev_name}_{dt_name}"] = {
                        "plate_384_p50_ms": round(med_s * 1000.0, 3),
                        "spectra_per_sec": round(m_wells / med_s, 1),
                        "speedup_vs_legacy_per_well": round(before_legacy_s / med_s, 2),
                        "speedup_vs_fast_per_well": round(before_fast_single_s / med_s, 2),
                        "mean_mse": round(res_t.mean_mse, 10),
                        "mse_leq_baseline": bool(res_t.mean_mse <= baseline_mean_mse + 1e-9),
                        "iterations": res_t.iterations,
                        "kkt_max_violation": round(res_t.kkt_max_violation, 10),
                    }

        config_reports[str(cfg["config_id"])] = {
            "m_wells": m_wells,
            "n_channels": n_chan,
            "n_dictionary_columns": int(d_mat.shape[1]),
            "lipschitz_constant_L": round(fista_np_res.lipschitz_constant, 6),
            "before_per_well_legacy_elastic_nnls": {
                "plate_384_ms": round(before_legacy_s * 1000.0, 3),
                "spectra_per_sec": round(m_wells / before_legacy_s, 2),
                "mean_mse": round(baseline_mean_mse, 10),
                "mean_objective": round(baseline_mean_obj, 10),
            },
            "before_per_well_fastpath_elastic_nnls": {
                "plate_384_ms": round(before_fast_single_s * 1000.0, 3),
                "spectra_per_sec": round(m_wells / before_fast_single_s, 2),
            },
            "before_per_well_deconvolve_spectrum": {
                "plate_384_ms": round(before_xrd_loop_s * 1000.0, 3),
                "spectra_per_sec": round(m_wells / before_xrd_loop_s, 2),
            },
            "after_batched_gram_fista_numpy": {
                "plate_384_p50_ms": round(after_fista_np_s * 1000.0, 3),
                "plate_384_p99_ms": round(_percentile(np_times, 99.0) * 1000.0, 3),
                "spectra_per_sec": round(m_wells / after_fista_np_s, 1),
                "speedup_vs_legacy_per_well": round(before_legacy_s / after_fista_np_s, 2),
                "speedup_vs_fast_per_well": round(before_fast_single_s / after_fista_np_s, 2),
                "mean_mse": round(fista_np_res.mean_mse, 10),
                "mse_leq_baseline": bool(fista_np_res.mean_mse <= baseline_mean_mse + 1e-11),
                "mean_objective": round(fista_np_mean_obj, 10),
                "max_abs_objective_diff": round(max_obj_diff_np, 10),
                "kkt_max_violation": round(fista_np_res.kkt_max_violation, 10),
                "iterations": fista_np_res.iterations,
            },
            "after_whole_plate_deconvolve_spectrum_batch": {
                "plate_384_p50_ms": round(after_xrd_batch_s * 1000.0, 3),
                "spectra_per_sec": round(m_wells / after_xrd_batch_s, 1),
                "speedup_vs_per_well_deconvolve_spectrum": round(
                    before_xrd_loop_s / after_xrd_batch_s, 2
                ),
                "blame_verdict_agreement_pct": round(outcome_agreement_pct, 2),
            },
            "after_batched_gram_fista_torch": torch_metrics,
        }

    return config_reports


def _synthesize_plate_benchmark_corpus(
    plate_shape: tuple[int, int],
    n_per_scenario: int = 40,
    seed: int = 14096,
) -> list[dict[str, Any]]:
    """Generate realistic 96/384-well plates across 8 single-fault, multi-fault & clean regimes."""
    rng = np.random.default_rng(seed + plate_shape[0] * 100)
    n_rows, n_cols = plate_shape
    n_wells = n_rows * n_cols
    rr, cc = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    dr = np.minimum(rr, n_rows - 1 - rr).astype(np.float64)
    dc = np.minimum(cc, n_cols - 1 - cc).astype(np.float64)
    u_col = (2.0 * np.arange(n_cols, dtype=np.float64) - float(n_cols - 1)) / float(n_cols - 1)

    scenarios = (
        "clean_biological_only",
        "pipette_8ch_single_clog",
        "pipette_8ch_pass_or_gain",
        "column_dispense_gradient",
        "column_discrete_prime_drop",
        "perimeter_corner_evaporation",
        "multi_row_dominant_plus_evap",
        "multi_evap_dominant_plus_col",
    )

    cases: list[dict[str, Any]] = []
    for scen in scenarios:
        for idx in range(n_per_scenario):
            baseline = float(rng.uniform(0.85, 1.35))
            noise_sd = 0.018 * baseline
            grid = baseline + rng.normal(0.0, noise_sd, size=(n_rows, n_cols))

            # Inject sparse true biological compound hits (4% to 10% of wells)
            n_hits = max(3, int(round(rng.uniform(0.04, 0.10) * n_wells)))
            flat_hit_idx = rng.choice(n_wells, size=n_hits, replace=False)
            true_hits: set[tuple[int, int]] = set()
            for flat_i in flat_hit_idx:
                hr, hc = int(flat_i // n_cols), int(flat_i % n_cols)
                sign_h = 1.0 if rng.random() < 0.75 else -1.0
                amp_h = sign_h * rng.uniform(0.28, 0.85) * baseline
                grid[hr, hc] += amp_h
                true_hits.add((hr, hc))

            true_faults: set[PlateHardwareFault] = set()
            dom_fault = PlateHardwareFault.NONE

            def _add_row_clog(amp_frac: float) -> None:
                ch = int(rng.integers(0, 8))
                sgn = -1.0 if rng.random() < 0.8 else 1.0
                delta = sgn * amp_frac * baseline
                if n_rows == 8:
                    grid[ch, :] += delta
                else:
                    grid[2 * ch, :] += delta
                    grid[2 * ch + 1, :] += delta * rng.uniform(0.88, 1.05)

            def _add_col_gradient(amp_frac: float) -> None:
                sgn = -1.0 if rng.random() < 0.6 else 1.0
                quad = rng.uniform(-0.25, 0.25)
                prof = amp_frac * baseline * (sgn * u_col + quad * (1.5 * u_col * u_col - 0.5))
                grid[:, :] += prof[None, :]

            def _add_evap(amp_frac: float) -> None:
                sgn = 1.0 if rng.random() < 0.65 else -1.0
                outer = (np.minimum(dr, dc) == 0).astype(np.float64)
                corner = np.exp(-(dr + dc) / 1.05)
                ev = sgn * amp_frac * baseline * (0.65 * outer + 0.55 * corner)
                grid[:, :] += ev

            if scen == "clean_biological_only":
                pass
            elif scen == "pipette_8ch_single_clog":
                _add_row_clog(float(rng.uniform(0.18, 0.42)))
                true_faults.add(PlateHardwareFault.ROW_STRIPE_CLOG_OR_GAIN)
                dom_fault = PlateHardwareFault.ROW_STRIPE_CLOG_OR_GAIN
            elif scen == "pipette_8ch_pass_or_gain":
                if n_rows == 16 and idx % 2 == 0:
                    # 2nd interleaved pass cavitation on 384-well plate
                    pass_shift = float(rng.uniform(0.14, 0.28)) * baseline
                    grid[1::2, :] -= pass_shift
                else:
                    c1, c2 = rng.choice(8, size=2, replace=False)
                    if n_rows == 8:
                        grid[int(c1), :] -= 0.26 * baseline
                        grid[int(c2), :] += 0.20 * baseline
                    else:
                        grid[2 * int(c1) : 2 * int(c1) + 2, :] -= 0.26 * baseline
                        grid[2 * int(c2) : 2 * int(c2) + 2, :] += 0.20 * baseline
                true_faults.add(PlateHardwareFault.ROW_STRIPE_CLOG_OR_GAIN)
                dom_fault = PlateHardwareFault.ROW_STRIPE_CLOG_OR_GAIN
            elif scen == "column_dispense_gradient":
                _add_col_gradient(float(rng.uniform(0.16, 0.34)))
                true_faults.add(PlateHardwareFault.COLUMN_DISPENSING_DRIFT)
                dom_fault = PlateHardwareFault.COLUMN_DISPENSING_DRIFT
            elif scen == "column_discrete_prime_drop":
                bad_c = 0 if (idx % 3 == 0) else int(rng.integers(1, n_cols - 1))
                grid[:, bad_c] -= float(rng.uniform(0.22, 0.40)) * baseline
                true_faults.add(PlateHardwareFault.COLUMN_DISPENSING_DRIFT)
                dom_fault = PlateHardwareFault.COLUMN_DISPENSING_DRIFT
            elif scen == "perimeter_corner_evaporation":
                _add_evap(float(rng.uniform(0.18, 0.38)))
                true_faults.add(PlateHardwareFault.PERIMETER_EVAPORATION_EDGE)
                dom_fault = PlateHardwareFault.PERIMETER_EVAPORATION_EDGE
            elif scen == "multi_row_dominant_plus_evap":
                _add_row_clog(float(rng.uniform(0.36, 0.48)))
                _add_evap(float(rng.uniform(0.12, 0.16)))
                true_faults.update(
                    {
                        PlateHardwareFault.ROW_STRIPE_CLOG_OR_GAIN,
                        PlateHardwareFault.PERIMETER_EVAPORATION_EDGE,
                    }
                )
                dom_fault = PlateHardwareFault.ROW_STRIPE_CLOG_OR_GAIN
            elif scen == "multi_evap_dominant_plus_col":
                _add_evap(float(rng.uniform(0.34, 0.46)))
                _add_col_gradient(float(rng.uniform(0.11, 0.15)))
                true_faults.update(
                    {
                        PlateHardwareFault.PERIMETER_EVAPORATION_EDGE,
                        PlateHardwareFault.COLUMN_DISPENSING_DRIFT,
                    }
                )
                dom_fault = PlateHardwareFault.PERIMETER_EVAPORATION_EDGE

            cases.append(
                {
                    "scenario": scen,
                    "grid": grid,
                    "true_faults": true_faults,
                    "dominant_fault": dom_fault,
                    "true_hits": true_hits,
                }
            )
    return cases


def _f1_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def benchmark_plate_spatial_attribution() -> dict[str, Any]:
    """Benchmark accuracy (F1) and sub-2ms latency on 96-well (`8x12`) and 384-well (`16x24`) plates."""
    out: dict[str, Any] = {}
    all_classes = (
        PlateHardwareFault.NONE,
        PlateHardwareFault.ROW_STRIPE_CLOG_OR_GAIN,
        PlateHardwareFault.COLUMN_DISPENSING_DRIFT,
        PlateHardwareFault.PERIMETER_EVAPORATION_EDGE,
    )
    fault_only_classes = all_classes[1:]

    for label, shape in (("plate_96_8x12", (8, 12)), ("plate_384_16x24", (16, 24))):
        cases = _synthesize_plate_benchmark_corpus(shape, n_per_scenario=40)
        # Warm up QR design cache
        attribute_plate_hardware_faults(cases[0]["grid"])

        latencies_ms: list[float] = []
        dom_correct = 0
        dom_counts = {c: {"tp": 0, "fp": 0, "fn": 0} for c in all_classes}
        multilabel_counts = {c: {"tp": 0, "fp": 0, "fn": 0} for c in fault_only_classes}

        raw_hit_tp = raw_hit_fp = raw_hit_fn = 0
        deconv_hit_tp = deconv_hit_fp = deconv_hit_fn = 0

        for case in cases:
            grid = case["grid"]
            t0 = time.perf_counter()
            res = attribute_plate_hardware_faults(grid)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            true_dom: PlateHardwareFault = case["dominant_fault"]
            pred_dom = res.dominant_fault
            if pred_dom is true_dom:
                dom_correct += 1
            for cls in all_classes:
                if pred_dom is cls and true_dom is cls:
                    dom_counts[cls]["tp"] += 1
                elif pred_dom is cls and true_dom is not cls:
                    dom_counts[cls]["fp"] += 1
                elif pred_dom is not cls and true_dom is cls:
                    dom_counts[cls]["fn"] += 1

            true_set: set[PlateHardwareFault] = case["true_faults"]
            pred_set = set(res.detected_faults)
            for f_cls in fault_only_classes:
                if f_cls in pred_set and f_cls in true_set:
                    multilabel_counts[f_cls]["tp"] += 1
                elif f_cls in pred_set and f_cls not in true_set:
                    multilabel_counts[f_cls]["fp"] += 1
                elif f_cls not in pred_set and f_cls in true_set:
                    multilabel_counts[f_cls]["fn"] += 1

            # Compare naive raw MAD Z-score compound hit caller vs deconvolved biological hits
            med_raw = float(np.median(grid))
            mad_raw = max(1e-6, float(np.median(np.abs(grid - med_raw))) * 1.4826022)
            raw_mask = np.abs(grid - med_raw) / mad_raw >= 3.5
            raw_pred_hits = {(int(rc[0]), int(rc[1])) for rc in np.argwhere(raw_mask)}
            deconv_pred_hits = set(res.candidate_hit_wells)
            true_hits: set[tuple[int, int]] = case["true_hits"]

            raw_hit_tp += len(raw_pred_hits & true_hits)
            raw_hit_fp += len(raw_pred_hits - true_hits)
            raw_hit_fn += len(true_hits - raw_pred_hits)

            deconv_hit_tp += len(deconv_pred_hits & true_hits)
            deconv_hit_fp += len(deconv_pred_hits - true_hits)
            deconv_hit_fn += len(true_hits - deconv_pred_hits)

        latencies_ms.sort()
        dom_per_class = {
            c.value: _f1_from_counts(**dom_counts[c]) for c in all_classes
        }
        dom_macro_f1 = statistics.mean(v["f1"] for v in dom_per_class.values())
        ml_per_fault = {
            c.value: _f1_from_counts(**multilabel_counts[c]) for c in fault_only_classes
        }
        ml_macro_f1 = statistics.mean(v["f1"] for v in ml_per_fault.values())

        mean_ms = statistics.mean(latencies_ms)
        p50_ms = _percentile(latencies_ms, 50.0)
        p95_ms = _percentile(latencies_ms, 95.0)
        p99_ms = _percentile(latencies_ms, 99.0)

        out[label] = {
            "plate_shape": list(shape),
            "n_plates_evaluated": len(cases),
            "latency_ms": {
                "mean_ms": round(mean_ms, 4),
                "p50_ms": round(p50_ms, 4),
                "p95_ms": round(p95_ms, 4),
                "p99_ms": round(p99_ms, 4),
                "plates_per_sec": round(1000.0 / max(1e-9, p50_ms), 1),
                "sub_2ms_target_met": bool(mean_ms < 2.0 and p99_ms < 2.0),
            },
            "dominant_fault_attribution": {
                "accuracy": round(dom_correct / float(len(cases)), 4),
                "macro_f1": round(dom_macro_f1, 4),
                "per_class": dom_per_class,
            },
            "multilabel_fault_detection": {
                "macro_f1": round(ml_macro_f1, 4),
                "per_fault": ml_per_fault,
            },
            "compound_biological_hit_recovery": {
                "before_naive_raw_plate_z": _f1_from_counts(raw_hit_tp, raw_hit_fp, raw_hit_fn),
                "after_spatial_huber_deconvolution": _f1_from_counts(
                    deconv_hit_tp, deconv_hit_fp, deconv_hit_fn
                ),
            },
        }
    return out


def run_r14_squeeze_benchmark() -> dict[str, Any]:
    hw_info = {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": _torch.__version__ if _torch is not None else None,
        "cuda_available": bool(_torch.cuda.is_available()) if _torch is not None else False,
        "cuda_device": (
            _torch.cuda.get_device_name(0)
            if (_torch is not None and _torch.cuda.is_available())
            else None
        ),
    }
    fista_results = benchmark_fista_deconvolution(n_repeats=7)
    plate_results = benchmark_plate_spatial_attribution()
    return {
        "benchmark_schema": "lab-attrib-r14-squeeze/v1",
        "round": "R14",
        "repository": "lab-attrib",
        "layer": "L4",
        "hardware": hw_info,
        "batched_fista_spectral_deconvolution": fista_results,
        "plate_spatial_hardware_attribution": plate_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run R14 plate spatial & batched FISTA benchmark.")
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "results" / "r14_plate_and_fista_squeeze.json"),
        help="Path to output JSON benchmark receipt",
    )
    args = parser.parse_args(argv)
    payload = run_r14_squeeze_benchmark()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    p512 = payload["batched_fista_spectral_deconvolution"]["plate384_512ch_20basis"]
    p1024 = payload["batched_fista_spectral_deconvolution"]["plate384_1024ch_28basis"]
    pl384 = payload["plate_spatial_hardware_attribution"]["plate_384_16x24"]
    pl96 = payload["plate_spatial_hardware_attribution"]["plate_96_8x12"]

    print("=== R14 `lab-attrib` Squeeze Benchmark Summary ===")
    print(
        f"[1] M=384 Deconv (512ch, 20 basis): "
        f"legacy={p512['before_per_well_legacy_elastic_nnls']['spectra_per_sec']:.1f} spec/s "
        f"({p512['before_per_well_legacy_elastic_nnls']['plate_384_ms']:.1f} ms) | "
        f"fast_single={p512['before_per_well_fastpath_elastic_nnls']['spectra_per_sec']:.1f} spec/s | "
        f"FISTA_NumPy={p512['after_batched_gram_fista_numpy']['spectra_per_sec']:.1f} spec/s "
        f"({p512['after_batched_gram_fista_numpy']['plate_384_p50_ms']:.2f} ms, "
        f"{p512['after_batched_gram_fista_numpy']['speedup_vs_legacy_per_well']:.1f}x vs legacy, "
        f"{p512['after_batched_gram_fista_numpy']['speedup_vs_fast_per_well']:.1f}x vs fast_single, "
        f"mse_ok={p512['after_batched_gram_fista_numpy']['mse_leq_baseline']})"
    )
    print(
        f"[2] M=384 Deconv (1024ch, 28 basis): "
        f"legacy={p1024['before_per_well_legacy_elastic_nnls']['spectra_per_sec']:.1f} spec/s | "
        f"fast_single={p1024['before_per_well_fastpath_elastic_nnls']['spectra_per_sec']:.1f} spec/s | "
        f"FISTA_NumPy={p1024['after_batched_gram_fista_numpy']['spectra_per_sec']:.1f} spec/s "
        f"({p1024['after_batched_gram_fista_numpy']['plate_384_p50_ms']:.2f} ms, "
        f"{p1024['after_batched_gram_fista_numpy']['speedup_vs_legacy_per_well']:.1f}x vs legacy, "
        f"{p1024['after_batched_gram_fista_numpy']['speedup_vs_fast_per_well']:.1f}x vs fast_single)"
    )
    print(
        f"[3] 384-Well Spatial Fault Deconvolver (16x24, n={pl384['n_plates_evaluated']}): "
        f"mean={pl384['latency_ms']['mean_ms']:.3f} ms, p50={pl384['latency_ms']['p50_ms']:.3f} ms, "
        f"p99={pl384['latency_ms']['p99_ms']:.3f} ms | "
        f"dom_F1={pl384['dominant_fault_attribution']['macro_f1']:.4f} | "
        f"multilabel_F1={pl384['multilabel_fault_detection']['macro_f1']:.4f} | "
        f"bio_hit_F1={pl384['compound_biological_hit_recovery']['before_naive_raw_plate_z']['f1']:.4f} -> "
        f"{pl384['compound_biological_hit_recovery']['after_spatial_huber_deconvolution']['f1']:.4f}"
    )
    print(
        f"[4] 96-Well Spatial Fault Deconvolver (8x12, n={pl96['n_plates_evaluated']}): "
        f"mean={pl96['latency_ms']['mean_ms']:.3f} ms, p50={pl96['latency_ms']['p50_ms']:.3f} ms | "
        f"dom_F1={pl96['dominant_fault_attribution']['macro_f1']:.4f} | "
        f"multilabel_F1={pl96['multilabel_fault_detection']['macro_f1']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
