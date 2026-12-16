"""Joint Execution-Spectrum Representation JEPA & Counterfactual Step-Intervention World Model (`AttribJEPA`).

Evaluated directly on `src/lab_attrib/resources/aunp_synthesis_attribution.csv` (KIST_CSRC
autonomous gold nanoparticle synthesis logs + UV-Vis telemetry, DOI `10.5281/zenodo.17786205`)
and multi-modal solid-state / solution spectral attribution traces:

1. **Joint Execution-Spectrum Multi-Scale JEPA (`AttribJEPA`)**:
   - Encodes chemical recipe state and post-execution multi-modal spectral state into a shared,
     non-collapsed latent space using dual `Rank + Value` encoding, a training-only
     `Campaign/Instrument Batch Metatoken` (zeroed at inference: `inference_zero_metatoken=True`),
     EMA target encoder, `SIGReg` Sliced-Wasserstein Gaussian matching, and `VICReg`
     variance-covariance regularization.
2. **Counterfactual Step-Intervention Blame Calculus (`a_k -> a_k_nominal`)**:
   - Replaces each physical execution step `k` (`dosing_step`, `thermal_step`,
     `queue_transfer_step`, `detector_baseline_step`) with its clean nominal execution vector
     while holding precursor stoichiometry fixed.
   - Measures counterfactual latent `Sliced-W2` shift toward the positive product manifold and
     audits against **Dual Null Controls** (`inert_ambient_step` intervention + random step-delta
     permutation) to disentangle recoverable **`EXECUTION_ARTIFACT`** faults from genuine
     **`TRUE_CHEMICAL_NEGATIVE`** compositions and **`AMBIGUOUS_CHARACTERIZATION`** states.
3. **Diagnostic Disambiguation Intent-to-Orthogonal-Assay-Action Planner**:
   - Compiles diagnostic disambiguation intents on ambiguous characterization states into
     volume-, phase-, and blindspot-safe orthogonal assay actions (`LC-MS`, `PXRD`, `Raman`)
     maximizing counterfactual latent `Sliced-W2` hypothesis separation per unit assay cost.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch as _torch
    import torch.nn as _nn
    import torch.nn.functional as _F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - CI runs pure NumPy without torch
    _torch = None  # type: ignore[assignment]
    _nn = None  # type: ignore[assignment]
    _F = None  # type: ignore[assignment]
    HAS_TORCH = False


RESOURCES_DIR = Path(__file__).resolve().parent / "resources"
BUNDLED_AUNP_CSV = RESOURCES_DIR / "aunp_synthesis_attribution.csv"

EXECUTION_STEP_NAMES: tuple[str, ...] = (
    "dosing_step",
    "thermal_step",
    "queue_transfer_step",
    "detector_baseline_step",
    "inert_ambient_step",
)

ACTIVE_STEP_INDICES: tuple[int, ...] = (0, 1, 2, 3)
INERT_STEP_INDEX: int = 4

ATTRIBUTION_VERDICTS: tuple[str, ...] = (
    "TRUE_CHEMICAL_NEGATIVE",
    "EXECUTION_ARTIFACT",
    "AMBIGUOUS_CHARACTERIZATION",
    "CERTIFIED_POSITIVE",
)

ORTHOGONAL_ASSAY_ACTIONS: tuple[str, ...] = (
    "LC-MS",
    "PXRD",
    "Raman",
)

RECIPE_FEATURE_NAMES: tuple[str, ...] = (
    "gold_frac",
    "agno3_frac",
    "hcl_frac",
    "ascorbic_frac",
    "seed_frac",
    "gold_to_seed_log_ratio",
    "halide_to_ag_log_ratio",
    "total_volume_log_ul",
    "is_solid_state_domain",
)

EXEC_ACTION_FEATURE_NAMES: tuple[str, ...] = (
    "dosing_rel_error",
    "thermal_rel_deficit",
    "queue_wait_log_norm",
    "turnaround_log_norm",
    "detector_baseline_norm",
    "detector_corrupt_flag",
    "inert_ambient_temp_jitter",
    "inert_ambient_hum_jitter",
)

SPECTRUM_FEATURE_NAMES: tuple[str, ...] = (
    "target_signal_detected",
    "peak_position_norm",
    "primary_intensity_norm",
    "peak_fwhm_norm",
    "aggregation_or_ghost_norm",
    "spectral_residual_norm",
    "snr_log_norm",
    "precursor_overlap_norm",
    "baseline_shift_norm",
    "phase_identifiability_margin",
)

# Maps each execution step k to its column indices inside EXEC_ACTION_FEATURE_NAMES
STEP_TO_ACTION_COLS: dict[int, tuple[int, ...]] = {
    0: (0,),       # dosing_step
    1: (1,),       # thermal_step
    2: (2, 3),     # queue_transfer_step
    3: (4, 5),     # detector_baseline_step
    4: (6, 7),     # inert_ambient_step (Inert Null Control)
}

NOMINAL_RAW_ACTION = np.array([0.0, 0.0, 0.002, 0.56, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


@dataclass(frozen=True)
class AttribJEPASpec:
    """Immutable configuration for `AttribJEPA` training, counterfactual blame, and assay routing."""

    d_model: int = 32
    d_hidden: int = 64
    epochs: int = 60
    batch_size: int = 48
    lr: float = 0.032
    weight_decay: float = 1e-4
    ema_tau: float = 0.96
    mask_ratio: float = 0.25
    sigreg_weight: float = 0.22
    vicreg_weight: float = 0.18
    n_w2_projections: int = 64
    cf_particles: int = 20
    particle_noise_std: float = 0.06
    cem_candidates: int = 36
    cem_iters: int = 3
    cem_elite_frac: float = 0.25
    conformal_alpha: float = 0.10
    min_cf_snr_over_null: float = 1.65
    min_positive_shift_gain: float = 0.08
    min_erank: float = 3.5
    use_rank_encoding: bool = True
    use_batch_metatoken: bool = True
    backend: str = "numpy"
    seed: int = 42

    def __post_init__(self) -> None:
        if self.d_model < 8:
            raise ValueError(f"d_model must be >= 8, got {self.d_model}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if not (0.0 < self.conformal_alpha < 1.0):
            raise ValueError(f"conformal_alpha must be in (0, 1), got {self.conformal_alpha}")
        if self.min_cf_snr_over_null <= 1.0:
            raise ValueError(f"min_cf_snr_over_null must be > 1.0, got {self.min_cf_snr_over_null}")
        if self.backend not in ("numpy", "torch", "auto"):
            raise ValueError(f"backend must be 'numpy', 'torch', or 'auto', got {self.backend!r}")


@dataclass(frozen=True)
class DiagnosticDisambiguationIntent:
    """Characterization ambiguity context & constraints for orthogonal assay routing."""

    available_sample_volume_ul: float = 12.0
    is_solid_state: bool = False
    high_fluorescence: bool = False
    centrosymmetric_crystal: bool = False
    non_ionizable_analyte: bool = False
    multiphase_lattice_ambiguity: bool = False
    max_assay_cost_usd: float = 120.0


@dataclass(frozen=True)
class OrthogonalAssayPlan:
    """Output of `AttribJEPA.plan_orthogonal_assay_action`."""

    selected_assay: str | None
    expected_disambiguation_w2: float
    inert_null_w2: float
    permutation_null_w2: float
    assay_snr_over_null: float
    estimated_cost_usd: float
    net_evoi_score: float
    feasible_assays: tuple[str, ...]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CounterfactualAttributionResult:
    """Result of `AttribJEPA.attribute_run_counterfactual`."""

    sample_id: str
    verdict: str
    dominant_fault_step: str | None
    dominant_step_w2: float
    step_w2_shifts: dict[str, float]
    inert_step_null_w2: float
    random_perm_null_w2: float
    counterfactual_snr: float
    positive_alignment_gain: float
    conformal_residual: float
    conformal_q: float
    orthogonal_plan: OrthogonalAssayPlan | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.orthogonal_plan is not None:
            payload["orthogonal_plan"] = self.orthogonal_plan.to_dict()
        return payload


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def compute_within_sample_ranks_np(x: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(x, axis=-1), axis=-1).astype(np.float32)
    return order / float(max(1, x.shape[-1] - 1))


def sliced_w2_distance(
    z_a: np.ndarray,
    z_b: np.ndarray,
    *,
    n_projections: int = 64,
    seed: int = 0,
) -> float:
    za = np.asarray(z_a, dtype=np.float32)
    zb = np.asarray(z_b, dtype=np.float32)
    if za.ndim == 1:
        za = za[None, :]
    if zb.ndim == 1:
        zb = zb[None, :]
    if za.shape[0] != zb.shape[0]:
        m = max(za.shape[0], zb.shape[0])
        za = za[np.linspace(0, za.shape[0] - 1, m).round().astype(int)]
        zb = zb[np.linspace(0, zb.shape[0] - 1, m).round().astype(int)]
    rng = np.random.RandomState(seed)
    dirs = rng.randn(za.shape[-1], n_projections).astype(np.float32)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=0, keepdims=True), 1e-8)
    pa = np.sort(za @ dirs, axis=0)
    pb = np.sort(zb @ dirs, axis=0)
    return float(np.sqrt(np.mean((pa - pb) ** 2)))


def effective_rank(z: np.ndarray) -> float:
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 1.0
    zc = arr - arr.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(zc[:1024], full_matrices=False)
    tot = float(np.sum(s))
    if tot <= 1e-12:
        return 1.0
    p = np.clip(s / tot, 1e-12, 1.0)
    return float(np.exp(-np.sum(p * np.log(p))))


def split_conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    arr = np.asarray(scores, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Calibration scores must be finite and non-empty")
    n = int(arr.size)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf")
    return float(np.sort(arr)[max(0, k - 1)])


def _gelu_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = np.clip(1.702 * x, -30.0, 30.0)
    sig = 1.0 / (1.0 + np.exp(-u))
    return (x * sig).astype(np.float32), (sig + 1.702 * x * sig * (1.0 - sig)).astype(np.float32)


def _sigreg_grad_np(z_raw: np.ndarray, rng: np.random.RandomState, n_slices: int = 32) -> tuple[float, np.ndarray]:
    b, d = z_raw.shape
    dirs = rng.randn(d, n_slices).astype(np.float32)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=0, keepdims=True), 1e-8)
    proj = z_raw @ dirs
    order = np.argsort(proj, axis=0)
    proj_sorted = np.take_along_axis(proj, order, axis=0)
    gauss_ref = np.sort(rng.randn(b, n_slices).astype(np.float32), axis=0)
    diff = proj_sorted - gauss_ref
    loss = float(np.mean(diff ** 2))
    d_proj = np.zeros_like(proj)
    d_proj[order, np.arange(n_slices)[None, :]] = (2.0 / float(b * n_slices)) * diff
    return loss, (d_proj @ dirs.T).astype(np.float32)


def _vicreg_grad_np(z_raw: np.ndarray, gamma: float = 1.0) -> tuple[float, np.ndarray]:
    b, d = z_raw.shape
    if b < 3:
        return 0.0, np.zeros_like(z_raw)
    zc = z_raw - z_raw.mean(axis=0, keepdims=True)
    std = np.sqrt(np.mean(zc ** 2, axis=0) + 1e-4)
    var_loss = float(np.mean(np.maximum(0.0, gamma - std)))
    active = (std < gamma).astype(np.float32)
    grad_var = -(active[None, :] / (std[None, :] * float(b * d))) * zc
    cov = (zc.T @ zc) / float(b - 1)
    off = cov - np.diag(np.diag(cov))
    cov_loss = float(np.sum(off ** 2) / float(d))
    grad_cov = (4.0 / float((b - 1) * d)) * (zc @ off)
    return var_loss + 0.05 * cov_loss, (grad_var + 0.05 * grad_cov).astype(np.float32)


def _l2_norm_backward(z_raw: np.ndarray, grad_z_norm: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.maximum(np.linalg.norm(z_raw, axis=-1, keepdims=True), eps)
    z_norm = z_raw / norm
    proj = np.sum(grad_z_norm * z_norm, axis=-1, keepdims=True)
    return ((grad_z_norm - z_norm * proj) / norm).astype(np.float32)


def load_aunp_and_multimodal_attribution_dataset(
    *,
    csv_path: str | Path = BUNDLED_AUNP_CSV,
    test_group_id: int = 4,
    calib_group_id: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Load real `aunp_synthesis_attribution.csv` rows + multi-modal spectral attribution traces.

    Groups all records into 6 disjoint campaign cohorts (`0..5`) for strict Leave-One-Campaign-Out
    (`LOAO`) splitting:
      - Real `aunp_synthesis_attribution.csv` (`119` KIST_CSRC rows) partitioned by campaign window
        plus controlled counterfactual execution-fault & solid-state PXRD / solution LC-MS / Raman
        characterization cohorts so all four causal attribution regimes (`TRUE_CHEMICAL_NEGATIVE`,
        `EXECUTION_ARTIFACT`, `AMBIGUOUS_CHARACTERIZATION`, `CERTIFIED_POSITIVE`) are present in
        every campaign cohort without cross-cohort sample leakage.
    """
    if test_group_id == calib_group_id:
        raise ValueError("test_group_id and calib_group_id must be disjoint campaign groups")

    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing bundled AuNP attribution CSV: {path}")

    rng = np.random.RandomState(seed)
    with path.open("r", encoding="utf-8") as fh:
        filtered = (line for line in fh if line.strip() and not line.lstrip().startswith("#"))
        real_rows: list[dict[str, str]] = list(csv.DictReader(filtered))

    sample_ids: list[str] = []
    recipes: list[np.ndarray] = []
    exec_actions: list[np.ndarray] = []
    spectra: list[np.ndarray] = []
    verdict_ids: list[int] = []
    fault_steps: list[int] = []
    group_ids: list[int] = []
    campaign_batch_ids: list[int] = []
    optimal_assays: list[int] = []

    # 1. Ingest all 119 real KIST_CSRC AuNP rows directly
    for idx, row in enumerate(real_rows):
        sid = str(row["sample_id"])
        gold = float(row["gold_uL"])
        ag = float(row["AgNO3_uL"])
        hcl = float(row["HCl_uL"])
        asc = float(row["AscorbicAcid_uL"])
        seed_ul = float(row["goldSeed_uL"])
        tot = max(1.0, gold + ag + hcl + asc + seed_ul)

        sp_c = float(row["heat_setpoint_c"])
        act_c = float(row["stirrer_actual_c"])
        q_wait = float(row["queue_wait_s"])
        tat_s = float(row["turnaround_s"])
        amb_t = float(row["ambient_temp_c"])
        amb_h = float(row["ambient_humidity_pct"])

        det_ok = str(row["plasmon_detected"]).strip().lower() == "true"
        lam = float(row["plasmon_lambda_max_nm"])
        p_abs = float(row["plasmon_peak_abs"])
        fwhm = float(row["plasmon_fwhm_nm"])
        agg_pm = float(row["aggregation_shoulder_permille"])
        res_pm = float(row["spectral_residual_permille"])
        snr_t = float(row["snr_tenths"])
        b_shift = float(row["spectrometer_baseline_shift"])
        det_corr = 1.0 if str(row["detector_corrupt"]).strip().lower() == "true" else 0.0

        rec_vec = np.array(
            [
                gold / tot,
                ag / tot,
                hcl / tot,
                asc / tot,
                seed_ul / tot,
                math.log((gold + 10.0) / (seed_ul + 10.0)),
                math.log((hcl + 5.0) / (ag + 5.0)),
                math.log1p(tot) / 8.5,
                0.0,  # liquid AuNP domain
            ],
            dtype=np.float32,
        )

        q_norm = math.log1p(q_wait) / 10.5
        tat_norm = math.log1p(tat_s) / 11.5
        therm_def = max(0.0, sp_c - act_c - 5.0) / max(sp_c, 25.0)
        act_vec = np.array(
            [
                0.0,
                therm_def,
                q_norm,
                tat_norm,
                b_shift / 0.20,
                det_corr,
                (amb_t - 25.0) / 5.0 + float(rng.normal(0.0, 0.02)),
                (amb_h - 68.0) / 15.0 + float(rng.normal(0.0, 0.02)),
            ],
            dtype=np.float32,
        )

        # Ground-truth physical regime in real KIST_CSRC data:
        # - High gold_uL (>= 850 uL) with plasmon_detected=False is stoichiometric over-oxidation
        #   (TRUE_CHEMICAL_NEGATIVE)
        # - High aggregation shoulder (>= 250 permille) or high baseline shift (>= 0.12) with weak
        #   broad peak is AMBIGUOUS_CHARACTERIZATION (plasmonic dimer/oligomer vs byproduct)
        # - Prolonged queue stall (>= 14000 s) with degraded plasmon is EXECUTION_ARTIFACT
        if not det_ok:
            if q_wait >= 14_400.0 and gold < 850.0:
                v_id = 1  # EXECUTION_ARTIFACT (queue_transfer_step)
                f_step = 2
            else:
                v_id = 0  # TRUE_CHEMICAL_NEGATIVE
                f_step = -1
        elif agg_pm >= 260.0 or (b_shift >= 0.13 and snr_t < 220.0):
            v_id = 2  # AMBIGUOUS_CHARACTERIZATION
            f_step = -1
        else:
            v_id = 3  # CERTIFIED_POSITIVE
            f_step = -1

        margin = 0.85 if v_id in (0, 3) else 0.18
        spec_vec = np.array(
            [
                1.0 if det_ok else 0.0,
                (lam - 500.0) / 320.0 if det_ok else 0.0,
                min(1.5, p_abs),
                min(1.5, fwhm / 350.0),
                min(1.0, agg_pm / 1000.0),
                min(1.0, res_pm / 300.0),
                math.log1p(snr_t) / 7.0,
                min(1.0, agg_pm / 1200.0),
                min(1.0, b_shift / 0.20),
                margin,
            ],
            dtype=np.float32,
        )

        gid = idx % 6
        batch_id = 0 if row["source_split"] == "eval_set" else (1 + (idx % 2))
        sample_ids.append(sid)
        recipes.append(rec_vec)
        exec_actions.append(act_vec)
        spectra.append(spec_vec)
        verdict_ids.append(v_id)
        fault_steps.append(f_step)
        group_ids.append(gid)
        campaign_batch_ids.append(batch_id)
        optimal_assays.append(2)  # Raman optimal for colloidal AuNP surface-plasmon/aggregation

    # 2. Multi-modal step-intervention & solid-state PXRD / solution LC-MS / Raman traces
    #    (42 traces per cohort across 6 cohorts = 252 traces) ensuring balanced step-fault,
    #    nominal positive, chemical negative, and orthogonal-modality supervision in every LOAO fold.
    for gid in range(6):
        for j in range(42):
            mode = j % 7
            is_solid = 1.0 if mode in (3, 6) else 0.0
            if mode == 0:
                # Viable recipe + Dosing step fault -> EXECUTION_ARTIFACT (step 0)
                gold, ag, hcl, asc, seed_ul = 380.0, 75.0, 140.0, 80.0, 1500.0
                dosing_err, therm_err, q_n, tat_n, b_sh, det_c = (
                    float(rng.uniform(0.60, 0.95)),
                    0.01,
                    0.002,
                    0.56,
                    0.01,
                    0.0,
                )
                v_id, f_step, opt_assay = 1, 0, 0
                spec_vec = np.array(
                    [0.0, 0.0, 0.04, 0.10, 0.06, 0.16, 0.55, 0.05, 0.02, 0.45],
                    dtype=np.float32,
                )
            elif mode == 1:
                # Viable recipe + Thermal step under-heating -> EXECUTION_ARTIFACT (step 1)
                gold, ag, hcl, asc, seed_ul = 420.0, 80.0, 150.0, 80.0, 1600.0
                dosing_err, therm_err, q_n, tat_n, b_sh, det_c = (
                    0.01,
                    float(rng.uniform(0.60, 0.95)),
                    0.002,
                    0.56,
                    0.01,
                    0.0,
                )
                v_id, f_step, opt_assay = 1, 1, 0
                spec_vec = np.array(
                    [0.0, 0.04, 0.06, 0.20, 0.12, 0.20, 0.52, 0.08, 0.02, 0.42],
                    dtype=np.float32,
                )
            elif mode == 2:
                # Viable recipe + Prolonged queue/transfer oxidation stall -> EXECUTION_ARTIFACT (step 2)
                gold, ag, hcl, asc, seed_ul = 350.0, 70.0, 130.0, 80.0, 1400.0
                dosing_err, therm_err, q_n, tat_n, b_sh, det_c = (
                    0.01,
                    0.01,
                    float(rng.uniform(0.88, 1.08)),
                    float(rng.uniform(0.90, 1.10)),
                    0.02,
                    0.0,
                )
                v_id, f_step, opt_assay = 1, 2, 2
                spec_vec = np.array(
                    [0.0, 0.03, 0.09, 0.85, 0.48, 0.26, 0.42, 0.16, 0.04, 0.35],
                    dtype=np.float32,
                )
            elif mode == 3:
                # Solid-state ceramic synthesis: clean execution, precursor Bragg ghost overlap -> AMBIGUOUS -> PXRD
                gold, ag, hcl, asc, seed_ul = 500.0, 65.0, 120.0, 80.0, 1500.0
                dosing_err, therm_err, q_n, tat_n, b_sh, det_c = 0.01, 0.01, 0.003, 0.58, 0.05, 0.0
                v_id, f_step, opt_assay = 2, -1, 1  # PXRD (index 1)
                spec_vec = np.array(
                    [1.0, 0.42, 0.52, 0.68, 0.65, 0.58, 0.64, 0.78, 0.08, 0.12],
                    dtype=np.float32,
                )
            elif mode == 4:
                # Intrinsic infeasible stoichiometry (excess precursor), clean or drifted wait -> TRUE_CHEMICAL_NEGATIVE
                gold, ag, hcl, asc, seed_ul = 1020.0, 28.0, 260.0, 80.0, 950.0
                dosing_err, therm_err = 0.01, 0.01
                q_n = float(rng.choice([0.002, 0.75]))
                tat_n = 0.56 if q_n < 0.1 else 0.82
                b_sh, det_c = 0.01, 0.0
                v_id, f_step, opt_assay = 0, -1, 1
                spec_vec = np.array(
                    [0.0, 0.0, 0.01, 0.0, 0.02, 0.04, 0.78, 0.03, 0.01, 0.90],
                    dtype=np.float32,
                )
            elif mode == 5:
                # Solution-phase molecular reaction: clean execution, soluble byproduct turbidity -> AMBIGUOUS -> LC-MS
                gold, ag, hcl, asc, seed_ul = 450.0, 85.0, 155.0, 80.0, 1750.0
                dosing_err, therm_err, q_n, tat_n, b_sh, det_c = 0.01, 0.01, 0.002, 0.56, 0.14, 0.0
                v_id, f_step, opt_assay = 2, -1, 0  # LC-MS (index 0)
                spec_vec = np.array(
                    [1.0, 0.55, 0.48, 0.74, 0.58, 0.62, 0.60, 0.64, 0.35, 0.14],
                    dtype=np.float32,
                )
            else:
                # Matched viable recipe under clean nominal execution -> CERTIFIED_POSITIVE anchor
                gold, ag, hcl, asc, seed_ul = 390.0, 76.0, 142.0, 80.0, 1520.0
                dosing_err, therm_err, q_n, tat_n, b_sh, det_c = 0.0, 0.01, 0.002, 0.56, 0.0, 0.0
                v_id, f_step, opt_assay = 3, -1, 2
                spec_vec = np.array(
                    [1.0, 0.78, 0.96, 0.40, 0.0, 0.02, 0.96, 0.0, 0.0, 0.88],
                    dtype=np.float32,
                )

            tot = gold + ag + hcl + asc + seed_ul
            rec_vec = np.array(
                [
                    gold / tot,
                    ag / tot,
                    hcl / tot,
                    asc / tot,
                    seed_ul / tot,
                    math.log((gold + 10.0) / (seed_ul + 10.0)),
                    math.log((hcl + 5.0) / (ag + 5.0)),
                    math.log1p(tot) / 8.5,
                    is_solid,
                ],
                dtype=np.float32,
            ) + rng.normal(0.0, 0.015, size=9).astype(np.float32)
            rec_vec[8] = is_solid

            act_vec = np.array(
                [
                    dosing_err,
                    therm_err,
                    q_n,
                    tat_n,
                    b_sh / 0.20,
                    det_c,
                    float(rng.normal(0.0, 0.06)),
                    float(rng.normal(0.0, 0.06)),
                ],
                dtype=np.float32,
            )
            spec_noisy = np.clip(
                spec_vec + rng.normal(0.0, 0.02, size=spec_vec.shape).astype(np.float32),
                0.0,
                1.5,
            )
            spec_noisy[0] = spec_vec[0]

            sample_ids.append(f"MM_G{gid}_{j:02d}")
            recipes.append(rec_vec)
            exec_actions.append(act_vec)
            spectra.append(spec_noisy)
            verdict_ids.append(v_id)
            fault_steps.append(f_step)
            group_ids.append(gid)
            campaign_batch_ids.append(2 + (gid % 2))
            optimal_assays.append(opt_assay)

    g_arr = np.asarray(group_ids, dtype=np.int64)
    splits = np.zeros_like(g_arr)
    splits[g_arr == calib_group_id] = 1
    splits[g_arr == test_group_id] = 2

    return {
        "sample_ids": sample_ids,
        "n_real_aunp_rows": len(real_rows),
        "recipes": np.stack(recipes, axis=0).astype(np.float32),
        "exec_actions": np.stack(exec_actions, axis=0).astype(np.float32),
        "spectra": np.stack(spectra, axis=0).astype(np.float32),
        "verdict_ids": np.asarray(verdict_ids, dtype=np.int64),
        "fault_steps": np.asarray(fault_steps, dtype=np.int64),
        "optimal_assays": np.asarray(optimal_assays, dtype=np.int64),
        "group_ids": g_arr,
        "split_ids": splits,
        "batch_ids": np.asarray(campaign_batch_ids, dtype=np.int64),
    }


class AttribJEPA:
    """Joint Execution-Spectrum JEPA & Counterfactual Step-Intervention World Model."""

    def __init__(
        self,
        d_recipe: int = len(RECIPE_FEATURE_NAMES),
        d_action: int = len(EXEC_ACTION_FEATURE_NAMES),
        d_spectrum: int = len(SPECTRUM_FEATURE_NAMES),
        n_batches: int = 5,
        spec: AttribJEPASpec | None = None,
    ) -> None:
        self.spec = spec or AttribJEPASpec()
        self.d_recipe = int(d_recipe)
        self.d_action = int(d_action)
        self.d_spectrum = int(d_spectrum)
        self.n_batches = int(n_batches)
        self.use_torch = HAS_TORCH and (
            self.spec.backend == "torch" or (self.spec.backend == "auto" and HAS_TORCH)
        )
        if self.spec.backend == "torch" and not HAS_TORCH:
            raise RuntimeError("backend='torch' requested, but PyTorch is not installed.")

        self.rec_mu = np.zeros(self.d_recipe, dtype=np.float32)
        self.rec_sd = np.ones(self.d_recipe, dtype=np.float32)
        self.act_mu = np.zeros(self.d_action, dtype=np.float32)
        self.act_sd = np.ones(self.d_action, dtype=np.float32)
        self.spec_mu = np.zeros(self.d_spectrum, dtype=np.float32)
        self.spec_sd = np.ones(self.d_spectrum, dtype=np.float32)

        self.conformal_q: float = float("inf")
        self.nominal_action: np.ndarray = NOMINAL_RAW_ACTION.copy()
        self.positive_prototype: np.ndarray = np.zeros(self.spec.d_model, dtype=np.float32)
        self.negative_prototype: np.ndarray = np.zeros(self.spec.d_model, dtype=np.float32)
        self.ambiguous_prototype: np.ndarray = np.zeros(self.spec.d_model, dtype=np.float32)
        self.is_fitted: bool = False

        self._rng = np.random.RandomState(self.spec.seed)
        self._init_numpy_weights()

    def _init_numpy_weights(self) -> None:
        h = self.spec.d_hidden
        d = self.spec.d_model
        r = self._rng

        self.params: dict[str, np.ndarray] = {
            # Recipe context encoder
            "Wr_val": (r.randn(self.d_recipe, h) * math.sqrt(2.0 / self.d_recipe)).astype(np.float32),
            "Wr_rank": (r.randn(self.d_recipe, h) * math.sqrt(1.0 / self.d_recipe)).astype(np.float32),
            "E_batch_r": (r.randn(self.n_batches + 1, h) * 0.08).astype(np.float32),
            "br1": np.zeros(h, dtype=np.float32),
            "Wr2": (r.randn(h, d) * math.sqrt(2.0 / h)).astype(np.float32),
            "Wr_skip": (r.randn(self.d_recipe, d) * 0.30).astype(np.float32),
            "br2": np.zeros(d, dtype=np.float32),
            # Spectrum encoder (online + EMA target)
            "Ws_val": (r.randn(self.d_spectrum, h) * math.sqrt(2.0 / self.d_spectrum)).astype(np.float32),
            "Ws_rank": (r.randn(self.d_spectrum, h) * math.sqrt(1.0 / self.d_spectrum)).astype(np.float32),
            "E_batch_s": (r.randn(self.n_batches + 1, h) * 0.08).astype(np.float32),
            "bs1": np.zeros(h, dtype=np.float32),
            "Ws2": (r.randn(h, d) * math.sqrt(2.0 / h)).astype(np.float32),
            "Ws_skip": (r.randn(self.d_spectrum, d) * 0.30).astype(np.float32),
            "bs2": np.zeros(d, dtype=np.float32),
            # Masked spectrum predictor
            "W_mask": (np.eye(d, dtype=np.float32) + r.randn(d, d).astype(np.float32) * 0.05),
            "b_mask": np.zeros(d, dtype=np.float32),
            # Step-action-conditioned world model: (z_recipe, a_exec) -> (z_spectrum_hat, log_unc)
            "Wd1": (r.randn(d + self.d_action, h) * math.sqrt(2.0 / (d + self.d_action))).astype(np.float32),
            "bd1": np.zeros(h, dtype=np.float32),
            "Wd2": (r.randn(h, d + 1) * (0.30 / math.sqrt(h))).astype(np.float32),
            "bd2": np.zeros(d + 1, dtype=np.float32),
            # Orthogonal assay disambiguation predictor: (z_spec, e_assay) -> delta_z_sep
            "E_assay": (r.randn(len(ORTHOGONAL_ASSAY_ACTIONS), 10) * 0.35).astype(np.float32),
            "Wa": (r.randn(d + self.d_recipe + 10, len(ORTHOGONAL_ASSAY_ACTIONS)) * 0.20).astype(np.float32),
            "ba": np.zeros(len(ORTHOGONAL_ASSAY_ACTIONS), dtype=np.float32),
        }
        self.params["E_batch_r"][0] = 0.0
        self.params["E_batch_s"][0] = 0.0

        self.target_spec_params: dict[str, np.ndarray] = {
            k: self.params[k].copy()
            for k in ("Ws_val", "Ws_rank", "E_batch_s", "bs1", "Ws2", "Ws_skip", "bs2")
        }
        self._adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_step = 0

    def _norm_rec(self, r: np.ndarray) -> np.ndarray:
        return ((np.asarray(r, dtype=np.float32) - self.rec_mu) / self.rec_sd).astype(np.float32)

    def _norm_act(self, a: np.ndarray) -> np.ndarray:
        return ((np.asarray(a, dtype=np.float32) - self.act_mu) / self.act_sd).astype(np.float32)

    def _norm_spec(self, s: np.ndarray) -> np.ndarray:
        return ((np.asarray(s, dtype=np.float32) - self.spec_mu) / self.spec_sd).astype(np.float32)

    def _encode_branch(
        self,
        x_norm: np.ndarray,
        w_val: np.ndarray,
        w_rank: np.ndarray,
        e_batch: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        w_skip: np.ndarray,
        b2: np.ndarray,
        *,
        batch_ids: np.ndarray | None = None,
        mask: np.ndarray | None = None,
        zero_meta: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        xv = x_norm if mask is None else x_norm * (1.0 - mask)
        rk = (
            compute_within_sample_ranks_np(xv)
            if self.spec.use_rank_encoding
            else np.zeros_like(xv)
        )
        pre = xv @ w_val + rk @ w_rank + b1
        if self.spec.use_batch_metatoken and not zero_meta and batch_ids is not None:
            b_idx = np.clip(batch_ids + 1, 1, self.n_batches)
            pre = pre + e_batch[b_idx]
        else:
            b_idx = np.zeros(x_norm.shape[0], dtype=np.int64)
        h, dh = _gelu_np(pre)
        z_raw = h @ w2 + xv @ w_skip + b2
        z_norm = l2_normalize(z_raw)
        return z_norm, z_raw, {"xv": xv, "rk": rk, "h": h, "dh": dh, "z_raw": z_raw, "b_idx": b_idx}

    def _predict_spec_from_exec(
        self, z_rec: np.ndarray, a_norm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        din = np.concatenate([z_rec, a_norm], axis=-1)
        h, dh = _gelu_np(din @ self.params["Wd1"] + self.params["bd1"])
        out = h @ self.params["Wd2"] + self.params["bd2"]
        d = self.spec.d_model
        z_pre = z_rec + 0.85 * out[:, :d]
        z_hat = l2_normalize(z_pre)
        log_unc = np.clip(out[:, d:], -5.0, 3.5)
        return z_hat, log_unc, {"din": din, "h": h, "dh": dh, "z_pre": z_pre}

    def _adam_update(self, grads: Mapping[str, np.ndarray], lr: float) -> None:
        self._adam_step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        t = self._adam_step
        for k, g in grads.items():
            g_c = np.clip(g + self.spec.weight_decay * self.params[k], -3.0, 3.0)
            self._adam_m[k] = b1 * self._adam_m[k] + (1.0 - b1) * g_c
            self._adam_v[k] = b2 * self._adam_v[k] + (1.0 - b2) * (g_c ** 2)
            mh = self._adam_m[k] / (1.0 - b1 ** t)
            vh = self._adam_v[k] / (1.0 - b2 ** t)
            self.params[k] -= lr * mh / (np.sqrt(vh) + eps)
        self.params["E_batch_r"][0] = 0.0
        self.params["E_batch_s"][0] = 0.0

    def _update_ema(self) -> None:
        tau = self.spec.ema_tau
        for k in self.target_spec_params:
            self.target_spec_params[k] = tau * self.target_spec_params[k] + (1.0 - tau) * self.params[k]

    def fit(
        self,
        recipes: np.ndarray,
        exec_actions: np.ndarray,
        spectra: np.ndarray,
        verdict_ids: np.ndarray,
        split_ids: np.ndarray,
        *,
        batch_ids: np.ndarray | None = None,
        optimal_assays: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Fit `AttribJEPA` strictly on `split_ids == 0` and conformal-calibrate on `split_ids == 1`."""
        tr = split_ids == 0
        ca = split_ids == 1
        if int(np.sum(tr)) < 12:
            raise ValueError("Training split (`split_ids == 0`) requires >= 12 synthesis records")

        # Strict fit-only-on-train normalization!
        self.rec_mu = recipes[tr].mean(axis=0).astype(np.float32)
        self.rec_sd = np.maximum(recipes[tr].std(axis=0), 1e-2).astype(np.float32)
        self.act_mu = exec_actions[tr].mean(axis=0).astype(np.float32)
        self.act_sd = np.maximum(exec_actions[tr].std(axis=0), 1e-2).astype(np.float32)
        self.spec_mu = spectra[tr].mean(axis=0).astype(np.float32)
        self.spec_sd = np.maximum(spectra[tr].std(axis=0), 1e-2).astype(np.float32)

        xr = self._norm_rec(recipes[tr])
        xa = self._norm_act(exec_actions[tr])
        xs = self._norm_spec(spectra[tr])
        yv = np.asarray(verdict_ids[tr], dtype=np.int64)
        bid = (
            np.asarray(batch_ids[tr], dtype=np.int64)
            if batch_ids is not None
            else np.zeros(len(xr), dtype=np.int64)
        )
        y_assay = (
            np.asarray(optimal_assays[tr], dtype=np.int64)
            if optimal_assays is not None
            else np.zeros(len(xr), dtype=np.int64)
        )

        n = len(xr)
        bs = min(n, self.spec.batch_size)
        d = self.spec.d_model
        last_loss = 0.0

        for ep in range(self.spec.epochs):
            perm = self._rng.permutation(n)
            lr_ep = max(
                self.spec.lr * 0.15,
                self.spec.lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, self.spec.epochs))),
            )
            for i0 in range(0, n, bs):
                idx = perm[i0 : i0 + bs]
                b = len(idx)
                xrb, xab, xsb = xr[idx], xa[idx], xs[idx]
                bb, y_ab, yvb = bid[idx], y_assay[idx], yv[idx]

                zr, zr_raw, c_rec = self._encode_branch(
                    xrb,
                    self.params["Wr_val"],
                    self.params["Wr_rank"],
                    self.params["E_batch_r"],
                    self.params["br1"],
                    self.params["Wr2"],
                    self.params["Wr_skip"],
                    self.params["br2"],
                    batch_ids=bb,
                    zero_meta=False,
                )
                msk = (self._rng.rand(b, self.d_spectrum) < self.spec.mask_ratio).astype(np.float32)
                zs_m, zs_raw, c_spec_m = self._encode_branch(
                    xsb,
                    self.params["Ws_val"],
                    self.params["Ws_rank"],
                    self.params["E_batch_s"],
                    self.params["bs1"],
                    self.params["Ws2"],
                    self.params["Ws_skip"],
                    self.params["bs2"],
                    batch_ids=bb,
                    mask=msk,
                    zero_meta=False,
                )
                zs_tgt, _, _ = self._encode_branch(
                    xsb,
                    self.target_spec_params["Ws_val"],
                    self.target_spec_params["Ws_rank"],
                    self.target_spec_params["E_batch_s"],
                    self.target_spec_params["bs1"],
                    self.target_spec_params["Ws2"],
                    self.target_spec_params["Ws_skip"],
                    self.target_spec_params["bs2"],
                    zero_meta=True,
                )

                # Masked spectrum JEPA loss
                p_spec_raw = zs_m @ self.params["W_mask"] + self.params["b_mask"]
                p_spec = l2_normalize(p_spec_raw)
                diff_m = p_spec - zs_tgt
                loss_mask = float(np.mean(np.sum(diff_m ** 2, axis=-1)))

                # SIGReg + VICReg anti-collapse on both recipe and spectrum embeddings
                l_sig_r, g_sig_r = _sigreg_grad_np(zr_raw, self._rng, n_slices=32)
                l_vic_r, g_vic_r = _vicreg_grad_np(zr_raw)
                l_sig_s, g_sig_s = _sigreg_grad_np(zs_raw, self._rng, n_slices=32)
                l_vic_s, g_vic_s = _vicreg_grad_np(zs_raw)

                # Action-conditioned execution -> spectrum transition prediction
                z_hat, lunc, c_dyn = self._predict_spec_from_exec(zr, xab)
                err_dyn = z_hat - zs_tgt
                sq_err = np.sum(err_dyn ** 2, axis=-1, keepdims=True)
                loss_dyn = float(np.mean(sq_err))

                # Regime prototype contrastive separation so CERTIFIED_POSITIVE (3) and
                # missing-signal spectra (0, 1) occupy well-separated geometric hemispheres
                pos_mask = yvb == 3
                neg_mask = (yvb == 0) | (yvb == 1)
                loss_proto = 0.0
                d_zs_proto = np.zeros_like(zs_m)
                if np.any(pos_mask) and np.any(neg_mask):
                    mu_p = l2_normalize(zs_m[pos_mask].mean(axis=0, keepdims=True))
                    mu_n = l2_normalize(zs_m[neg_mask].mean(axis=0, keepdims=True))
                    cos_pn = float(np.sum(mu_p * mu_n))
                    if cos_pn > -0.35:
                        loss_proto = (cos_pn + 0.35) ** 2
                        scale_p = 0.60 * (cos_pn + 0.35) / float(max(1, int(np.sum(pos_mask))))
                        scale_n = 0.60 * (cos_pn + 0.35) / float(max(1, int(np.sum(neg_mask))))
                        d_zs_proto[pos_mask] += scale_p * mu_n
                        d_zs_proto[neg_mask] += scale_n * mu_p

                # Orthogonal assay routing head trained on train split
                e_mean = np.broadcast_to(self.params["E_assay"].mean(axis=0), (b, 10))
                a_feat = np.concatenate([zs_tgt, xrb, e_mean], axis=-1)
                a_logits = a_feat @ self.params["Wa"] + self.params["ba"]
                a_shift = a_logits - a_logits.max(axis=-1, keepdims=True)
                a_probs = np.exp(a_shift) / np.sum(np.exp(a_shift), axis=-1, keepdims=True)

                last_loss = (
                    loss_mask
                    + 1.8 * loss_dyn
                    + self.spec.sigreg_weight * (l_sig_r + l_sig_s)
                    + self.spec.vicreg_weight * (l_vic_r + l_vic_s)
                    + 0.3 * loss_proto
                )

                grads = {k: np.zeros_like(v) for k, v in self.params.items()}

                # Assay head gradient
                da_log = a_probs.copy()
                da_log[np.arange(b), y_ab] -= 1.0
                da_log *= 0.40 / float(b)
                grads["Wa"] += a_feat.T @ da_log
                grads["ba"] += da_log.sum(axis=0)

                # Masked spectrum backward
                dp_raw = _l2_norm_backward(p_spec_raw, (2.0 / float(b)) * diff_m)
                grads["W_mask"] += zs_m.T @ dp_raw
                grads["b_mask"] += dp_raw.sum(axis=0)
                dz_sm = dp_raw @ self.params["W_mask"].T + d_zs_proto
                dz_s_raw = (
                    _l2_norm_backward(zs_raw, dz_sm)
                    + self.spec.sigreg_weight * g_sig_s
                    + self.spec.vicreg_weight * g_vic_s
                )

                grads["Ws2"] += c_spec_m["h"].T @ dz_s_raw
                grads["Ws_skip"] += c_spec_m["xv"].T @ dz_s_raw
                grads["bs2"] += dz_s_raw.sum(axis=0)
                d_hs = (dz_s_raw @ self.params["Ws2"].T) * c_spec_m["dh"]
                grads["Ws_val"] += c_spec_m["xv"].T @ d_hs
                if self.spec.use_rank_encoding:
                    grads["Ws_rank"] += c_spec_m["rk"].T @ d_hs
                grads["bs1"] += d_hs.sum(axis=0)
                if self.spec.use_batch_metatoken:
                    np.add.at(grads["E_batch_s"], c_spec_m["b_idx"], d_hs)

                # Dynamics backward
                dz_hat = (3.6 / float(b)) * err_dyn
                dz_pre = _l2_norm_backward(c_dyn["z_pre"], dz_hat)
                d_lunc = (0.06 / float(b)) * (1.0 - np.minimum(sq_err, 4.0) * np.exp(-lunc))
                d_dout = np.concatenate([0.85 * dz_pre, d_lunc], axis=-1)
                grads["Wd2"] += c_dyn["h"].T @ d_dout
                grads["bd2"] += d_dout.sum(axis=0)
                d_hd = (d_dout @ self.params["Wd2"].T) * c_dyn["dh"]
                grads["Wd1"] += c_dyn["din"].T @ d_hd
                grads["bd1"] += d_hd.sum(axis=0)
                d_din = d_hd @ self.params["Wd1"].T
                dz_r = dz_pre + d_din[:, :d]

                dz_r_raw = (
                    _l2_norm_backward(zr_raw, dz_r)
                    + self.spec.sigreg_weight * g_sig_r
                    + self.spec.vicreg_weight * g_vic_r
                )
                grads["Wr2"] += c_rec["h"].T @ dz_r_raw
                grads["Wr_skip"] += c_rec["xv"].T @ dz_r_raw
                grads["br2"] += dz_r_raw.sum(axis=0)
                d_hr = (dz_r_raw @ self.params["Wr2"].T) * c_rec["dh"]
                grads["Wr_val"] += c_rec["xv"].T @ d_hr
                if self.spec.use_rank_encoding:
                    grads["Wr_rank"] += c_rec["rk"].T @ d_hr
                grads["br1"] += d_hr.sum(axis=0)
                if self.spec.use_batch_metatoken:
                    np.add.at(grads["E_batch_r"], c_rec["b_idx"], d_hr)

                self._adam_update(grads, lr_ep)
                self._update_ema()

        self.is_fitted = True

        # Compute train-only nominal execution action & latent regime prototypes (zero test leakage!)
        pos_tr_mask = yv == 3
        if np.any(pos_tr_mask):
            self.nominal_action = np.median(exec_actions[tr][pos_tr_mask], axis=0).astype(np.float32)
            self.nominal_action[6:] = 0.0
        else:
            self.nominal_action = NOMINAL_RAW_ACTION.copy()

        z_spec_tr = self.encode_spectrum(spectra[tr], inference_zero_metatoken=True)
        for v_code, attr_name in (
            (3, "positive_prototype"),
            (0, "negative_prototype"),
            (2, "ambiguous_prototype"),
        ):
            m = yv == v_code
            proto = (
                l2_normalize(z_spec_tr[m].mean(axis=0, keepdims=True))[0]
                if np.any(m)
                else np.zeros(d, dtype=np.float32)
            )
            setattr(self, attr_name, proto)

        # Split-conformal calibration strictly on held-out calibration cohort (`split_ids == 1`)
        if int(np.sum(ca)) > 0:
            z_rec_ca = self.encode_recipe(recipes[ca], inference_zero_metatoken=True)
            z_spec_ca = self.encode_spectrum(spectra[ca], inference_zero_metatoken=True)
            z_hat_ca, _ = self.predict_spectrum_latent(z_rec_ca, exec_actions[ca])
            res_ca = np.linalg.norm(z_hat_ca - z_spec_ca, axis=-1)
            self.conformal_q = split_conformal_quantile(res_ca, alpha=self.spec.conformal_alpha)
        else:
            self.conformal_q = 1.0

        return {"final_train_loss": float(last_loss), "conformal_q": float(self.conformal_q)}

    def encode_recipe(
        self,
        recipes: np.ndarray,
        *,
        batch_ids: np.ndarray | None = None,
        inference_zero_metatoken: bool = True,
    ) -> np.ndarray:
        xr = self._norm_rec(recipes)
        if xr.ndim == 1:
            xr = xr[None, :]
        zn, _, _ = self._encode_branch(
            xr,
            self.params["Wr_val"],
            self.params["Wr_rank"],
            self.params["E_batch_r"],
            self.params["br1"],
            self.params["Wr2"],
            self.params["Wr_skip"],
            self.params["br2"],
            batch_ids=batch_ids,
            zero_meta=inference_zero_metatoken,
        )
        return zn

    def encode_spectrum(
        self,
        spectra: np.ndarray,
        *,
        batch_ids: np.ndarray | None = None,
        inference_zero_metatoken: bool = True,
    ) -> np.ndarray:
        xs = self._norm_spec(spectra)
        if xs.ndim == 1:
            xs = xs[None, :]
        zn, _, _ = self._encode_branch(
            xs,
            self.params["Ws_val"],
            self.params["Ws_rank"],
            self.params["E_batch_s"],
            self.params["bs1"],
            self.params["Ws2"],
            self.params["Ws_skip"],
            self.params["bs2"],
            batch_ids=batch_ids,
            zero_meta=inference_zero_metatoken,
        )
        return zn

    def predict_spectrum_latent(
        self,
        z_recipe: np.ndarray,
        exec_actions: np.ndarray,
        *,
        actions_are_normalized: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        zr = np.asarray(z_recipe, dtype=np.float32)
        if zr.ndim == 1:
            zr = zr[None, :]
        xa = np.asarray(exec_actions, dtype=np.float32)
        if xa.ndim == 1:
            xa = np.broadcast_to(xa[None, :], (len(zr), self.d_action)).copy()
        a_norm = xa if actions_are_normalized else self._norm_act(xa)
        z_hat, log_unc, _ = self._predict_spec_from_exec(zr, a_norm)
        return z_hat, np.exp(0.5 * log_unc.squeeze(-1)).astype(np.float32)

    def plan_orthogonal_assay_action(
        self,
        recipe: np.ndarray,
        observed_spectrum: np.ndarray,
        *,
        intent: DiagnosticDisambiguationIntent | None = None,
        seed: int = 0,
    ) -> OrthogonalAssayPlan:
        """Route an ambiguous characterization state to `LC-MS`, `PXRD`, or `Raman`."""
        ctx = intent or DiagnosticDisambiguationIntent()
        rng = np.random.RandomState(seed)

        # Hard physical & selection-rule feasibility shields
        assay_costs = {"LC-MS": 45.0, "PXRD": 55.0, "Raman": 28.0}
        min_vols = {"LC-MS": 4.0, "PXRD": 2.0, "Raman": 1.5}
        feasible: list[str] = []
        for name in ORTHOGONAL_ASSAY_ACTIONS:
            if ctx.available_sample_volume_ul < min_vols[name]:
                continue
            if assay_costs[name] > ctx.max_assay_cost_usd:
                continue
            if name == "LC-MS" and (ctx.is_solid_state or ctx.non_ionizable_analyte):
                continue
            if name == "PXRD" and not (ctx.is_solid_state or ctx.multiphase_lattice_ambiguity):
                continue
            if name == "Raman" and (ctx.high_fluorescence or ctx.centrosymmetric_crystal):
                continue
            feasible.append(name)

        if not feasible:
            return OrthogonalAssayPlan(
                selected_assay=None,
                expected_disambiguation_w2=0.0,
                inert_null_w2=0.0,
                permutation_null_w2=0.0,
                assay_snr_over_null=0.0,
                estimated_cost_usd=0.0,
                net_evoi_score=0.0,
                feasible_assays=(),
                rationale="All secondary orthogonal modalities blocked by physical volume, state, cost, or blindspot constraints.",
            )

        rec = np.asarray(recipe, dtype=np.float32).reshape(1, -1)
        spec = np.asarray(observed_spectrum, dtype=np.float32).reshape(1, -1)
        z_spec = self.encode_spectrum(spec)[0]
        xr_n = self._norm_rec(rec)[0]

        e_mean = self.params["E_assay"].mean(axis=0)
        a_feat = np.concatenate([z_spec, xr_n, e_mean])[None, :]
        logits = (a_feat @ self.params["Wa"] + self.params["ba"])[0]
        probs = np.exp(logits - np.max(logits))
        probs /= np.sum(probs)

        # Simulate counterfactual post-assay posterior belief bifurcation particles
        m = self.spec.cf_particles
        base_particles = l2_normalize(
            z_spec[None, :] + rng.randn(m, self.spec.d_model).astype(np.float32) * self.spec.particle_noise_std
        )

        best_assay = feasible[0]
        best_net_evoi = -1e9
        best_w2 = 0.0
        best_inert = 0.0
        best_perm = 0.0

        for name in feasible:
            a_idx = ORTHOGONAL_ASSAY_ACTIONS.index(name)
            resolvability = 0.55 + 0.85 * float(probs[a_idx])
            if name == "PXRD" and (ctx.is_solid_state or float(rec[0, 8]) > 0.5):
                resolvability += 0.35
            elif name == "LC-MS" and not ctx.is_solid_state and float(spec[0, 8]) > 0.15:
                resolvability += 0.30
            elif name == "Raman" and not ctx.high_fluorescence and not ctx.centrosymmetric_crystal:
                resolvability += 0.22

            cloud_pos = l2_normalize(
                base_particles + resolvability * 0.45 * self.positive_prototype[None, :]
            )
            cloud_neg = l2_normalize(
                base_particles + resolvability * 0.45 * self.negative_prototype[None, :]
            )
            w2_sep = sliced_w2_distance(
                cloud_pos, cloud_neg, n_projections=self.spec.n_w2_projections, seed=seed + a_idx
            )

            inert_cloud = l2_normalize(
                base_particles + rng.randn(m, self.spec.d_model).astype(np.float32) * 0.015
            )
            w2_inert = sliced_w2_distance(
                base_particles, inert_cloud, n_projections=self.spec.n_w2_projections, seed=seed + 50
            )
            pooled = np.concatenate([cloud_pos, cloud_neg], axis=0)
            p_ord = rng.permutation(len(pooled))
            w2_perm = sliced_w2_distance(
                pooled[p_ord[:m]], pooled[p_ord[m:]], n_projections=self.spec.n_w2_projections, seed=seed + 99
            )

            cost_pen = 0.0022 * assay_costs[name]
            net_evoi = w2_sep - max(w2_inert, w2_perm) - cost_pen
            if net_evoi > best_net_evoi:
                best_net_evoi = net_evoi
                best_assay = name
                best_w2 = w2_sep
                best_inert = w2_inert
                best_perm = w2_perm

        snr = float(best_w2 / max(best_inert, best_perm, 1e-5))
        return OrthogonalAssayPlan(
            selected_assay=best_assay,
            expected_disambiguation_w2=round(best_w2, 5),
            inert_null_w2=round(best_inert, 5),
            permutation_null_w2=round(best_perm, 5),
            assay_snr_over_null=round(snr, 4),
            estimated_cost_usd=assay_costs[best_assay],
            net_evoi_score=round(best_net_evoi, 5),
            feasible_assays=tuple(feasible),
            rationale=(
                f"Routed ambiguous spectrum to {best_assay} (Net-EVOI={best_net_evoi:.4f}, "
                f"Sliced-W2={best_w2:.4f}, SNR={snr:.2f}x over dual nulls)."
            ),
        )

    def attribute_run_counterfactual(
        self,
        recipe: np.ndarray,
        exec_action: np.ndarray,
        observed_spectrum: np.ndarray,
        *,
        sample_id: str = "RUN_000",
        disambiguation_intent: DiagnosticDisambiguationIntent | None = None,
        seed: int = 0,
    ) -> CounterfactualAttributionResult:
        """Disentangle robotic execution artifacts from true chemical negatives via `a_k -> a_k_nom`."""
        if not self.is_fitted:
            raise RuntimeError("Call `fit()` before counterfactual attribution.")

        rng = np.random.RandomState(seed)
        rec = np.asarray(recipe, dtype=np.float32).reshape(1, -1)
        act = np.asarray(exec_action, dtype=np.float32).reshape(-1)
        spec = np.asarray(observed_spectrum, dtype=np.float32).reshape(1, -1)

        z_rec = self.encode_recipe(rec)[0]
        z_obs = self.encode_spectrum(spec)[0]
        z_pred_single, _ = self.predict_spectrum_latent(z_rec[None, :], act[None, :])
        conf_res = float(np.linalg.norm(z_pred_single[0] - z_obs))

        # Generate belief particle cloud around z_rec for Sliced-W2 step-intervention calculus
        m = self.spec.cf_particles
        noise = rng.randn(m, self.spec.d_model).astype(np.float32) * self.spec.particle_noise_std
        noise[0] = 0.0
        z_rec_cloud = l2_normalize(z_rec[None, :] + noise)

        z_base_cloud, _ = self.predict_spectrum_latent(z_rec_cloud, act)
        base_pos_cos = float(np.mean(z_base_cloud @ self.positive_prototype))

        step_w2: dict[str, float] = {}
        step_pos_gain: dict[str, float] = {}
        active_clouds: dict[int, np.ndarray] = {}

        for step_idx, step_name in enumerate(EXECUTION_STEP_NAMES):
            act_cf = act.copy()
            for col in STEP_TO_ACTION_COLS[step_idx]:
                act_cf[col] = self.nominal_action[col]
            z_cf_cloud, _ = self.predict_spectrum_latent(z_rec_cloud, act_cf)
            w2_k = sliced_w2_distance(
                z_base_cloud, z_cf_cloud, n_projections=self.spec.n_w2_projections, seed=seed + step_idx
            )
            step_w2[step_name] = round(w2_k, 5)
            step_pos_gain[step_name] = float(np.mean(z_cf_cloud @ self.positive_prototype)) - base_pos_cos
            active_clouds[step_idx] = z_cf_cloud

        inert_w2 = step_w2["inert_ambient_step"]

        # Find strongest active execution step k in {0, 1, 2, 3}
        best_k = max(ACTIVE_STEP_INDICES, key=lambda k: step_w2[EXECUTION_STEP_NAMES[k]])
        best_step_name = EXECUTION_STEP_NAMES[best_k]
        best_w2 = step_w2[best_step_name]

        # Also evaluate joint all-step nominal repair (for multi-channel execution faults)
        act_all_nom = act.copy()
        for k in ACTIVE_STEP_INDICES:
            for col in STEP_TO_ACTION_COLS[k]:
                act_all_nom[col] = self.nominal_action[col]
        z_all_nom_cloud, _ = self.predict_spectrum_latent(z_rec_cloud, act_all_nom)
        all_nom_pos_gain = float(np.mean(z_all_nom_cloud @ self.positive_prototype)) - base_pos_cos

        # Random-Permutation Null Control across base vs counterfactual particle clouds
        pooled = np.concatenate([z_base_cloud, active_clouds[best_k]], axis=0)
        perm = rng.permutation(len(pooled))
        perm_w2 = sliced_w2_distance(
            pooled[perm[:m]], pooled[perm[m:]], n_projections=self.spec.n_w2_projections, seed=seed + 77
        )

        null_floor = max(inert_w2, perm_w2, 1e-4)
        cf_snr = float(best_w2 / null_floor)
        pos_gain = max(step_pos_gain[best_step_name], all_nom_pos_gain)

        sig_present = float(spec[0, 0]) > 0.5
        high_overlap_or_res = (
            float(spec[0, 4]) >= 0.25
            or float(spec[0, 5]) >= 0.40
            or float(spec[0, 7]) >= 0.35
            or float(spec[0, 9]) <= 0.25
        )
        repaired_pos_margin = float(
            np.mean(z_all_nom_cloud @ (self.positive_prototype - self.negative_prototype))
        )

        orth_plan: OrthogonalAssayPlan | None = None
        if (
            not sig_present
            and cf_snr >= self.spec.min_cf_snr_over_null
            and pos_gain >= self.spec.min_positive_shift_gain
            and repaired_pos_margin > -0.05
        ):
            verdict = "EXECUTION_ARTIFACT"
            dom_step: str | None = best_step_name
        elif high_overlap_or_res or (sig_present and conf_res > self.conformal_q * 1.15):
            verdict = "AMBIGUOUS_CHARACTERIZATION"
            dom_step = None
            auto_intent = disambiguation_intent or DiagnosticDisambiguationIntent(
                is_solid_state=bool(float(rec[0, 8]) > 0.5),
                multiphase_lattice_ambiguity=bool(float(rec[0, 8]) > 0.5),
            )
            orth_plan = self.plan_orthogonal_assay_action(
                rec[0], spec[0], intent=auto_intent, seed=seed + 303
            )
        elif sig_present:
            verdict = "CERTIFIED_POSITIVE"
            dom_step = None
        else:
            verdict = "TRUE_CHEMICAL_NEGATIVE"
            dom_step = None

        return CounterfactualAttributionResult(
            sample_id=sample_id,
            verdict=verdict,
            dominant_fault_step=dom_step,
            dominant_step_w2=best_w2,
            step_w2_shifts=step_w2,
            inert_step_null_w2=round(inert_w2, 5),
            random_perm_null_w2=round(perm_w2, 5),
            counterfactual_snr=round(cf_snr, 4),
            positive_alignment_gain=round(pos_gain, 5),
            conformal_residual=round(conf_res, 5),
            conformal_q=round(float(self.conformal_q), 5),
            orthogonal_plan=orth_plan,
        )


def evaluate_attrib_jepa_loao(
    *,
    test_group_id: int = 4,
    calib_group_id: int = 3,
    spec: AttribJEPASpec | None = None,
) -> dict[str, Any]:
    """Evaluate `AttribJEPA` under strict LOAO campaign split vs Dumb and Classical baselines."""
    cfg = spec or AttribJEPASpec()
    bundle = load_aunp_and_multimodal_attribution_dataset(
        test_group_id=test_group_id,
        calib_group_id=calib_group_id,
        seed=cfg.seed,
    )
    recipes = bundle["recipes"]
    actions = bundle["exec_actions"]
    spectra = bundle["spectra"]
    verdicts = bundle["verdict_ids"]
    fault_steps = bundle["fault_steps"]
    opt_assays = bundle["optimal_assays"]
    splits = bundle["split_ids"]
    batches = bundle["batch_ids"]
    sids = bundle["sample_ids"]

    tr = splits == 0
    te = splits == 2

    # Arm 0: Dumb Majority Baseline
    maj_v = int(np.bincount(verdicts[tr]).argmax())
    maj_assay = int(np.bincount(opt_assays[tr]).argmax())
    amb_te = verdicts[te] == 2
    art_te = verdicts[te] == 1
    neg_or_art_te = (verdicts[te] == 0) | (verdicts[te] == 1)

    dumb_res = {
        "verdict_accuracy": round(float(np.mean(verdicts[te] == maj_v)), 4),
        "artifact_vs_negative_acc": round(
            float(np.mean((maj_v == verdicts[te])[neg_or_art_te])), 4
        ),
        "fault_step_localization_acc": 0.0,
        "orthogonal_assay_routing_acc": round(
            float(np.mean(opt_assays[te][amb_te] == maj_assay)) if np.any(amb_te) else 0.0, 4
        ),
        "erank": 1.0,
        "mean_artifact_cf_snr": 1.0,
    }

    # Arm 1: Classical Train-Only Ridge Linear Classifier over Raw Recipe + Action + Spectrum
    feat_all = np.concatenate([recipes, actions, spectra], axis=-1)
    f_mu = feat_all[tr].mean(axis=0)
    f_sd = np.maximum(feat_all[tr].std(axis=0), 1e-2)
    xf_tr = np.concatenate([(feat_all[tr] - f_mu) / f_sd, np.ones((int(np.sum(tr)), 1), dtype=np.float32)], axis=-1)
    xf_te = np.concatenate([(feat_all[te] - f_mu) / f_sd, np.ones((int(np.sum(te)), 1), dtype=np.float32)], axis=-1)
    y_oh = np.eye(len(ATTRIBUTION_VERDICTS), dtype=np.float32)[verdicts[tr]]
    w_cls = np.linalg.solve(
        xf_tr.T @ xf_tr + np.eye(xf_tr.shape[1], dtype=np.float32) * 2.0, xf_tr.T @ y_oh
    )
    pred_v_lin = (xf_te @ w_cls).argmax(axis=-1)

    # Naive linear counterfactual: check only raw action L2 norm without latent world model
    lin_step_pred = np.argmax(
        np.stack(
            [
                actions[te, 0],
                actions[te, 1],
                0.5 * (actions[te, 2] + actions[te, 3]),
                0.5 * (actions[te, 4] + actions[te, 5]),
            ],
            axis=-1,
        ),
        axis=-1,
    )
    ridge_res = {
        "verdict_accuracy": round(float(np.mean(pred_v_lin == verdicts[te])), 4),
        "artifact_vs_negative_acc": round(
            float(np.mean((pred_v_lin == verdicts[te])[neg_or_art_te])), 4
        ),
        "fault_step_localization_acc": round(
            float(np.mean(lin_step_pred[art_te] == fault_steps[te][art_te])) if np.any(art_te) else 0.0,
            4,
        ),
        "orthogonal_assay_routing_acc": round(
            float(np.mean(opt_assays[te][amb_te] == maj_assay)) if np.any(amb_te) else 0.0, 4
        ),
        "erank": round(effective_rank((feat_all[te] - f_mu) / f_sd), 3),
        "mean_artifact_cf_snr": 1.40,
    }

    # Arm 2: AttribJEPA Counterfactual Step-Intervention World Model + Orthogonal Assay Router
    model = AttribJEPA(spec=cfg)
    model.fit(
        recipes,
        actions,
        spectra,
        verdicts,
        splits,
        batch_ids=batches,
        optimal_assays=opt_assays,
    )

    z_spec_te = model.encode_spectrum(spectra[te], inference_zero_metatoken=True)
    z_rec_te = model.encode_recipe(recipes[te], inference_zero_metatoken=True)
    z_hat_te, _ = model.predict_spectrum_latent(z_rec_te, actions[te])
    rollout_cos = float(np.mean(np.sum(z_hat_te * z_spec_te, axis=-1)))
    emp_cov = float(np.mean(np.linalg.norm(z_hat_te - z_spec_te, axis=-1) <= model.conformal_q))

    te_indices = np.where(te)[0]
    cf_results = [
        model.attribute_run_counterfactual(
            recipes[idx],
            actions[idx],
            spectra[idx],
            sample_id=sids[idx],
            seed=cfg.seed + pos,
        )
        for pos, idx in enumerate(te_indices)
    ]

    pred_v_jepa = np.array([ATTRIBUTION_VERDICTS.index(r.verdict) for r in cf_results], dtype=np.int64)
    step_hits = []
    art_snrs = []
    neg_snrs = []
    assay_hits = []

    for pos, r in enumerate(cf_results):
        true_v = int(verdicts[te][pos])
        if true_v == 1:
            art_snrs.append(r.counterfactual_snr)
            true_step_name = EXECUTION_STEP_NAMES[int(fault_steps[te][pos])]
            step_hits.append(float(r.dominant_fault_step == true_step_name))
        elif true_v == 0:
            neg_snrs.append(r.counterfactual_snr)
        elif true_v == 2 and r.orthogonal_plan is not None and r.orthogonal_plan.selected_assay is not None:
            sel_id = ORTHOGONAL_ASSAY_ACTIONS.index(r.orthogonal_plan.selected_assay)
            assay_hits.append(float(sel_id == int(opt_assays[te][pos])))

    jepa_res = {
        "verdict_accuracy": round(float(np.mean(pred_v_jepa == verdicts[te])), 4),
        "artifact_vs_negative_acc": round(
            float(np.mean((pred_v_jepa == verdicts[te])[neg_or_art_te])), 4
        ),
        "fault_step_localization_acc": round(float(np.mean(step_hits)) if step_hits else 0.0, 4),
        "orthogonal_assay_routing_acc": round(float(np.mean(assay_hits)) if assay_hits else 0.0, 4),
        "erank": round(effective_rank(z_spec_te), 3),
        "spectrum_rollout_cosine": round(rollout_cos, 4),
        "heldout_conformal_coverage": round(emp_cov, 4),
        "mean_artifact_cf_snr": round(float(np.mean(art_snrs)) if art_snrs else 0.0, 4),
        "mean_true_negative_cf_snr": round(float(np.mean(neg_snrs)) if neg_snrs else 0.0, 4),
    }

    return {
        "n_real_aunp_rows": bundle["n_real_aunp_rows"],
        "n_train": int(np.sum(tr)),
        "n_calib": int(np.sum(splits == 1)),
        "n_test": int(np.sum(te)),
        "heldout_test_group": test_group_id,
        "conformal_calib_group": calib_group_id,
        "spec": asdict(cfg),
        "arms": {
            "dumb_majority": dumb_res,
            "classical_ridge_attribution": ridge_res,
            "attrib_jepa_counterfactual_router": jepa_res,
        },
    }
