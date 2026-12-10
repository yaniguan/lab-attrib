"""Autonomous Synthesis Execution + Spectral Residual Attribution Pipeline (Pipeline 7).

Connects execution-side hardware operation logs (robotic liquid/powder dosing, hotplate/furnace
thermal telemetry, queue/transfer delays, ambient temperature/humidity) with characterization-side
spectral residuals (UV-Vis plasmonic peak/broadening/baseline anomalies and powder XRD precursor
ghost-peak / R_wp deconvolution) using a 100% zero-dependency Python stdlib core.

Supported public autonomous synthesis log families:
1. `aunp_autonomous_17786205` (`CC-BY-4.0`, DOI `10.5281/zenodo.17786205`, `KIST_CSRC`):
   Autonomous gold nanoparticle synthesis JSON logs (`metadata`, `process.Synthesis` pump/heater/arm
   telemetry, `jobWaitingTime(sec)`, ambient temp/humidity) paired with 2,048-channel `UV_GetAbs`
   absorbance spectra.
2. `alab_solid_state_synthesis` (`CC-BY-4.0` / `MIT`, `CederGroupHub/alab_gpss_public` DOI
   `10.5281/zenodo.19396297` & `CederGroupHub/alabos`):
   Autonomous solid-state powder dosing, furnace heating, crucible transfer, and post-synthesis
   powder XRD (`xrd_deconvolve` multiphase NNLS or `alab_gpss` Rietveld refinement) logs.

Causal Failure Hypotheses (`FAILURE_HYPOTHESES`):
- `dosing_fault`
- `thermal_fault`
- `transfer_delay_oxidation`
- `instrument_artifact`
- `intrinsic_chemistry_infeasible`
(plus `nominal_certified_positive` when synthesis succeeds cleanly and identifiably).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from lab_attrib.blame import (
    MAX_DISPENSE_ERROR_PERMILLE,
    MAX_PRECURSOR_OVERLAP_PERMILLE,
    MAX_SPECTRAL_RESIDUAL_PERMILLE,
    MIN_RESOLVABLE_SNR_TENTHS,
    AssayTelemetry,
    AttributionOutcome,
    AttributionReport,
    SpectralFitMethod,
    diagnose_assay,
    max_residual_for_fit_method,
)
from lab_attrib.ledger import CertifiedLedger
from lab_attrib.open_datasets import render_reference_xrd_spectrum
from lab_attrib.orthogonal_router import OrthogonalRoutingDecision, route_orthogonal_assay
from lab_attrib.xrd_deconvolve import deconvolve_spectrum

RESOURCES_DIR = Path(__file__).resolve().parent / "resources"
BUNDLED_AUNP_ATTRIB_CSV = RESOURCES_DIR / "aunp_synthesis_attribution.csv"

AUNP_TRAIN_SHA256 = "c8932d2b05aa83091048516e68a71ca321c4ecc3f1ef2a9902fba2489c781895"
AUNP_EVAL_SHA256 = "f33bf294ea52ba12967123a4d8d6ca38bf539b3baf9a2c119d1d5331ecc7406e"

FAILURE_HYPOTHESES: tuple[str, ...] = (
    "dosing_fault",
    "thermal_fault",
    "transfer_delay_oxidation",
    "instrument_artifact",
    "intrinsic_chemistry_infeasible",
)

ALL_ATTRIBUTION_HYPOTHESES: tuple[str, ...] = FAILURE_HYPOTHESES + (
    "nominal_certified_positive",
)

SYNTHESIS_LOG_DATASETS: dict[str, dict[str, Any]] = {
    "aunp_autonomous_17786205": {
        "dataset_id": "aunp_autonomous_17786205",
        "title": "Synthesis data of gold nanoparticle using autonomous lab (KIST_CSRC)",
        "doi": "10.5281/zenodo.17786205",
        "url": "https://doi.org/10.5281/zenodo.17786205",
        "spdx_license": "CC-BY-4.0",
        "commercial_use_ok": True,
        "modality": "UV-Vis + Robotic Liquid Synthesis",
        "n_records": 119,
        "bundled_csv": str(BUNDLED_AUNP_ATTRIB_CSV),
    },
    "alab_solid_state_synthesis": {
        "dataset_id": "alab_solid_state_synthesis",
        "title": "A-Lab GPSS & alabos Autonomous Solid-State Dosing/Furnace/Transfer + XRD Logs",
        "doi": "10.5281/zenodo.19396297",
        "url": "https://github.com/CederGroupHub/alab_gpss_public",
        "companion_repo": "https://github.com/CederGroupHub/alabos",
        "spdx_license": "CC-BY-4.0",
        "companion_spdx_license": "MIT",
        "commercial_use_ok": True,
        "modality": "Powder XRD + Robotic Solid-State Synthesis",
        "n_records": 352,
        "bundled_csv": None,
    },
}


def _require_finite(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be numeric, got bool {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


def _parse_dt(raw: Any) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y%m%d_%H%M%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------
# Stage 1: Autonomous Synthesis Execution Log & Spectral Residual Ingestors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpectralResidualSummary:
    """Characterization-side spectral diagnostics extracted from UV-Vis or powder XRD."""

    modality: str
    target_signal_present: bool
    primary_metric_value: float
    peak_position: float
    peak_fwhm: float
    precursor_overlap_permille: int
    spectral_residual_permille: int
    snr_tenths: int
    spectrometer_baseline_shift: float
    aggregation_or_ghost_permille: int
    detector_saturated_or_corrupt: bool
    fit_method: SpectralFitMethod = SpectralFitMethod.RIETVELD
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["fit_method"] = self.fit_method.value
        payload["notes"] = list(self.notes)
        return payload


@dataclass(frozen=True)
class SynthesisExecutionRecord:
    """Normalized execution-side + characterization-side autonomous synthesis record."""

    sample_id: str
    dataset_id: str
    domain: str  # "liquid_nanoparticle" or "solid_state_ceramic"
    timestamp: str
    target_doses: dict[str, float]
    actual_doses: dict[str, float]
    thermal_setpoint_c: float
    thermal_actual_c: float
    queue_wait_s: float
    turnaround_s: float
    ambient_temp_c: float
    ambient_humidity_pct: float
    moisture_or_aging_sensitive: bool
    spectral: SpectralResidualSummary
    spdx_license: str = "CC-BY-4.0"
    citation_doi: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "dataset_id": self.dataset_id,
            "domain": self.domain,
            "timestamp": self.timestamp,
            "target_doses": dict(self.target_doses),
            "actual_doses": dict(self.actual_doses),
            "thermal_setpoint_c": self.thermal_setpoint_c,
            "thermal_actual_c": self.thermal_actual_c,
            "queue_wait_s": self.queue_wait_s,
            "turnaround_s": self.turnaround_s,
            "ambient_temp_c": self.ambient_temp_c,
            "ambient_humidity_pct": self.ambient_humidity_pct,
            "moisture_or_aging_sensitive": self.moisture_or_aging_sensitive,
            "spectral": self.spectral.to_dict(),
            "spdx_license": self.spdx_license,
            "citation_doi": self.citation_doi,
            "metadata": dict(self.metadata),
        }


def analyze_uv_vis_spectrum_stdlib(
    wavelength_nm: Sequence[float],
    absorbance: Sequence[float],
    *,
    boxcar_size: int = 10,
    wl_min: float = 300.0,
    wl_max: float = 849.0,
    plasmon_min_nm: float = 500.0,
    prominence_min: float = 0.015,
    min_peak_width_nm: float = 18.0,
) -> SpectralResidualSummary:
    """Zero-dependency stdlib UV-Vis LSPR peak, broadening shoulder & baseline residual analyzer."""
    if len(wavelength_nm) != len(absorbance) or len(wavelength_nm) < 20:
        return SpectralResidualSummary(
            modality="UV-Vis",
            target_signal_present=False,
            primary_metric_value=0.0,
            peak_position=0.0,
            peak_fwhm=0.0,
            precursor_overlap_permille=0,
            spectral_residual_permille=1000,
            snr_tenths=0,
            spectrometer_baseline_shift=1.0,
            aggregation_or_ghost_permille=0,
            detector_saturated_or_corrupt=True,
            notes=("MISSING_OR_TRUNCATED_UV_VIS_SPECTRUM",),
        )

    pairs: list[tuple[float, float]] = []
    for i, (w_raw, a_raw) in enumerate(zip(wavelength_nm, absorbance)):
        try:
            wv = _require_finite(w_raw, f"wavelength[{i}]")
            av = _require_finite(a_raw, f"absorbance[{i}]")
        except ValueError:
            return SpectralResidualSummary(
                modality="UV-Vis",
                target_signal_present=False,
                primary_metric_value=0.0,
                peak_position=0.0,
                peak_fwhm=0.0,
                precursor_overlap_permille=0,
                spectral_residual_permille=1000,
                snr_tenths=0,
                spectrometer_baseline_shift=1.0,
                aggregation_or_ghost_permille=0,
                detector_saturated_or_corrupt=True,
                notes=("NONFINITE_UV_VIS_CHANNEL",),
            )
        pairs.append((wv, av))

    pairs.sort(key=lambda t: t[0])
    uv_vals = [a for w, a in pairs if w < wl_min]
    vis_pairs = [(w, a) for w, a in pairs if wl_min <= w <= wl_max]
    if len(vis_pairs) < 20:
        vis_pairs = pairs

    w_vis = [p[0] for p in vis_pairs]
    s_vis = [p[1] for p in vis_pairs]
    n = len(s_vis)

    k = max(1, min(int(boxcar_size), n // 4))
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    padded = [s_vis[0]] * pad_l + s_vis + [s_vis[-1]] * pad_r
    smooth: list[float] = []
    running = sum(padded[:k])
    smooth.append(running / float(k))
    for i in range(1, n):
        running += padded[i + k - 1] - padded[i - 1]
        smooth.append(running / float(k))

    residuals = [abs(s_vis[i] - smooth[i]) for i in range(n)]
    rms_noise = math.sqrt(sum(r * r for r in residuals) / float(n))
    max_spike = max(residuals)
    vis_min = min(smooth)
    vis_max = max(smooth)
    uv_underflow = min(uv_vals) if uv_vals else 0.0

    # Baseline shift quantified on visible baseline floor + severe UV lamp dark-reference drift
    vis_floor_vals = [smooth[i] for i in range(n) if w_vis[i] >= 380.0]
    vis_floor = min(vis_floor_vals) if vis_floor_vals else vis_min
    baseline_shift = abs(min(0.0, vis_floor)) + max(0.0, vis_floor - 0.35)
    if uv_underflow < -1.25:
        baseline_shift = max(baseline_shift, round(abs(uv_underflow) * 0.08, 4))

    saturated_or_corrupt = (vis_max > 3.20) or (vis_min < -0.15) or (max_spike > 0.52)

    # Interior plasmonic peak search in [plasmon_min_nm, wl_max]
    best_idx = -1
    best_height = -1e9
    best_prom = 0.0
    best_fwhm = 0.0

    for idx in range(2, n - 2):
        if w_vis[idx] < plasmon_min_nm:
            continue
        val = smooth[idx]
        if val < smooth[idx - 1] or val < smooth[idx + 1]:
            continue
        if not (val > smooth[idx - 1] or val > smooth[idx + 1]):
            continue

        l_bound = 0
        for j in range(idx - 1, -1, -1):
            if smooth[j] > val:
                l_bound = j
                break
        r_bound = n - 1
        for j in range(idx + 1, n):
            if smooth[j] > val:
                r_bound = j
                break

        left_min = min(smooth[l_bound : idx + 1])
        right_min = min(smooth[idx : r_bound + 1])
        prom = val - max(left_min, right_min)
        if prom < prominence_min:
            continue

        half_prom = val - 0.5 * prom
        ls = idx
        while ls > l_bound and smooth[ls] > half_prom:
            ls -= 1
        rs = idx
        while rs < r_bound and smooth[rs] > half_prom:
            rs += 1
        if (w_vis[rs] - w_vis[ls]) < min_peak_width_nm:
            continue

        if val > best_height:
            best_height = val
            best_idx = idx
            best_prom = prom

            bl_pos = max(0.0, vis_floor)
            half_abs = bl_pos + 0.5 * max(prom, val - bl_pos)
            lf = idx
            while lf > 0 and smooth[lf] > half_abs:
                lf -= 1
            rf = idx
            while rf < n - 1 and smooth[rf] > half_abs:
                rf += 1
            best_fwhm = w_vis[rf] - w_vis[lf]

    nir_vals = [smooth[i] for i in range(n) if 780.0 <= w_vis[i] <= 845.0]
    nir_mean = (sum(nir_vals) / float(len(nir_vals))) if nir_vals else 0.0
    notes: list[str] = []

    if best_idx >= 0:
        lmax = w_vis[best_idx]
        pk_abs = max(0.0, best_height)
        snr_val = best_prom / max(rms_noise, 0.004)
        snr_tenths = min(999, max(35, int(round(10.0 * snr_val))))

        # Aggregation / polydisperse shoulder score: extreme FWHM broadening (> 260 nm)
        # coupled with flat elevated NIR flocculation tail when primary peak is < 700 nm
        broad_excess = max(0.0, (best_fwhm - 260.0) / 220.0)
        nir_tail_excess = (
            max(0.0, (nir_mean / max(pk_abs, 0.05)) - 0.72) if lmax < 700.0 else 0.0
        )
        agg_permille = min(1000, max(0, int(round(1000.0 * (0.45 * broad_excess + 0.85 * nir_tail_excess)))))
        if agg_permille > MAX_PRECURSOR_OVERLAP_PERMILLE:
            notes.append("PLASMONIC_AGGREGATION_BROADENING_SHOULDER")

        norm_denom = sum(abs(v) for v in smooth) or 1.0
        rwp_permille = min(1000, max(5, int(round(1000.0 * (sum(residuals) / norm_denom)))))
        return SpectralResidualSummary(
            modality="UV-Vis",
            target_signal_present=(pk_abs >= 0.08 and best_prom >= 0.02),
            primary_metric_value=round(pk_abs, 5),
            peak_position=round(lmax, 3),
            peak_fwhm=round(best_fwhm, 3),
            precursor_overlap_permille=agg_permille,
            spectral_residual_permille=rwp_permille,
            snr_tenths=snr_tenths,
            spectrometer_baseline_shift=round(baseline_shift, 4),
            aggregation_or_ghost_permille=agg_permille,
            detector_saturated_or_corrupt=saturated_or_corrupt,
            fit_method=SpectralFitMethod.RIETVELD,
            notes=tuple(notes),
        )

    # No interior plasmonic peak resolved -> check whether baseline/SNR is clean enough for CERTIFIED_NEGATIVE
    dynamic_span = max(0.05, vis_max - max(0.0, vis_min))
    snr_clean_blank = int(round(10.0 * (dynamic_span / max(rms_noise, 0.004))))
    snr_tenths = min(400, max(35 if not saturated_or_corrupt else 10, snr_clean_blank))
    rwp_permille = min(1000, max(10, int(round(1000.0 * (rms_noise / max(dynamic_span, 0.08))))))
    notes.append("NO_PLASMONIC_LSPR_PEAK_DETECTED")
    return SpectralResidualSummary(
        modality="UV-Vis",
        target_signal_present=False,
        primary_metric_value=0.0,
        peak_position=0.0,
        peak_fwhm=0.0,
        precursor_overlap_permille=0,
        spectral_residual_permille=min(rwp_permille, 85) if not saturated_or_corrupt else 350,
        snr_tenths=snr_tenths,
        spectrometer_baseline_shift=round(baseline_shift, 4),
        aggregation_or_ghost_permille=0,
        detector_saturated_or_corrupt=saturated_or_corrupt,
        fit_method=SpectralFitMethod.RIETVELD,
        notes=tuple(notes),
    )


def parse_aunp_execution_json(
    payload: Mapping[str, Any],
    *,
    sample_id: str = "AUNP_001",
    source_split: str = "train_al",
) -> SynthesisExecutionRecord:
    """Ingest a KIST Autonomous AuNP synthesis JSON log (`10.5281/zenodo.17786205`, `CC-BY-4.0`)."""
    md = dict(payload.get("metadata") or {})
    alg = dict(payload.get("algorithm") or {})
    prange = dict(alg.get("prangeDict") or {})
    synth_list = list((payload.get("process") or {}).get("Synthesis") or [])

    actual_doses: dict[str, float] = {}
    target_doses: dict[str, float] = {}
    heat_setpoint_c = 30.0
    stirrer_actual_c = 25.0
    unmapped_pump_channels: list[str] = []

    for mod in synth_list:
        for task in list(mod.get("Data") or []):
            tname = str(task.get("Task") or "")
            tdata = dict(task.get("Data") or {})
            if tname == "BatchSynthesis_AddSolution":
                sol = str(tdata.get("Solution") or "unknown")
                v_raw = tdata.get("Volume", 0.0)
                vol = float(v_raw.get("Value", 0.0)) if isinstance(v_raw, Mapping) else float(v_raw or 0.0)
                tgt_raw = tdata.get("TargetVolume")
                tgt = float(tgt_raw) if tgt_raw is not None else vol
                # Check prangeDict bounds if provided
                pr_key = f"AddSolution={sol}_Volume"
                if pr_key in prange and isinstance(prange[pr_key], Sequence) and len(prange[pr_key]) >= 2:
                    lo_v, hi_v = float(prange[pr_key][0]), float(prange[pr_key][1])
                    if tgt_raw is None and (vol < lo_v or vol > hi_v):
                        tgt = min(max(vol, lo_v), hi_v)
                actual_doses[sol] = round(actual_doses.get(sol, 0.0) + vol, 3)
                target_doses[sol] = round(target_doses.get(sol, 0.0) + tgt, 3)

                dev = dict(tdata.get("Device") or {})
                if str(dev.get("PumpUsbAddr", "")) == "None":
                    unmapped_pump_channels.append(sol)
            elif tname == "BatchSynthesis_Heat":
                t_obj = tdata.get("Temperature")
                if isinstance(t_obj, Mapping) and t_obj.get("Value") is not None:
                    heat_setpoint_c = float(t_obj["Value"])
                s0 = dict((tdata.get("Device") or {}).get("Stirrer_0") or {})
                if s0.get("Temperature") is not None:
                    stirrer_actual_c = float(s0["Temperature"])

    uv_data = dict(((payload.get("result") or {}).get("UV_GetAbs") or {}).get("Data") or {})
    wl = list(uv_data.get("Wavelength") or [])
    raw_spec = list(uv_data.get("RawSpectrum") or uv_data.get("Spectrum") or [])
    spec_summary = analyze_uv_vis_spectrum_stdlib(wl, raw_spec)

    t_sub = _parse_dt(md.get("jobSubmitTime"))
    t_start = _parse_dt(md.get("jobStartTime"))
    t_fin = _parse_dt(md.get("jobFinishTime"))
    m_uv = re.search(r"(\d{8}_\d{6})", str(uv_data.get("Name") or ""))
    t_uv = _parse_dt(m_uv.group(1)) if m_uv else None

    logged_wait = md.get("jobWaitingTime(sec)", 0.0)
    logged_wait_s = float(logged_wait) if isinstance(logged_wait, (int, float)) else 0.0
    queue_wait_s = (
        max(logged_wait_s, (t_start - t_sub).total_seconds())
        if (t_sub is not None and t_start is not None)
        else logged_wait_s
    )

    tat_raw = md.get("jobTurnAroundTime(sec)")
    if isinstance(tat_raw, (int, float)) and math.isfinite(float(tat_raw)):
        turnaround_s = float(tat_raw)
    elif t_start is not None and t_fin is not None and t_fin > t_start:
        turnaround_s = (t_fin - t_start).total_seconds()
    elif t_start is not None and t_uv is not None and t_uv > t_start:
        turnaround_s = (t_uv - t_start).total_seconds()
    else:
        turnaround_s = 210.0

    eff_dt = (
        t_uv
        if (t_uv is not None and t_start is not None and t_uv >= t_start)
        else (t_start or t_sub or datetime(2025, 3, 6, 0, 0, 0))
    )
    hum_raw = str(md.get("humidity", "68%")).replace("%", "").strip()
    try:
        humidity_pct = float(hum_raw)
    except ValueError:
        humidity_pct = 68.0
    ambient_temp_c = float(md.get("temperature", 25.0) or 25.0)

    return SynthesisExecutionRecord(
        sample_id=sample_id,
        dataset_id="aunp_autonomous_17786205",
        domain="liquid_nanoparticle",
        timestamp=eff_dt.isoformat(),
        target_doses=target_doses,
        actual_doses=actual_doses,
        thermal_setpoint_c=round(heat_setpoint_c, 2),
        thermal_actual_c=round(stirrer_actual_c, 2),
        queue_wait_s=round(queue_wait_s, 2),
        turnaround_s=round(turnaround_s, 2),
        ambient_temp_c=round(ambient_temp_c, 2),
        ambient_humidity_pct=round(humidity_pct, 2),
        moisture_or_aging_sensitive=True,  # Colloidal goldSeed ages/ostwald-ripens on prolonged queue wait
        spectral=spec_summary,
        spdx_license="CC-BY-4.0",
        citation_doi="10.5281/zenodo.17786205",
        metadata={
            "source_split": source_split,
            "surrogate_model": str(alg.get("surrogateModel") or "grid_eval"),
            "sampling_method": str(alg.get("sampling_method") or "grid"),
            "unmapped_pump_channels": unmapped_pump_channels,
        },
    )


def parse_alab_synthesis_record(
    entry: Mapping[str, Any],
    *,
    two_theta_grid: Sequence[float] | None = None,
) -> SynthesisExecutionRecord:
    """Ingest an `A-Lab` / `alabos` solid-state dosing, furnace, transfer & XRD synthesis record."""
    sid = str(entry.get("sample_id") or entry.get("name") or f"ALAB-{int(entry.get('sample_index', 0)):03d}")
    ts = str(entry.get("timestamp") or "2025-01-15T12:00:00")

    dosing = dict(entry.get("powder_dosing") or {})
    target_masses = {str(k): _require_finite(v, f"target_masses[{k}]") for k, v in dict(dosing.get("target_masses_mg") or {"precursor_A": 250.0, "precursor_B": 250.0}).items()}
    actual_masses = {str(k): _require_finite(v, f"actual_masses[{k}]") for k, v in dict(dosing.get("actual_masses_mg") or target_masses).items()}

    furnace = dict(entry.get("furnace") or {})
    sp_temp = _require_finite(furnace.get("setpoint_temp_c", 900.0), "setpoint_temp_c")
    act_temp = _require_finite(furnace.get("actual_peak_temp_c", sp_temp), "actual_peak_temp_c")

    transfer = dict(entry.get("transfer") or {})
    transfer_delay_s = _require_finite(transfer.get("queue_or_air_exposure_s", 45.0), "queue_or_air_exposure_s")
    turnaround_s = _require_finite(transfer.get("total_turnaround_s", 14_400.0), "total_turnaround_s")
    moisture_sensitive = bool(transfer.get("moisture_or_oxidation_sensitive", True))

    env = dict(entry.get("environment") or {})
    amb_temp = _require_finite(env.get("ambient_temp_c", 23.0), "ambient_temp_c")
    amb_hum = _require_finite(env.get("ambient_humidity_pct", 35.0), "ambient_humidity_pct")

    xrd = dict(entry.get("xrd") or entry.get("xrd_analysis_result") or {})
    if "observed_intensities" in xrd and "target_phase_id" in xrd:
        grid = list(two_theta_grid) if two_theta_grid is not None else list(xrd["two_theta_deg"])
        obs_y = [_require_finite(v, "obs_y") for v in xrd["observed_intensities"]]
        prec_ids = list(xrd.get("precursor_phase_ids") or [])
        prec_spectra = [render_reference_xrd_spectrum(pid, grid, fwhm_deg=0.65) for pid in prec_ids]
        targ_spec = render_reference_xrd_spectrum(str(xrd["target_phase_id"]), grid, fwhm_deg=0.65)
        deconv = deconvolve_spectrum(
            obs_y,
            prec_spectra,
            targ_spec,
            two_theta_grid=grid,
            min_hit_amplitude=0.22,
            noise_sigma=0.03,
        )
        bg_shift = abs(float(deconv.fitted_shift_deg)) + (
            sum(deconv.background_weights) / max(1.0, float(len(deconv.background_weights)))
            if deconv.background_weights
            else 0.0
        )
        notes: list[str] = list(deconv.diagnostic_notes)
        if deconv.precursor_overlap_permille > MAX_PRECURSOR_OVERLAP_PERMILLE:
            notes.append("XRD_PRECURSOR_GHOST_PEAK_SHADOWING")
        spec_summary = SpectralResidualSummary(
            modality="XRD",
            target_signal_present=deconv.target_signal_present,
            primary_metric_value=round(deconv.target_amplitude, 5),
            peak_position=0.0,
            peak_fwhm=0.65,
            precursor_overlap_permille=deconv.precursor_overlap_permille,
            spectral_residual_permille=deconv.spectral_residual_permille,
            snr_tenths=deconv.snr_tenths,
            spectrometer_baseline_shift=round(float(xrd.get("zero_point_shift_deg", bg_shift)), 4),
            aggregation_or_ghost_permille=deconv.precursor_overlap_permille,
            detector_saturated_or_corrupt=bool(xrd.get("detector_corrupt", not deconv.converged)),
            fit_method=SpectralFitMethod.STICK_NNLS,
            notes=tuple(notes),
        )
    else:
        weights = {
            str(k): float(v)
            for k, v in dict(xrd.get("weight_fractions_of_each_phases") or {}).items()
        }
        target_key = str(xrd.get("target_keyword") or "spinel").lower()
        target_frac = sum(w for name, w in weights.items() if target_key in name.lower())
        rwp_raw = str(xrd.get("Rwp (%)") or xrd.get("rwp_pct") or "6.5").replace("%", "").strip()
        rwp_pct = _require_finite(rwp_raw, "Rwp (%)")
        rwp_permille = min(1000, max(0, int(round(10.0 * rwp_pct))))
        extra_peaks = list(xrd.get("extra_peaks") or [])
        overlap_permille = int(
            xrd.get(
                "precursor_overlap_permille",
                min(1000, int(round(140.0 * len(extra_peaks)))),
            )
        )
        notes = []
        if extra_peaks:
            notes.append("UNACCOUNTED_EXTRA_XRD_REFLECTIONS")
        spec_summary = SpectralResidualSummary(
            modality="XRD",
            target_signal_present=(target_frac >= 0.50),
            primary_metric_value=round(target_frac, 5),
            peak_position=0.0,
            peak_fwhm=0.55,
            precursor_overlap_permille=overlap_permille,
            spectral_residual_permille=rwp_permille,
            snr_tenths=int(xrd.get("snr_tenths", 85 if weights else 15)),
            spectrometer_baseline_shift=round(float(xrd.get("zero_point_shift_deg", 0.02)), 4),
            aggregation_or_ghost_permille=overlap_permille,
            detector_saturated_or_corrupt=bool(xrd.get("detector_corrupt", False)),
            fit_method=SpectralFitMethod.RIETVELD,
            notes=tuple(notes),
        )

    return SynthesisExecutionRecord(
        sample_id=sid,
        dataset_id="alab_solid_state_synthesis",
        domain="solid_state_ceramic",
        timestamp=ts,
        target_doses=target_masses,
        actual_doses=actual_masses,
        thermal_setpoint_c=sp_temp,
        thermal_actual_c=act_temp,
        queue_wait_s=transfer_delay_s,
        turnaround_s=turnaround_s,
        ambient_temp_c=amb_temp,
        ambient_humidity_pct=amb_hum,
        moisture_or_aging_sensitive=moisture_sensitive,
        spectral=spec_summary,
        spdx_license=str(entry.get("spdx_license") or "CC-BY-4.0"),
        citation_doi=str(entry.get("citation_doi") or "10.5281/zenodo.19396297"),
        metadata={
            "composition": str(entry.get("composition") or sid),
            "centrosymmetric_crystal": bool(entry.get("centrosymmetric_crystal", False)),
        },
    )


# ---------------------------------------------------------------------------
# Stage 2: Operational Deviation Quantifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttributionThresholds:
    """Physical execution & spectrometer residual thresholds for joint blame attribution."""

    max_dosing_error_pct: float = 5.0  # Mirrors MAX_DISPENSE_ERROR_PERMILLE = 50 (5.0%)
    max_liquid_thermal_dev_c: float = 8.0
    max_solid_thermal_dev_c: float = 18.0
    max_liquid_queue_stall_s: float = 14_400.0  # 4.0 h colloidal seed aging threshold
    max_solid_transfer_stall_s: float = 1_800.0  # 30 min open-air halide/oxide transfer stall
    max_ambient_drift_zscore: float = 3.0
    max_uv_baseline_shift_au: float = 0.22
    max_xrd_zero_shift_deg: float = 0.25
    ref_ambient_temp_c: float = 25.0
    ref_ambient_temp_std_c: float = 2.0
    ref_ambient_humidity_pct: float = 55.0
    ref_ambient_humidity_std_pct: float = 12.0


@dataclass(frozen=True)
class OperationalDeviations:
    """Normalized physical execution residuals computed per autonomous synthesis step."""

    dosing_error_pct: float
    dispense_error_permille: int
    missing_reagent_dispense: bool
    thermal_overshoot_c: float
    queue_stall_s: float
    ambient_drift_zscore: float
    spectrometer_baseline_shift: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def quantify_operational_deviations(
    record: SynthesisExecutionRecord,
    thresholds: AttributionThresholds | None = None,
) -> OperationalDeviations:
    """Compute normalized physical execution deviations (`Stage 2`) for a synthesis record."""
    thr = thresholds or AttributionThresholds()
    max_rel_err_pct = 0.0
    missing_dispense = False

    all_keys = sorted(set(record.target_doses.keys()) | set(record.actual_doses.keys()))
    if not all_keys:
        missing_dispense = True
    for k in all_keys:
        tgt = float(record.target_doses.get(k, 0.0))
        act = float(record.actual_doses.get(k, 0.0))
        if tgt > 0.0 and act <= 0.0:
            missing_dispense = True
            max_rel_err_pct = max(max_rel_err_pct, 100.0)
        elif tgt > 0.0:
            rel_pct = 100.0 * abs(act - tgt) / tgt
            max_rel_err_pct = max(max_rel_err_pct, rel_pct)
        elif act > 0.0:
            max_rel_err_pct = max(max_rel_err_pct, 100.0)

    disp_permille = min(1000, max(0, int(round(10.0 * max_rel_err_pct))))
    thermal_overshoot = float(record.thermal_actual_c - record.thermal_setpoint_c)

    z_temp = abs(record.ambient_temp_c - thr.ref_ambient_temp_c) / max(thr.ref_ambient_temp_std_c, 0.5)
    z_hum = abs(record.ambient_humidity_pct - thr.ref_ambient_humidity_pct) / max(
        thr.ref_ambient_humidity_std_pct, 1.0
    )
    ambient_z = max(z_temp, z_hum)

    return OperationalDeviations(
        dosing_error_pct=round(max_rel_err_pct, 4),
        dispense_error_permille=disp_permille,
        missing_reagent_dispense=missing_dispense,
        thermal_overshoot_c=round(thermal_overshoot, 3),
        queue_stall_s=round(max(0.0, float(record.queue_wait_s)), 2),
        ambient_drift_zscore=round(ambient_z, 4),
        spectrometer_baseline_shift=round(float(record.spectral.spectrometer_baseline_shift), 4),
    )


# ---------------------------------------------------------------------------
# Stage 3: Joint Execution-to-Spectrum Causal Blame Attribution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SynthesisBlamePacket:
    """Verifiable `lab-attrib` blame packet joining execution deviations & spectral residuals."""

    sample_id: str
    dataset_id: str
    domain: str
    primary_hypothesis: str
    hypothesis_scores: dict[str, float]
    operational_deviations: OperationalDeviations
    spectral_diagnostics: SpectralResidualSummary
    telemetry: AssayTelemetry
    attribution_report: AttributionReport
    orthogonal_routing: OrthogonalRoutingDecision | None
    spdx_license: str
    citation_doi: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "lab-attrib-synthesis-blame-packet/v1",
            "sample_id": self.sample_id,
            "dataset_id": self.dataset_id,
            "domain": self.domain,
            "primary_hypothesis": self.primary_hypothesis,
            "hypothesis_scores": {k: round(v, 4) for k, v in self.hypothesis_scores.items()},
            "operational_deviations": self.operational_deviations.to_dict(),
            "spectral_diagnostics": self.spectral_diagnostics.to_dict(),
            "telemetry": self.telemetry.to_dict(),
            "attribution": self.attribution_report.to_dict(),
            "orthogonal_routing": (
                self.orthogonal_routing.to_dict() if self.orthogonal_routing is not None else None
            ),
            "spdx_license": self.spdx_license,
            "citation_doi": self.citation_doi,
        }


def attribute_synthesis_run(
    record: SynthesisExecutionRecord,
    *,
    thresholds: AttributionThresholds | None = None,
) -> SynthesisBlamePacket:
    """Jointly attribute execution deviations + spectral anomalies into a verifiable blame packet."""
    thr = thresholds or AttributionThresholds()
    dev = quantify_operational_deviations(record, thr)
    spec = record.spectral

    is_solid = record.domain == "solid_state_ceramic"
    max_therm = thr.max_solid_thermal_dev_c if is_solid else thr.max_liquid_thermal_dev_c
    max_stall = thr.max_solid_transfer_stall_s if is_solid else thr.max_liquid_queue_stall_s
    max_bl_shift = thr.max_xrd_zero_shift_deg if is_solid else thr.max_uv_baseline_shift_au

    dosing_violated = (
        dev.dispense_error_permille > MAX_DISPENSE_ERROR_PERMILLE or dev.missing_reagent_dispense
    )
    thermal_violated = abs(dev.thermal_overshoot_c) > max_therm
    transfer_violated = record.moisture_or_aging_sensitive and (
        dev.queue_stall_s > max_stall or dev.ambient_drift_zscore > thr.max_ambient_drift_zscore
    )
    detector_ok = (not spec.detector_saturated_or_corrupt) and (
        dev.spectrometer_baseline_shift <= max_bl_shift
    )

    telemetry = AssayTelemetry(
        dispense_error_permille=dev.dispense_error_permille,
        aspiration_clean=(not dev.missing_reagent_dispense),
        incubation_window_clean=(not thermal_violated),
        seal_intact=(not transfer_violated),
        positive_control_passed=True,
        blank_uncontaminated=True,
        detector_calibrated=detector_ok,
        precursor_overlap_permille=spec.precursor_overlap_permille,
        spectral_residual_permille=spec.spectral_residual_permille,
        snr_tenths=spec.snr_tenths,
        target_signal_present=spec.target_signal_present,
        fit_method=spec.fit_method,
    )
    report = diagnose_assay(telemetry)

    routing: OrthogonalRoutingDecision | None = None
    if report.outcome is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION:
        routing = route_orthogonal_assay(
            telemetry,
            prior_hit_prob=0.35,
            available_volume_ul=5.0 if is_solid else 50.0,
            sample_phase="solid" if is_solid else "solution",
            discovery_value_usd=750.0,
            centrosymmetric_crystal=bool(record.metadata.get("centrosymmetric_crystal", False)),
        )

    # Normalized causal blame scores across the 5 failure hypotheses
    rwp_cap = float(max_residual_for_fit_method(spec.fit_method))
    s_dosing = min(4.0, dev.dosing_error_pct / max(thr.max_dosing_error_pct, 1e-6)) + (
        1.5 if dev.missing_reagent_dispense else 0.0
    )
    s_thermal = min(4.0, abs(dev.thermal_overshoot_c) / max(max_therm, 1e-6))
    stall_ratio = dev.queue_stall_s / max(max_stall, 1.0)
    amb_ratio = dev.ambient_drift_zscore / max(thr.max_ambient_drift_zscore, 1.0)
    spectral_aging_boost = (
        0.45 * (spec.aggregation_or_ghost_permille / 200.0) if stall_ratio > 0.6 else 0.0
    )
    s_transfer = min(
        4.0,
        (max(stall_ratio, amb_ratio) if record.moisture_or_aging_sensitive else 0.25 * stall_ratio)
        + spectral_aging_boost,
    )
    s_inst = max(
        dev.spectrometer_baseline_shift / max(max_bl_shift, 1e-6),
        float(spec.precursor_overlap_permille) / float(MAX_PRECURSOR_OVERLAP_PERMILLE),
        float(spec.spectral_residual_permille) / rwp_cap,
        float(MIN_RESOLVABLE_SNR_TENTHS) / float(max(spec.snr_tenths, 1)),
        2.0 if spec.detector_saturated_or_corrupt else 0.0,
    )
    s_inst = min(4.0, s_inst)

    if report.outcome is AttributionOutcome.CERTIFIED_NEGATIVE:
        s_chem = 2.5
    elif not spec.target_signal_present and report.execution_clean:
        s_chem = 1.2
    else:
        s_chem = 0.08

    raw_scores = {
        "dosing_fault": s_dosing,
        "thermal_fault": s_thermal,
        "transfer_delay_oxidation": s_transfer,
        "instrument_artifact": s_inst,
        "intrinsic_chemistry_infeasible": s_chem,
    }
    tot = sum(raw_scores.values()) or 1.0
    norm_scores = {k: v / tot for k, v in raw_scores.items()}

    # Primary causal hypothesis strictly aligned with LabAttribLean 4-way gate
    if report.outcome is AttributionOutcome.EXECUTION_ARTIFACT:
        exec_candidates: list[tuple[float, str]] = []
        if dosing_violated:
            exec_candidates.append((s_dosing, "dosing_fault"))
        if thermal_violated:
            exec_candidates.append((s_thermal, "thermal_fault"))
        if transfer_violated:
            exec_candidates.append((s_transfer, "transfer_delay_oxidation"))
        primary_hyp = (
            max(exec_candidates, key=lambda item: item[0])[1]
            if exec_candidates
            else "dosing_fault"
        )
    elif report.outcome is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION:
        primary_hyp = "instrument_artifact"
    elif report.outcome is AttributionOutcome.CERTIFIED_NEGATIVE:
        primary_hyp = "intrinsic_chemistry_infeasible"
    else:
        primary_hyp = "nominal_certified_positive"

    return SynthesisBlamePacket(
        sample_id=record.sample_id,
        dataset_id=record.dataset_id,
        domain=record.domain,
        primary_hypothesis=primary_hyp,
        hypothesis_scores=norm_scores,
        operational_deviations=dev,
        spectral_diagnostics=spec,
        telemetry=telemetry,
        attribution_report=report,
        orthogonal_routing=routing,
        spdx_license=record.spdx_license,
        citation_doi=record.citation_doi,
    )


# ---------------------------------------------------------------------------
# Bundled CC-BY-4.0 AuNP Records + Canonical A-Lab Synthesis Fixtures
# ---------------------------------------------------------------------------


def load_bundled_aunp_synthesis_records(
    csv_path: str | os.PathLike[str] | None = None,
) -> list[SynthesisExecutionRecord]:
    """Load extracted `CC-BY-4.0` `10.5281/zenodo.17786205` KIST AuNP synthesis records."""
    path = Path(csv_path) if csv_path is not None else BUNDLED_AUNP_ATTRIB_CSV
    if not path.is_file():
        raise FileNotFoundError(f"Bundled AuNP synthesis CSV not found: {path}")

    lines = [
        ln
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    records: list[SynthesisExecutionRecord] = []
    for row in reader:
        doses = {
            "gold": float(row["gold_uL"]),
            "AgNO3": float(row["AgNO3_uL"]),
            "HCl": float(row["HCl_uL"]),
            "AscorbicAcid": float(row["AscorbicAcid_uL"]),
            "goldSeed": float(row["goldSeed_uL"]),
        }
        agg_permille = int(row["aggregation_shoulder_permille"])
        rwp_permille = int(row["spectral_residual_permille"])
        snr_tenths = int(row["snr_tenths"])
        pk_abs = float(row["plasmon_peak_abs"])
        lmax = float(row["plasmon_lambda_max_nm"])
        fwhm = float(row["plasmon_fwhm_nm"])
        bl_shift = float(row["spectrometer_baseline_shift"])
        det_corrupt = row["detector_corrupt"].strip().lower() == "true"
        plasmon_ok = row["plasmon_detected"].strip().lower() == "true"

        spec = SpectralResidualSummary(
            modality="UV-Vis",
            target_signal_present=plasmon_ok,
            primary_metric_value=pk_abs,
            peak_position=lmax,
            peak_fwhm=fwhm,
            precursor_overlap_permille=agg_permille,
            spectral_residual_permille=rwp_permille,
            snr_tenths=snr_tenths,
            spectrometer_baseline_shift=bl_shift,
            aggregation_or_ghost_permille=agg_permille,
            detector_saturated_or_corrupt=det_corrupt,
            fit_method=SpectralFitMethod.RIETVELD,
        )
        records.append(
            SynthesisExecutionRecord(
                sample_id=str(row["sample_id"]),
                dataset_id="aunp_autonomous_17786205",
                domain="liquid_nanoparticle",
                timestamp=str(row["timestamp"]),
                target_doses=dict(doses),
                actual_doses=dict(doses),
                thermal_setpoint_c=float(row["heat_setpoint_c"]),
                thermal_actual_c=float(row["stirrer_actual_c"]),
                queue_wait_s=float(row["queue_wait_s"]),
                turnaround_s=float(row["turnaround_s"]),
                ambient_temp_c=float(row["ambient_temp_c"]),
                ambient_humidity_pct=float(row["ambient_humidity_pct"]),
                moisture_or_aging_sensitive=True,
                spectral=spec,
                spdx_license="CC-BY-4.0",
                citation_doi="10.5281/zenodo.17786205",
                metadata={
                    "source_split": str(row["source_split"]),
                    "source_file": str(row["source_file"]),
                },
            )
        )
    return records


def build_alab_reference_synthesis_fixtures() -> list[SynthesisExecutionRecord]:
    """Build deterministic `A-Lab` / `alabos` solid-state synthesis + real reference XRD fixtures.

    Covers all 5 causal failure modes plus a clean solid-state perovskite hit using `lab-attrib`'s
    curated COD/RRUFF Bragg reference phases (`LiCl`, `MgCl2`, `Li2MgCl4`, `BaCO3`, `TiO2`, `BaTiO3`,
    `ZrO2`, `Y2O3`).
    """
    grid = [10.0 + 0.25 * i for i in range(241)]
    licl = render_reference_xrd_spectrum("LiCl_rocksalt", grid, fwhm_deg=0.65)
    mgcl2 = render_reference_xrd_spectrum("MgCl2_chloromagnesite", grid, fwhm_deg=0.65)
    baco3 = render_reference_xrd_spectrum("BaCO3_witherite", grid, fwhm_deg=0.55)
    tio2 = render_reference_xrd_spectrum("TiO2_anatase", grid, fwhm_deg=0.55)
    batio3 = render_reference_xrd_spectrum("BaTiO3_tetragonal", grid, fwhm_deg=0.55)
    zro2_cub = render_reference_xrd_spectrum("ZrO2_cubic", grid, fwhm_deg=0.65)
    y2o3 = render_reference_xrd_spectrum("Y2O3_bixbyite", grid, fwhm_deg=0.65)

    raw_cases: list[dict[str, Any]] = [
        # 1. Dosing fault: robotic powder feeder clogged on TiO2 (-24% mass shortfall)
        {
            "sample_id": "ALAB-SYNTH-DOSING-001",
            "composition": "BaTiO3",
            "powder_dosing": {
                "target_masses_mg": {"BaCO3": 394.7, "TiO2": 159.7},
                "actual_masses_mg": {"BaCO3": 396.1, "TiO2": 121.4},
            },
            "furnace": {"setpoint_temp_c": 1100.0, "actual_peak_temp_c": 1102.0},
            "transfer": {"queue_or_air_exposure_s": 60.0, "moisture_or_oxidation_sensitive": False},
            "xrd": {
                "two_theta_deg": grid,
                "observed_intensities": [0.85 * baco3[i] + 0.12 * batio3[i] for i in range(len(grid))],
                "precursor_phase_ids": ["BaCO3_witherite", "TiO2_anatase"],
                "target_phase_id": "BaTiO3_tetragonal",
            },
        },
        # 2. Thermal fault: box furnace thermocouple overshoot (+42 C -> volatilization/decomposition)
        {
            "sample_id": "ALAB-SYNTH-THERMAL-002",
            "composition": "Li2MgCl4",
            "powder_dosing": {
                "target_masses_mg": {"LiCl": 169.6, "MgCl2": 190.4},
                "actual_masses_mg": {"LiCl": 168.9, "MgCl2": 191.1},
            },
            "furnace": {"setpoint_temp_c": 550.0, "actual_peak_temp_c": 592.0},
            "transfer": {"queue_or_air_exposure_s": 50.0, "moisture_or_oxidation_sensitive": True},
            "xrd": {
                "two_theta_deg": grid,
                "observed_intensities": [0.75 * mgcl2[i] + 0.15 * licl[i] for i in range(len(grid))],
                "precursor_phase_ids": ["LiCl_rocksalt", "MgCl2_chloromagnesite"],
                "target_phase_id": "Li2MgCl4_spinel",
            },
        },
        # 3. Transfer delay oxidation/hydration: 55-minute open-air queue stall on hygroscopic halide
        {
            "sample_id": "ALAB-SYNTH-TRANSFER-003",
            "composition": "Li2MgCl4",
            "powder_dosing": {
                "target_masses_mg": {"LiCl": 169.6, "MgCl2": 190.4},
                "actual_masses_mg": {"LiCl": 170.2, "MgCl2": 189.8},
            },
            "furnace": {"setpoint_temp_c": 550.0, "actual_peak_temp_c": 551.5},
            "transfer": {"queue_or_air_exposure_s": 3300.0, "moisture_or_oxidation_sensitive": True},
            "environment": {"ambient_temp_c": 24.5, "ambient_humidity_pct": 68.0},
            "xrd": {
                "weight_fractions_of_each_phases": {"MgCl2": 0.62, "LiCl": 0.38},
                "Rwp (%)": "16.4%",
                "extra_peaks": [{"two_theta": 21.4, "relative_intensity": 0.42}, {"two_theta": 32.8, "relative_intensity": 0.35}],
            },
        },
        # 4. Instrument / ghost-peak artifact: clean execution, cubic ZrO2 shadows tetragonal ZrO2
        {
            "sample_id": "ALAB-SYNTH-GHOST-004",
            "composition": "ZrO2_tetragonal",
            "powder_dosing": {
                "target_masses_mg": {"ZrO2_cubic": 300.0, "Y2O3": 24.0},
                "actual_masses_mg": {"ZrO2_cubic": 299.1, "Y2O3": 24.2},
            },
            "furnace": {"setpoint_temp_c": 1050.0, "actual_peak_temp_c": 1051.0},
            "transfer": {"queue_or_air_exposure_s": 40.0, "moisture_or_oxidation_sensitive": False},
            "xrd": {
                "two_theta_deg": grid,
                "observed_intensities": [1.05 * zro2_cub[i] + 0.18 * y2o3[i] for i in range(len(grid))],
                "precursor_phase_ids": ["ZrO2_cubic", "Y2O3_bixbyite"],
                "target_phase_id": "ZrO2_tetragonal",
            },
        },
        # 5. Intrinsic chemistry infeasible: clean dosing/heating/transfer + clean non-overlapping XRD -> CERTIFIED_NEGATIVE
        {
            "sample_id": "ALAB-SYNTH-INFEASIBLE-005",
            "composition": "BaTiO3_lowT_600C",
            "powder_dosing": {
                "target_masses_mg": {"BaCO3": 394.7, "TiO2": 159.7},
                "actual_masses_mg": {"BaCO3": 395.2, "TiO2": 159.4},
            },
            "furnace": {"setpoint_temp_c": 600.0, "actual_peak_temp_c": 601.2},
            "transfer": {"queue_or_air_exposure_s": 45.0, "moisture_or_oxidation_sensitive": False},
            "xrd": {
                "two_theta_deg": grid,
                "observed_intensities": [0.80 * baco3[i] + 0.75 * tio2[i] for i in range(len(grid))],
                "precursor_phase_ids": ["BaCO3_witherite", "TiO2_anatase"],
                "target_phase_id": "BaTiO3_tetragonal",
            },
        },
        # 6. Clean certified solid-state hit: BaCO3 + TiO2 -> BaTiO3 @ 1100 C -> CERTIFIED_POSITIVE
        {
            "sample_id": "ALAB-SYNTH-HIT-006",
            "composition": "BaTiO3_1100C",
            "powder_dosing": {
                "target_masses_mg": {"BaCO3": 394.7, "TiO2": 159.7},
                "actual_masses_mg": {"BaCO3": 394.1, "TiO2": 160.1},
            },
            "furnace": {"setpoint_temp_c": 1100.0, "actual_peak_temp_c": 1101.5},
            "transfer": {"queue_or_air_exposure_s": 45.0, "moisture_or_oxidation_sensitive": False},
            "xrd": {
                "two_theta_deg": grid,
                "observed_intensities": [0.03 * baco3[i] + 0.02 * tio2[i] + 1.15 * batio3[i] for i in range(len(grid))],
                "precursor_phase_ids": ["BaCO3_witherite", "TiO2_anatase"],
                "target_phase_id": "BaTiO3_tetragonal",
            },
        },
    ]
    return [parse_alab_synthesis_record(item, two_theta_grid=grid) for item in raw_cases]


def run_synthesis_attribution_pipeline(
    records: Sequence[SynthesisExecutionRecord],
    *,
    thresholds: AttributionThresholds | None = None,
) -> dict[str, Any]:
    """Run Stage 2 + Stage 3 attribution across synthesis records & commit certified runs to ledger."""
    ledger = CertifiedLedger()
    packets: list[SynthesisBlamePacket] = []
    hypothesis_counts: dict[str, int] = {h: 0 for h in ALL_ATTRIBUTION_HYPOTHESES}
    outcome_counts: dict[str, int] = {o.value: 0 for o in AttributionOutcome}

    for rec in records:
        pkt = attribute_synthesis_run(rec, thresholds=thresholds)
        packets.append(pkt)
        hypothesis_counts[pkt.primary_hypothesis] = hypothesis_counts.get(pkt.primary_hypothesis, 0) + 1
        outcome_counts[pkt.attribution_report.outcome.value] += 1

        if pkt.attribution_report.admit_to_memory:
            cand_feats = {
                f"dose_{k}": float(v) for k, v in sorted(rec.actual_doses.items())
            }
            cand_feats["thermal_setpoint_c"] = float(rec.thermal_setpoint_c)
            ledger.append(
                sample_id=rec.sample_id,
                candidate_features=cand_feats,
                measured_value=float(rec.spectral.primary_metric_value),
                telemetry=pkt.telemetry,
            )

    chain_ok, chain_err = ledger.verify_chain()
    if not chain_ok:
        raise RuntimeError(f"CertifiedLedger verification failed: {chain_err}")

    return {
        "schema_version": "lab-attrib-synthesis-pipeline-summary/v1",
        "n_records": len(records),
        "hypothesis_counts": hypothesis_counts,
        "outcome_counts": outcome_counts,
        "certified_ledger": {
            "n_admitted": len(ledger),
            "n_quarantined": len(records) - len(ledger),
            "chain_valid": chain_ok,
            "head_hash": ledger.head_hash,
            "merkle_root": ledger.merkle_root(),
        },
        "packets": [p.to_dict() for p in packets],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lab_attrib.synthesis_log_pipeline",
        description="Autonomous Synthesis Execution + Spectral Residual Attribution Pipeline (Pipeline 7).",
    )
    parser.add_argument(
        "--dataset",
        choices=("all", "aunp_autonomous_17786205", "alab_solid_state_synthesis"),
        default="all",
        help="Synthesis execution log family to attribute (default: all).",
    )
    parser.add_argument("--list-datasets", action="store_true", help="List registered synthesis log datasets.")
    parser.add_argument("--include-packets", action="store_true", help="Include full per-run blame packets in JSON.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output to stdout.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.list_datasets:
        payload = list(SYNTHESIS_LOG_DATASETS.values())
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            for item in payload:
                print(
                    f"{item['dataset_id']:<30} {item['spdx_license']:<10} "
                    f"records={item['n_records']:<5} doi={item['doi']}"
                )
        return 0

    suites: dict[str, Any] = {}
    if args.dataset in ("all", "aunp_autonomous_17786205"):
        aunp_recs = load_bundled_aunp_synthesis_records()
        aunp_res = run_synthesis_attribution_pipeline(aunp_recs)
        if not args.include_packets:
            aunp_res = {k: v for k, v in aunp_res.items() if k != "packets"}
        suites["aunp_autonomous_17786205"] = aunp_res

    if args.dataset in ("all", "alab_solid_state_synthesis"):
        alab_recs = build_alab_reference_synthesis_fixtures()
        alab_res = run_synthesis_attribution_pipeline(alab_recs)
        if not args.include_packets:
            alab_res = {k: v for k, v in alab_res.items() if k != "packets"}
        suites["alab_solid_state_synthesis"] = alab_res

    if args.json:
        print(json.dumps(suites, indent=2))
    else:
        for ds_id, res in suites.items():
            led = res["certified_ledger"]
            print(
                f"[{ds_id}] runs={res['n_records']} | admitted={led['n_admitted']} "
                f"quarantined={led['n_quarantined']} | chain_valid={led['chain_valid']}"
            )
            print(f"  outcomes  : {res['outcome_counts']}")
            print(f"  hypotheses: {res['hypothesis_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
