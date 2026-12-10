# Autonomous Synthesis Execution + Spectral Residual Attribution Pipeline

`src/lab_attrib/synthesis_log_pipeline.py` implements **Pipeline 7** of the Auto-Lab public lab-log suite using a **100% zero-dependency Python stdlib core**: joining execution-side robotic hardware telemetry (liquid/powder dosing, hotplate/furnace thermal profiles, queue/transfer stalls, ambient temperature/humidity) with characterization-side spectral residuals (UV-Vis plasmonic peak/broadening/baseline anomalies and powder XRD multiphase precursor ghost-peak / $R_{\mathrm{wp}}$ deconvolution).

## 1. Verified Public Autonomous Synthesis Log Families

| `dataset_id` | Public Source & DOI | SPDX License | Modality | Records | Bundled Asset / Integration |
|---|---|---|---|---:|---|
| `aunp_autonomous_17786205` | *Synthesis data of gold nanoparticle using autonomous lab* (`KIST_CSRC`, [`10.5281/zenodo.17786205`](https://doi.org/10.5281/zenodo.17786205)) | `CC-BY-4.0` | Robotic Liquid Synthesis + 2,048-ch UV-Vis | `119` (`69` AL + `50` eval) | `src/lab_attrib/resources/aunp_synthesis_attribution.csv` (`19.7 KB`) |
| `alab_solid_state_synthesis` | `A-Lab GPSS` & `alabos` Autonomous Solid-State Synthesis ([`10.5281/zenodo.19396297`](https://doi.org/10.5281/zenodo.19396297), [`CederGroupHub/alabos`](https://github.com/CederGroupHub/alabos)) | `CC-BY-4.0` / `MIT` | Powder Dosing + Furnace + Transfer + Powder XRD | `352` | `parse_alab_synthesis_record` -> `deconvolve_spectrum` -> `diagnose_assay` |

Raw `.zip` archives (`TrainSet_withAL.zip`, `eval_set.zip`) are fetched and SHA-256 verified on demand into gitignored `data/synthesis_logs/` via `scripts/fetch_synthesis_logs.py` and are never committed to Git.

## 2. Three-Stage Pipeline Architecture

### Stage 1: Autonomous Synthesis Execution Log Ingestor
- **Autonomous AuNP (`parse_aunp_execution_json`, `analyze_uv_vis_spectrum_stdlib`)**: Parses Doosan `M0609` arm transfers, `ZEUS`/`CavroCentris` syringe dispenses (`gold`, `AgNO3`, `HCl`, `AscorbicAcid`, `goldSeed`), `IKA_RET_0` heating/stirring setpoints, queue wait (`jobStartTime - jobSubmitTime` vs `jobWaitingTime(sec)`), ambient temperature/humidity, and 2,048-channel `UV_GetAbs` spectra (extracting $\lambda_{\max}$, peak absorbance, FWHM, baseline shift, and polydisperse NIR aggregation shoulder permille).
- **A-Lab / `alabos` Solid-State (`parse_alab_synthesis_record`)**: Parses precursor mass targets vs dispensed masses (`mg`), furnace peak vs setpoint temperatures (`°C`), open-air crucible transfer stalls (`s`), and post-synthesis XRD diffractograms (deconvolved via Lawson-Hanson `deconvolve_spectrum` or Rietveld phase fractions + `extra_peaks`).

### Stage 2: Operational Deviation Quantifier (`quantify_operational_deviations`)
Computes normalized physical execution residuals per synthesis run:
- `dosing_error_pct` (`dispense_error_permille`)
- `thermal_overshoot_c` (`actual_temp_c - setpoint_temp_c`)
- `queue_stall_s` (unscheduled queue or atmospheric transfer wait)
- `ambient_drift_zscore` (standardized temperature/humidity deviation)
- `spectrometer_baseline_shift` (optical baseline offset or XRD zero-point/background shift)

### Stage 3: Joint Execution-to-Spectrum Causal Blame Attribution (`attribute_synthesis_run`)
Maps operational deviations and spectral residuals onto `LabAttribLean`'s 4-way blame gate (`AssayTelemetry` -> `diagnose_assay`), attributing failures across:
1. `dosing_fault` (`EXECUTION_ARTIFACT` -> `RETRY_ROBOT`)
2. `thermal_fault` (`EXECUTION_ARTIFACT` -> `RETRY_ROBOT`)
3. `transfer_delay_oxidation` (`EXECUTION_ARTIFACT` -> `RETRY_ROBOT`, e.g., `10` KIST AuNP runs with `> 4 h` colloidal `goldSeed` queue aging and hygroscopic `Li2MgCl4` air-transfer stalls)
4. `instrument_artifact` (`AMBIGUOUS_CHARACTERIZATION` -> `RUN_ORTHOGONAL_ASSAY` + Bayesian EVOI routing across `TEM`, `Raman`, `LC-MS`, `1H-NMR`; flags `22` polydisperse shoulder/baseline runs on AuNP and `ZrO2` precursor ghost-peak shadowing)
5. `intrinsic_chemistry_infeasible` (`CERTIFIED_NEGATIVE` -> `COMMIT_CERTIFIED_NEGATIVE` with `LabAttribLean.certified_negative_sound`, admitting `28` verified non-nucleating AuNP recipes into `CertifiedLedger` alongside `59` `CERTIFIED_POSITIVE` hits)

## 3. CLI Usage

```bash
python -m lab_attrib.synthesis_log_pipeline --list-datasets
python -m lab_attrib.synthesis_log_pipeline
python -m lab_attrib.synthesis_log_pipeline --dataset aunp_autonomous_17786205 --json
python scripts/fetch_synthesis_logs.py --list
```
