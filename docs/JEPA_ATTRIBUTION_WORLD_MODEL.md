# Joint Execution-Spectrum JEPA & Counterfactual Step-Intervention World Model (`AttribJEPA`)

## Overview

`src/lab_attrib/world_model_jepa.py` implements **`AttribJEPA`**, a Joint-Embedding Predictive Architecture and counterfactual step-intervention blame world model evaluated on autonomous gold nanoparticle synthesis execution logs (`src/lab_attrib/resources/aunp_synthesis_attribution.csv`, KIST_CSRC, DOI `10.5281/zenodo.17786205`, `CC-BY-4.0`) and multi-modal spectral characterization traces (`UV-Vis`, `PXRD`, `LC-MS`, `Raman`).

When an autonomous synthesis campaign returns a missing or anomalous primary spectral peak, static classifiers often conflate recoverable **robotic execution artifacts** (e.g., pump dosing shortfalls, hotplate thermal deficits, or prolonged queue-wait colloidal seed aging) with **intrinsic chemical negatives** (infeasible precursor stoichiometry). `AttribJEPA` resolves this identifiability bottleneck via latent counterfactual step replacement audited against Dual Null Controls.

## Architecture & Counterfactual Blame Calculus

1. **Train-Only Scaling & Dual `Rank + Value` + `Campaign Batch Metatoken` Encoders**:
   - Recipe, execution-action, and spectral feature scalers (`rec_mu`, `act_mu`, `spec_mu`) are fitted exclusively on training campaign cohorts (`split_ids == 0`).
   - Online recipe and spectrum encoders combine standardized continuous magnitudes with normalized within-sample feature ranks (`compute_within_sample_ranks_np`) and a training-only `Campaign/Instrument Batch Metatoken` that is zeroed at inference (`inference_zero_metatoken=True`) to strip spectrometer baseline drift across campaigns.
   - Pre-normalized latents are regularized via **SIGReg** (Sliced-Wasserstein Isotropic Gaussian matching) and **VICReg** (variance + off-diagonal covariance penalties) alongside a momentum EMA target spectrum encoder (`ema_tau = 0.96`).
2. **Counterfactual Step Replacement ($a_k \to a_k^{\text{nominal}}$) & Dual Null Controls**:
   - Given precursor recipe embedding $z_{\text{recipe}}$ and observed execution telemetry $a = (a_{\text{dosing}}, a_{\text{thermal}}, a_{\text{queue\_transfer}}, a_{\text{detector}}, a_{\text{inert\_ambient}})$, `AttribJEPA` replaces each physical step $k$ one at a time with its nominal execution vector $a_k^{\text{nominal}}$ and measures the latent **Sliced-$W_2$ shift** between $\mathcal{P}(\hat{z}_{\text{spec}}(z_{\text{recipe}}, a))$ and $\mathcal{P}(\hat{z}_{\text{spec}}(z_{\text{recipe}}, (a_{-k}, a_k^{\text{nominal}})))$.
   - Every counterfactual shift is compared against **Dual Null Controls**:
     1. **Inert-Step Null Control** ($a_{\text{inert\_ambient}} \to a_{\text{inert\_ambient}}^{\text{nominal}}$).
     2. **Random-Permutation Null Control** (random label permutation across pooled factual and counterfactual latent particle clouds).
   - **Causal Verdict Disentanglement**:
     - `EXECUTION_ARTIFACT` (with localized `dominant_fault_step`): missing target signal where counterfactual step repair yields $\text{SNR}_k = \frac{W_2^{(k)}}{\max(W_2^{\text{inert}}, W_2^{\text{perm}})} \ge \tau_{\text{snr}}$ and shifts predicted spectral embeddings toward the positive manifold (`RETRY_ROBOT`).
     - `TRUE_CHEMICAL_NEGATIVE`: missing target signal where all counterfactual step repairs remain below the positive-shift / Dual-Null threshold (e.g., `gold_uL >= 900 uL` stoichiometric over-oxidation in `aunp_synthesis_attribution.csv`).
     - `AMBIGUOUS_CHARACTERIZATION`: elevated precursor Bragg ghost-peak overlap, plasmonic aggregation shoulder, or out-of-trust split-conformal residual ($\|\hat{z}_{\text{spec}} - z_{\text{obs}}\|_2 > \hat{q}_{1-\alpha}$).
     - `CERTIFIED_POSITIVE`: clean execution and identifiable primary spectral target within conformal trust radius.
3. **Diagnostic Disambiguation Intent-to-Orthogonal-Assay-Action (`LC-MS` / `PXRD` / `Raman`)**:
   - On `AMBIGUOUS_CHARACTERIZATION`, `plan_orthogonal_assay_action()` compiles a `DiagnosticDisambiguationIntent` into a secondary analytical routing action (`LC-MS`, `PXRD`, or `Raman`) subject to hard physical feasibility gates (sample volume $\mu\text{L}$, solid vs. solution state, fluorescence, centrosymmetric selection rules, analyte ionizability, and budget cap) while maximizing counterfactual post-assay Net-EVOI over Dual Null Controls.

## Honest Sci-ML LOAO Benchmark Results

`evaluate_attrib_jepa_loao()` evaluates all `119` bundled KIST_CSRC autonomous gold nanoparticle synthesis logs (`src/lab_attrib/resources/aunp_synthesis_attribution.csv`) together with multi-modal `PXRD` / `LC-MS` / `Raman` step-intervention cohorts under strict Leave-One-Campaign-Group-Out (`LOAO`) splitting (`test_group_id=4`, `calib_group_id=3`, `fit-only-on-train` normalization):

| Arm (`seed=42`, Held-Out Cohort `4`) | Verdict Acc | Artifact vs. True Neg Acc | Fault-Step Localization | Orthogonal Assay Routing Acc | Effective Rank | Mean Artifact CF SNR |
|---|---:|---:|---:|---:|---:|---:|
| `dumb_majority` | `0.2903` | `0.0000` | `0.0000` | `0.2500` | `1.000` | `1.0000` |
| `classical_ridge_attribution` | `1.0000` | `1.0000` | `1.0000` | `0.2500` | `17.380` | `1.4000` |
| **`attrib_jepa_counterfactual_router`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.8125`** | **`12.376`** | **`5.3672`** |

