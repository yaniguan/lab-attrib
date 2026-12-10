# Formal Unknown Crystal Phase Discovery & Analytical Bravais Ratio Indexer

> **Module**: `src/lab_attrib/formal_phase_discovery.py` (`python -m lab_attrib.formal_phase_discovery`)  
> **Lean 4.36.0 Proofs**: Section 7 of `lean/LabAttribLean.lean` (**40 total theorems**, `0 sorry`, `no custom axioms`, `0 warnings`)  
> **Benchmark**: `benchmarks/unknown_phase_discovery_bench.py` (**`302.87x` wall-clock speedup**, **`100.0%` Bravais & lattice recovery** on a `50,000`-phase catalog)

---

## 1. Motivation & Failure Modes Resolved

Autonomous solid-state and solution synthesis campaigns (`A-Lab`, self-driving powder XRD platforms) confront two coupled bottlenecks when searching for genuinely novel inorganic polymorphs against large crystallography catalogs (`COD` `530,000` phases, `ICSD`, `MP-20`):

1. **Unpruned Catalog Deconvolution Collapse**: Fitting non-negative least squares (`NNLS`) directly over `50,000–520,000` multi-element reference phases wastes orders of magnitude in compute and admits chemically impossible phases containing elements never dosed into the reactor, cannibalizing novel Bragg peaks (`8.3%` unpruned baseline Bravais recovery).
2. **Execution & Shift Artifact Hallucination**: Robotic dosing/cavitation faults (`!executionClean`) or rigid sample-displacement $2\theta$ shifts (`instrument_shift`) create large raw profile residuals that naive residual thresholds misclassify as "novel crystal phases".

---

## 2. Three-Stage Proof-Carrying Architecture

```mermaid
flowchart LR
    A["Observed Powder XRD + AssayTelemetry + Dosed Precursors"] --> B["Stage 0: Execution & Detector Blame Gate"]
    B -->|"!executionClean"| X1["EXECUTION_FAULT_BLOCKED"]
    B -->|"Clean QC"| C["Stage 1: 64-Bit Elemental Bitmask Hull Filter (< 50 us)"]
    C -->|"99.9%+ Pruned (0 False Negatives)"| D["Stage 2: Hanawalt Screen + Active-Set NNLS + Shift Guard"]
    D -->|"Rigid 2-theta Shift"| X2["INSTRUMENT_ARTIFACT_BLOCKED"]
    D -->|"Residual <= Threshold"| X3["EXPLAINED_BY_KNOWN_CATALOG"]
    D -->|"Unexplained Bragg Peaks > Threshold"| E["Stage 3: Analytical sin^2(theta) Ratio & 2x2 Determinant Indexer + Try-Again@5"]
    E --> F["NOVEL_PHASE_CERTIFIED + Indexed (Bravais, Space Group, a, c, hkl)"]
```

### Stage 1: 64-Bit Elemental Bitmask Hull Filter (`< 20 us` for `100,000+` Phases)
- Encodes each phase and the union of dosed precursors + reactive atmosphere into both a 64-lane hardware integer bitmask (`elem_mask_u64`) and an arbitrary-width 118-element IUPAC bitmask (`elem_mask_nat`).
- Any catalog phase with `(phase_mask & ~precursor_mask) != 0` contains at least one element with zero input moles. By **`LabAttribLean.elemental_hull_soundness`**, **`elemental_hull_64_soundness`**, and **`hull_pruning_zero_false_negatives`**, its stoichiometric weight in any mass-conserving product mixture is identically `w_p = 0`.
- Enumerating non-zero submasks `sub = (sub - 1) & precursor_mask` (`2^k - 1 = 15` lookups for quaternary systems) prunes `100,000` catalog entries down to the exact chemical subsystem in **`~3–17 us`** in both NumPy and pure-Python stdlib modes.

### Stage 2: Hanawalt Major-Peak Screen, Active-Set NNLS Stripping & Shift Guard
- **Execution Fault Quarantine**: Mirrors `LabAttribLean.execution_fault_never_certifies_novel_phase` — any run violating `execution_clean(telemetry)` is immediately quarantined as `EXECUTION_FAULT_BLOCKED`.
- **Hanawalt Non-Negative Upper-Bound Screen + Active-Set NNLS**: Enforces $w_p \le \min_{k \in \mathrm{Major}(p)} (y_{\mathrm{obs}}(2\theta_k) + \epsilon) / I_{p,k}$ before active-set NNLS stripping so absent subsystem polymorphs sharing a single accidental peak cannot erode novel reflections.
- **Sample-Displacement Shift Guard (`instrument_shift`)**: Tests rigid zero-point shifts $\delta \in [-0.24^\circ, +0.24^\circ]$ whenever residual peaks lie near admissible catalog reflections; if rigid alignment drops the residual below `instrument_threshold_permille`, flags `INSTRUMENT_ARTIFACT_BLOCKED`. Otherwise, certifies `NOVEL_PHASE_CERTIFIED` (`LabAttribLean.unexplained_bragg_peaks_certify_novel_phase`).

### Stage 3: Analytical $\sin^2\theta_i / \sin^2\theta_j$ Ratio Indexer & `Try-Again@5` Refinement
- Extracts sub-bin residual Bragg peak centers via 3-point parabolic vertex interpolation and converts to reciprocal-lattice quadratic values $Q_i = 4\sin^2\theta_i / \lambda^2$.
- **Cubic Classes (`cubic_P`, `cubic_I`, `cubic_F`, `cubic_Fd-3m`)**: Seeds $1/a^2 = Q_1 / s_1$ analytically from allowed low-order $s = h^2 + k^2 + l^2$ integers while enforcing formal parity extinctions (`LabAttribLean.fcc_hkl_sum_parity`, `LabAttribLean.bcc_quadratic_form_even`) and Legendre's three-square obstruction $s \neq 7, 15, 23, 28$ (`LabAttribLean.forbidden_s7_never_cubic`).
- **Uniaxial Classes (`tetragonal_P`, `tetragonal_I`, `hexagonal_P`)**: Solves exact $2 \times 2$ Hesse–Lipson determinants $\Delta = M_1 l_2^2 - M_2 l_1^2$ over low-angle peak pairs to recover $(1/a^2, 1/c^2)$ in closed form, followed by weighted $2 \times 2$ least-squares refinement and `Try-Again@5` parsimony-regularized De Wolff $M_N$ ranking.

---

## 3. Lean 4.36.0 Formal Theorems (`lean/LabAttribLean.lean`, Section 7)

| Theorem | Formal Guarantee (`0 sorry`, `no custom axioms`) |
|---|---|
| `elemental_hull_soundness` | Any phase with `outsideElementalHull p.elemMask precursorMask = true` has exact weight `w p = 0` in every `MassConservingMixture` |
| `elemental_hull_64_soundness` | Hardware 64-bit `(phaseMask &&& (~~~precursorMask)) != 0` soundness via `BitVec 64` bit extraction |
| `hull_pruning_zero_false_negatives` | Every phase present with `0 < w p` in a mass-conserving mixture satisfies `admissibleInElementalHull = true` |
| `unexplained_bragg_peaks_certify_novel_phase` | Clean execution + clean detector/shift gates + residual above noise floor across all hull-admissible combinations certifies `NovelPhaseCertified` |
| `execution_fault_never_certifies_novel_phase` | `executionFault d.telemetry = true` unconditionally blocks `NovelPhaseCertified` |
| `fcc_hkl_sum_parity` | Allowed `faceCenteredF` reflections satisfy `(h + k + l) % 2 = h % 2` and `s % 4 = 0 \/ s % 8 = 3` |
| `bcc_quadratic_form_even` | Allowed `bodyCenteredI` reflections satisfy `(h^2 + k^2 + l^2) % 2 = 0` |
| `cubic_sum_of_three_squares_mod8_ne_7` | For all `h, k, l : Nat`, `(h^2 + k^2 + l^2) % 8 != 7` |
| `forbidden_s7_never_cubic` | For all `h, k, l : Nat`, `h^2 + k^2 + l^2` never equals `7`, `15`, `23`, or `28` |

---

## 4. Measured `50,000`-Phase Benchmark (`benchmarks/unknown_phase_discovery_bench.py`)

Evaluated across `12` novel ternary/quaternary crystal phases embedded in multi-phase precursor mixtures (`cubic_P`, `cubic_I`, `cubic_F`, `cubic_Fd-3m`, `tetragonal_P`, `tetragonal_I`, `hexagonal_P`) plus `2` fault-quarantine controls (`dosing_fault`, `instrument_shift`) against a `50,000`-phase multi-element catalog:

| Metric | Unpruned Full-Catalog NNLS + Grid Search | Formal 3-Stage Hull + Analytical `Try-Again@5` |
|---|---:|---:|
| Median Stage-1 Hull Filter Latency | N/A (unpruned) | **`10.40 us`** (`< 50 us` target) |
| Total Discovery & Indexing Wall Time (`12` cases) | `16,075.87 ms` | **`53.08 ms`** |
| **End-to-End Wall-Clock Speedup** | `1.0x` | **`302.87x`** (`>= 180x` target) |
| Bravais / Space-Group Class Recovery | `16.67%` | **`100.0%`** (`12/12`) |
| Unit-Cell Lattice Recovery (`< 0.5%` error) | `8.33%` | **`100.0%`** (`mean a err 0.0110%`, `c err 0.0132%`) |
| Execution & Shift Fault Quarantine (`2/2`) | Unchecked | **`100.0%` (`True`)** |

## 5. CLI Reproduction

```bash
# Run 100,000-phase novel spinel discovery demo (NumPy fastpath or pure stdlib)
python -m lab_attrib.formal_phase_discovery
python -m lab_attrib.formal_phase_discovery --pure-python --json

# Run 50,000-phase 12-case benchmark + fault quarantine audit
python benchmarks/unknown_phase_discovery_bench.py
```
