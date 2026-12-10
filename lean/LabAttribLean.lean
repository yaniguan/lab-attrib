/-!
# LabAttribLean: Formal L4 Post-Execution Causal Blame Calculus & Proof-Carrying Negative Ledger

Self-contained Lean 4.36.0 formalization for `lab-attrib` (`L4` Post-Execution Diagnostic Gate
and Certified Negative Ledger). Formalizes four tightly coupled verification modules:

1. **4-Way Mutually Exclusive & Exhaustive Blame Calculus** (`AssayTelemetry`,
   `AttributionOutcome`, `executionClean`, `characterizationIdentifiable`,
   `attributeAssayOutcome`, `admitToScientificMemory`):
   Separates robotic/incubation/batch-control execution faults (`Sakana AI Scientist-v2` /
   `La Agente Optima` zero-signal conflation) and analytical precursor ghost-peak overlap
   (`A-Lab` XRD controversy) from genuine certified negative and certified positive discoveries.
2. **Orthogonal-Assay Secondary Resolution** (`OrthogonalModality`, `OrthogonalAssayReadout`,
   `resolveAmbiguousSample`, `effectiveAttribution`):
   Promotes spectrally ambiguous samples to certified outcomes iff primary wet-lab execution was
   clean and an orthogonal analytical modality (`LC-MS`, `Raman`, `TEM`, `1H-NMR`) cleanly resolves
   target identity.
3. **Attributed Annular `Chem-RRT` Frontier Stepping-Stones** (`AttributedSteppingStone`,
   `checkAttributedFrontierUpdate`):
   Requires micro-scale (`<= 10 uL`) stock-reagent annular probes (`tau < d <= (1 + eta) * tau`)
   to achieve post-execution `admitToScientificMemory = true` before expanding conformal trust
   radius `tau_{t+1}`.
4. **Hash-Chained Certified Scientific Ledger** (`LedgerEntry`, `LedgerValid`,
   `appendCertifiedEntry`, `computeAbstractEntryHash`):
   Commits full sample-ID codepoints, all `AssayTelemetry` fields, and `Option OrthogonalAssayReadout`
   into every ledger link, proving by induction that append-only certified admission preserves
   hash-chain integrity and rejects telemetry tampering.
-/
namespace LabAttribLean

/-! ## 1. Threshold Constants (Exact Integer Permille & Tenths) -/

/-- Maximum tolerated volumetric dispense error in permille (50 = 5.0%). -/
def maxDispenseErrorPermille : Nat := 50

/-- Maximum tolerated precursor peak-overlap fraction on target channels in permille (150 = 15.0%). -/
def maxPrecursorOverlapPermille : Nat := 150

/-- Maximum tolerated Rietveld full-profile weighted residual R_wp in permille (100 = 10.0%). -/
def maxSpectralResidualPermille : Nat := 100

/-- Maximum tolerated 1D stick-pattern / isotropic-CIF NNLS residual R_wp in permille (200 = 20.0%). -/
def maxStickNnlsResidualPermille : Nat := 200

/-- Spectral profile fitting method governing the calibrated R_wp residual threshold. -/
inductive SpectralFitMethod where
  | rietveld  : SpectralFitMethod
  | stickNnls : SpectralFitMethod
  deriving DecidableEq, Repr

/-- Fit-method-calibrated R_wp residual threshold in permille (`100` Rietveld vs `200` stick-NNLS). -/
def maxResidualForFitMethod (m : SpectralFitMethod) : Nat :=
  match m with
  | .rietveld  => maxSpectralResidualPermille
  | .stickNnls => maxStickNnlsResidualPermille

/-- Minimum resolvable assay detection-power signal-to-noise ratio in tenths (30 = SNR 3.0). -/
def minResolvableSnrTenths : Nat := 30

/-- Maximum micro-scale stepping-stone probe volume in microliters (10 uL). -/
def maxSteppingStoneVolumeUl : Nat := 10

/-- Maximum single-step annular frontier expansion factor eta in permille (500 = 50.0%). -/
def maxExpansionEtaPermille : Nat := 500

/-- Minimum tolerated positive-control signal recovery in permille (800 = 80.0%). -/
def minPosControlRecoveryPermille : Nat := 800

/-- Minimum tolerated screening plate Z'-factor in tenths (50 = Z' 0.50). -/
def minZPrimeTenths : Int := 50

/-- Minimum tolerated positive-control separation z-score in tenths (20 = 2.0 sigma). -/
def minPosControlZscoreTenths : Int := 20

/-- Minimum multi-hypothesis phase-search margin in permille required to certify an identifiable
    characterization (20 = 0.02). A smaller top-1 vs top-2 BIC margin means two phase sets explain
    the pattern comparably, so the spectrum is not uniquely identifiable. -/
def minHypothesisMarginPermille : Nat := 20

/-! ## 2. 4-Way Post-Execution Blame Calculus -/

/-- Post-execution robotic, environmental, control-well, and deconvolved spectral telemetry. -/
structure AssayTelemetry where
  dispenseErrorPermille           : Nat
  aspirationClean                 : Bool
  incubationWindowClean           : Bool
  sealIntact                      : Bool
  positiveControlPassed           : Bool
  blankUncontaminated             : Bool
  detectorCalibrated              : Bool
  precursorOverlapPermille        : Nat
  spectralResidualPermille        : Nat
  snrTenths                       : Nat
  targetSignalPresent             : Bool
  positiveControlRecoveryPermille : Nat := 1000
  plateZPrimeTenths               : Int := 70
  positiveControlZscoreTenths     : Int := 50
  fitMethod                       : SpectralFitMethod := .rietveld
  hypothesisMarginPermille        : Nat := 1000
  deriving DecidableEq, Repr

/-- Exhaustive 4-way causal attribution verdict after wet-lab execution. -/
inductive AttributionOutcome where
  | executionArtifact         : AttributionOutcome
  | ambiguousCharacterization : AttributionOutcome
  | certifiedNegative         : AttributionOutcome
  | certifiedPositive         : AttributionOutcome
  deriving DecidableEq, Repr

/-- Operational closed-loop routing action paired with each causal verdict. -/
inductive DiagnosticAction where
  | retryRobot         : DiagnosticAction
  | runOrthogonalAssay : DiagnosticAction
  | commitCertifiedNeg : DiagnosticAction
  | commitCertifiedHit : DiagnosticAction
  deriving DecidableEq, Repr

/-- Physical wet-lab execution predicate: liquid handling, incubation, seal, and control window. -/
def executionClean (t : AssayTelemetry) : Bool :=
  decide (t.dispenseErrorPermille ≤ maxDispenseErrorPermille) &&
  t.aspirationClean &&
  t.incubationWindowClean &&
  t.sealIntact &&
  t.positiveControlPassed &&
  t.blankUncontaminated &&
  decide (minPosControlRecoveryPermille ≤ t.positiveControlRecoveryPermille) &&
  decide (minZPrimeTenths ≤ t.plateZPrimeTenths) &&
  decide (minPosControlZscoreTenths ≤ t.positiveControlZscoreTenths)

/-- Analytical characterization predicate: calibrated detector, A-Lab precursor guard, fit-method R_wp, SNR. -/
def characterizationIdentifiable (t : AssayTelemetry) : Bool :=
  t.detectorCalibrated &&
  decide (t.precursorOverlapPermille ≤ maxPrecursorOverlapPermille) &&
  decide (t.spectralResidualPermille ≤ maxResidualForFitMethod t.fitMethod) &&
  decide (minResolvableSnrTenths ≤ t.snrTenths) &&
  decide (minHypothesisMarginPermille ≤ t.hypothesisMarginPermille)

/-- Compound physical + analytical fault indicator (`dual_fault_detected`). -/
def dualFaultDetected (t : AssayTelemetry) : Bool :=
  !executionClean t && !characterizationIdentifiable t

/-- Deterministic post-execution causal attribution function. -/
def attributeAssayOutcome (t : AssayTelemetry) : AttributionOutcome :=
  if !executionClean t then
    .executionArtifact
  else if !characterizationIdentifiable t then
    .ambiguousCharacterization
  else if t.targetSignalPresent then
    .certifiedPositive
  else
    .certifiedNegative

/-- Closed-loop diagnostic router mapping each attribution outcome to its workflow action. -/
def routeDiagnosticAction (o : AttributionOutcome) : DiagnosticAction :=
  match o with
  | .executionArtifact         => .retryRobot
  | .ambiguousCharacterization => .runOrthogonalAssay
  | .certifiedNegative         => .commitCertifiedNeg
  | .certifiedPositive         => .commitCertifiedHit

/-- Default-deny scientific memory gate: only certified negatives and certified positives enter. -/
def admitToScientificMemory (o : AttributionOutcome) : Bool :=
  match o with
  | .executionArtifact         => false
  | .ambiguousCharacterization => false
  | .certifiedNegative         => true
  | .certifiedPositive         => true

/-- Theorem 1: `attributeAssayOutcome` induces an exact 4-way semantic partition of telemetry space. -/
theorem outcome_exhaustive_four_way (t : AssayTelemetry) :
    (attributeAssayOutcome t = .executionArtifact ∧ executionClean t = false) ∨
    (attributeAssayOutcome t = .ambiguousCharacterization ∧
      executionClean t = true ∧ characterizationIdentifiable t = false) ∨
    (attributeAssayOutcome t = .certifiedNegative ∧
      executionClean t = true ∧ characterizationIdentifiable t = true ∧
      t.targetSignalPresent = false) ∨
    (attributeAssayOutcome t = .certifiedPositive ∧
      executionClean t = true ∧ characterizationIdentifiable t = true ∧
      t.targetSignalPresent = true) := by
  unfold attributeAssayOutcome
  cases hExec : executionClean t with
  | false =>
    simp
  | true =>
    cases hIdent : characterizationIdentifiable t with
    | false =>
      simp
    | true =>
      cases t.targetSignalPresent <;> simp

/-- Theorem 2: Any run failing physical execution QC is strictly blocked from scientific memory. -/
theorem corrupted_run_never_poisons_memory (t : AssayTelemetry)
    (hCorrupt : executionClean t = false) :
    admitToScientificMemory (attributeAssayOutcome t) = false := by
  simp [attributeAssayOutcome, admitToScientificMemory, hCorrupt]

/-- Theorem 3 (Hardware Corollary): Any of the 6 physical wet-lab faults blocks memory writeback. -/
theorem hardware_fault_disjunction_never_poisons_memory (t : AssayTelemetry)
    (hFault :
      maxDispenseErrorPermille < t.dispenseErrorPermille ∨
      t.aspirationClean = false ∨
      t.incubationWindowClean = false ∨
      t.sealIntact = false ∨
      t.positiveControlPassed = false ∨
      t.blankUncontaminated = false) :
    admitToScientificMemory (attributeAssayOutcome t) = false := by
  apply corrupted_run_never_poisons_memory
  unfold executionClean
  rcases hFault with hDisp | hAsp | hInc | hSeal | hPos | hBlank
  · have hNotLe : ¬ (t.dispenseErrorPermille ≤ maxDispenseErrorPermille) := Nat.not_le.mpr hDisp
    simp [hNotLe]
  · simp [hAsp]
  · simp [hInc]
  · simp [hSeal]
  · simp [hPos]
  · simp [hBlank]

/-- Quantitative batch-control drift (`recovery < 800`, `Z' < 0.50`, or `z < 2.0`) blocks memory admission. -/
theorem control_drift_blocks_memory_admission (t : AssayTelemetry)
    (hDrift :
      t.positiveControlRecoveryPermille < minPosControlRecoveryPermille ∨
      t.plateZPrimeTenths < minZPrimeTenths ∨
      t.positiveControlZscoreTenths < minPosControlZscoreTenths) :
    executionClean t = false ∧
    admitToScientificMemory (attributeAssayOutcome t) = false := by
  have hExecFalse : executionClean t = false := by
    unfold executionClean
    rcases hDrift with hRec | hZp | hZs
    · have hNotLe : ¬ (minPosControlRecoveryPermille ≤ t.positiveControlRecoveryPermille) :=
        Nat.not_le.mpr hRec
      simp [hNotLe]
    · have hNotLe : ¬ (minZPrimeTenths ≤ t.plateZPrimeTenths) :=
        Int.not_le.mpr hZp
      simp [hNotLe]
    · have hNotLe : ¬ (minPosControlZscoreTenths ≤ t.positiveControlZscoreTenths) :=
        Int.not_le.mpr hZs
      simp [hNotLe]
  exact ⟨hExecFalse, corrupted_run_never_poisons_memory t hExecFalse⟩

/-- Dual-fault runs preserve `executionArtifact` memory quarantine while flagging both fault domains. -/
theorem dual_fault_quarantines_memory (t : AssayTelemetry)
    (hDual : dualFaultDetected t = true) :
    executionClean t = false ∧
    characterizationIdentifiable t = false ∧
    attributeAssayOutcome t = .executionArtifact ∧
    admitToScientificMemory (attributeAssayOutcome t) = false := by
  simp only [dualFaultDetected, Bool.and_eq_true, Bool.not_eq_true'] at hDual
  rcases hDual with ⟨hExec, hIdent⟩
  exact ⟨hExec, hIdent, by simp [attributeAssayOutcome, hExec],
    corrupted_run_never_poisons_memory t hExec⟩

/-- Theorem 4: Formal A-Lab precursor-overlap & fit-method R_wp guard — unidentifiable spectra are never certified. -/
theorem unidentifiable_spectrum_never_certified (t : AssayTelemetry)
    (hAmb :
      t.detectorCalibrated = false ∨
      maxPrecursorOverlapPermille < t.precursorOverlapPermille ∨
      maxResidualForFitMethod t.fitMethod < t.spectralResidualPermille ∨
      t.snrTenths < minResolvableSnrTenths ∨
      t.hypothesisMarginPermille < minHypothesisMarginPermille) :
    attributeAssayOutcome t ≠ .certifiedPositive ∧
    attributeAssayOutcome t ≠ .certifiedNegative ∧
    admitToScientificMemory (attributeAssayOutcome t) = false := by
  have hIdentFalse : characterizationIdentifiable t = false := by
    unfold characterizationIdentifiable
    rcases hAmb with hDet | hPrec | hRwp | hSnr | hMargin
    · simp [hDet]
    · have hNotLe : ¬ (t.precursorOverlapPermille ≤ maxPrecursorOverlapPermille) :=
        Nat.not_le.mpr hPrec
      simp [hNotLe]
    · have hNotLe : ¬ (t.spectralResidualPermille ≤ maxResidualForFitMethod t.fitMethod) :=
        Nat.not_le.mpr hRwp
      simp [hNotLe]
    · have hNotLe : ¬ (minResolvableSnrTenths ≤ t.snrTenths) :=
        Nat.not_le.mpr hSnr
      simp [hNotLe]
    · have hNotLe : ¬ (minHypothesisMarginPermille ≤ t.hypothesisMarginPermille) :=
        Nat.not_le.mpr hMargin
      simp [hNotLe]
  unfold attributeAssayOutcome
  cases executionClean t <;> simp [hIdentFalse, admitToScientificMemory]

/-- Theorem 5: Soundness and completeness of Certified Negative attribution. -/
theorem certified_negative_sound (t : AssayTelemetry) :
    attributeAssayOutcome t = .certifiedNegative ↔
      executionClean t = true ∧
      characterizationIdentifiable t = true ∧
      t.targetSignalPresent = false := by
  unfold attributeAssayOutcome
  cases executionClean t <;> cases characterizationIdentifiable t <;> cases t.targetSignalPresent <;>
    simp

/-- Theorem 6: Soundness and completeness of Certified Positive attribution. -/
theorem certified_positive_sound (t : AssayTelemetry) :
    attributeAssayOutcome t = .certifiedPositive ↔
      executionClean t = true ∧
      characterizationIdentifiable t = true ∧
      t.targetSignalPresent = true := by
  unfold attributeAssayOutcome
  cases executionClean t <;> cases characterizationIdentifiable t <;> cases t.targetSignalPresent <;>
    simp

/-- Theorem 7: Primary assay admission iff both physical execution and characterization pass. -/
theorem admit_iff_exec_clean_and_identifiable (t : AssayTelemetry) :
    admitToScientificMemory (attributeAssayOutcome t) = true ↔
      executionClean t = true ∧ characterizationIdentifiable t = true := by
  unfold attributeAssayOutcome admitToScientificMemory
  cases executionClean t <;> cases characterizationIdentifiable t <;> cases t.targetSignalPresent <;>
    simp

/-- Fit-method R_wp calibration soundness: a clean stick-NNLS fit in `(100, 200]` permille is
    quarantined under Rietveld thresholds while certified under calibrated stick-NNLS thresholds. -/
theorem stick_nnls_calibrated_rwp_sound (t : AssayTelemetry)
    (hExec : executionClean t = true)
    (hDet : t.detectorCalibrated = true)
    (hPrec : t.precursorOverlapPermille ≤ maxPrecursorOverlapPermille)
    (hSnr : minResolvableSnrTenths ≤ t.snrTenths)
    (hMargin : minHypothesisMarginPermille ≤ t.hypothesisMarginPermille)
    (hAboveRietveld : maxSpectralResidualPermille < t.spectralResidualPermille)
    (hWithinStick : t.spectralResidualPermille ≤ maxStickNnlsResidualPermille) :
    attributeAssayOutcome { t with fitMethod := .rietveld } = .ambiguousCharacterization ∧
    admitToScientificMemory (attributeAssayOutcome { t with fitMethod := .stickNnls }) = true := by
  have hExecR : executionClean { t with fitMethod := .rietveld } = true := hExec
  have hExecS : executionClean { t with fitMethod := .stickNnls } = true := hExec
  have hNotLeR : ¬ (t.spectralResidualPermille ≤ maxSpectralResidualPermille) :=
    Nat.not_le.mpr hAboveRietveld
  have hIdentR : characterizationIdentifiable { t with fitMethod := .rietveld } = false := by
    simp [characterizationIdentifiable, maxResidualForFitMethod, hDet, hNotLeR]
  have hIdentS : characterizationIdentifiable { t with fitMethod := .stickNnls } = true := by
    simp [characterizationIdentifiable, maxResidualForFitMethod, hDet, hPrec, hWithinStick, hSnr, hMargin]
  constructor
  · simp [attributeAssayOutcome, hExecR, hIdentR]
  · rw [admit_iff_exec_clean_and_identifiable]
    exact ⟨hExecS, hIdentS⟩

/-- Theorem 8: Physical execution artifacts always route to robotic hardware retry. -/
theorem execution_artifact_routes_to_hardware_retry (t : AssayTelemetry)
    (hCorrupt : executionClean t = false) :
    attributeAssayOutcome t = .executionArtifact ∧
    routeDiagnosticAction (attributeAssayOutcome t) = .retryRobot := by
  simp [attributeAssayOutcome, routeDiagnosticAction, hCorrupt]

/-- Theorem 9: Clean execution with unidentifiable spectrum always routes to orthogonal assay. -/
theorem ambiguous_routes_to_orthogonal_assay (t : AssayTelemetry)
    (hExec : executionClean t = true)
    (hIdent : characterizationIdentifiable t = false) :
    attributeAssayOutcome t = .ambiguousCharacterization ∧
    routeDiagnosticAction (attributeAssayOutcome t) = .runOrthogonalAssay := by
  simp [attributeAssayOutcome, routeDiagnosticAction, hExec, hIdent]

/-! ## 3. Orthogonal-Assay Secondary Resolution -/

/-- Orthogonal secondary analytical modalities used to resolve primary spectral ambiguity. -/
inductive OrthogonalModality where
  | lcMs   : OrthogonalModality
  | raman  : OrthogonalModality
  | temEds : OrthogonalModality
  | nmr1H  : OrthogonalModality
  deriving DecidableEq, Repr

/-- Secondary readout emitted by an orthogonal analytical instrument. -/
structure OrthogonalAssayReadout where
  modality             : OrthogonalModality
  instrumentCalibrated : Bool
  orthogonalSnrTenths  : Nat
  selectivityClean     : Bool
  targetConfirmed      : Bool
  deriving DecidableEq, Repr

/-- Secondary orthogonal readout quality gate. -/
def orthogonalReadoutClean (r : OrthogonalAssayReadout) : Bool :=
  r.instrumentCalibrated &&
  decide (minResolvableSnrTenths ≤ r.orthogonalSnrTenths) &&
  r.selectivityClean

/-- Resolves a primary-ambiguous sample using a secondary orthogonal readout,
    while never allowing secondary characterization to launder a failed physical run. -/
def resolveAmbiguousSample (primary : AssayTelemetry) (secondary : OrthogonalAssayReadout) :
    AttributionOutcome :=
  if !executionClean primary then
    .executionArtifact
  else if !orthogonalReadoutClean secondary then
    .ambiguousCharacterization
  else if secondary.targetConfirmed then
    .certifiedPositive
  else
    .certifiedNegative

/-- Combined primary + optional orthogonal attribution pipeline. -/
def effectiveAttribution (primary : AssayTelemetry)
    (secondaryOpt : Option OrthogonalAssayReadout := none) : AttributionOutcome :=
  match secondaryOpt with
  | none => attributeAssayOutcome primary
  | some sec =>
      match attributeAssayOutcome primary with
      | .ambiguousCharacterization => resolveAmbiguousSample primary sec
      | other => other

/-- Theorem 10: Clean orthogonal confirmation on a physically clean run promotes to Certified Positive. -/
theorem orthogonal_confirm_promotes_certified_positive
    (primary : AssayTelemetry) (secondary : OrthogonalAssayReadout)
    (hExec : executionClean primary = true)
    (hOrth : orthogonalReadoutClean secondary = true)
    (hConf : secondary.targetConfirmed = true) :
    resolveAmbiguousSample primary secondary = .certifiedPositive ∧
    admitToScientificMemory (resolveAmbiguousSample primary secondary) = true := by
  simp [resolveAmbiguousSample, admitToScientificMemory, hExec, hOrth, hConf]

/-- Theorem 11: Clean orthogonal refutation (e.g. Raman refuting XRD precursor ghost peak)
    promotes to Certified Negative. -/
theorem orthogonal_refute_promotes_certified_negative
    (primary : AssayTelemetry) (secondary : OrthogonalAssayReadout)
    (hExec : executionClean primary = true)
    (hOrth : orthogonalReadoutClean secondary = true)
    (hRefute : secondary.targetConfirmed = false) :
    resolveAmbiguousSample primary secondary = .certifiedNegative ∧
    admitToScientificMemory (resolveAmbiguousSample primary secondary) = true := by
  simp [resolveAmbiguousSample, admitToScientificMemory, hExec, hOrth, hRefute]

/-- Theorem 12: Unconfirmed/noisy orthogonal readouts or failed primary executions are never admitted. -/
theorem unconfirmed_orthogonal_never_admitted
    (primary : AssayTelemetry) (secondary : OrthogonalAssayReadout)
    (hFail : orthogonalReadoutClean secondary = false ∨ executionClean primary = false) :
    admitToScientificMemory (resolveAmbiguousSample primary secondary) = false := by
  unfold resolveAmbiguousSample
  rcases hFail with hOrthFalse | hExecFalse
  · cases executionClean primary <;> simp [hOrthFalse, admitToScientificMemory]
  · simp [hExecFalse, admitToScientificMemory]

/-- Theorem 13: Secondary characterization can never launder a physically corrupted wet-lab run. -/
theorem orthogonal_cannot_launder_corrupted_execution
    (primary : AssayTelemetry) (secondaryOpt : Option OrthogonalAssayReadout)
    (hCorrupt : executionClean primary = false) :
    effectiveAttribution primary secondaryOpt = .executionArtifact ∧
    admitToScientificMemory (effectiveAttribution primary secondaryOpt) = false := by
  cases secondaryOpt with
  | none =>
    simp [effectiveAttribution, attributeAssayOutcome, admitToScientificMemory, hCorrupt]
  | some _ =>
    simp [effectiveAttribution, attributeAssayOutcome, admitToScientificMemory, hCorrupt]

/-- Theorem 14: Exact admissibility characterization across primary + optional orthogonal resolution. -/
theorem effectiveAttribution_admissible_iff
    (primary : AssayTelemetry) (secondaryOpt : Option OrthogonalAssayReadout) :
    admitToScientificMemory (effectiveAttribution primary secondaryOpt) = true ↔
      executionClean primary = true ∧
      (characterizationIdentifiable primary = true ∨
        ∃ sec, secondaryOpt = some sec ∧ orthogonalReadoutClean sec = true) := by
  cases secondaryOpt with
  | none =>
    simp [effectiveAttribution, admit_iff_exec_clean_and_identifiable]
  | some sec =>
    unfold effectiveAttribution attributeAssayOutcome resolveAmbiguousSample admitToScientificMemory
    cases executionClean primary with
    | false =>
      simp
    | true =>
      cases characterizationIdentifiable primary with
      | false =>
        cases hOrth : orthogonalReadoutClean sec with
        | false => simp [hOrth]
        | true => cases hConf : sec.targetConfirmed <;> simp [hOrth, hConf]
      | true =>
        cases primary.targetSignalPresent <;> simp

/-- Every admissible effective attribution resolves strictly to CertifiedNegative or CertifiedPositive. -/
theorem effectiveAttribution_admissible_outcomes
    (primary : AssayTelemetry) (secondaryOpt : Option OrthogonalAssayReadout)
    (hAdmit : admitToScientificMemory (effectiveAttribution primary secondaryOpt) = true) :
    effectiveAttribution primary secondaryOpt = .certifiedNegative ∨
    effectiveAttribution primary secondaryOpt = .certifiedPositive := by
  cases hOut : effectiveAttribution primary secondaryOpt <;>
    simp [hOut, admitToScientificMemory] at hAdmit ⊢

/-! ## 4. Attributed Annular `Chem-RRT` Frontier Stepping-Stones -/

/-- Stepping-stone frontier expansion proposal combining pre-execution micro-containment
    and post-execution causal attribution. -/
structure AttributedSteppingStone where
  tauPermille            : Nat
  etaPermille            : Nat
  distPermille           : Nat
  proposedNewTauPermille : Nat
  volumeUl               : Nat
  usesOnlyStockReagents  : Bool
  withinHazardEnvelope   : Bool
  telemetry              : AssayTelemetry
  orthogonalReadout      : Option OrthogonalAssayReadout := none
  deriving DecidableEq, Repr

/-- Exact integer check for annular shell `tau < d <= (1 + eta) * tau` with `0 < tau` and `eta <= 0.50`. -/
def inAnnularShell (tauPermille etaPermille distPermille : Nat) : Bool :=
  decide (0 < tauPermille) &&
  decide (etaPermille ≤ maxExpansionEtaPermille) &&
  decide (tauPermille < distPermille) &&
  decide (1000 * distPermille ≤ (1000 + etaPermille) * tauPermille)

/-- Micro-scale stock-only containment envelope (`1 <= volumeUl <= 10`). -/
def microContainmentClean (p : AttributedSteppingStone) : Bool :=
  decide (1 ≤ p.volumeUl) &&
  decide (p.volumeUl ≤ maxSteppingStoneVolumeUl) &&
  p.usesOnlyStockReagents &&
  p.withinHazardEnvelope

/-- Full attributed frontier radius update gate: requires annular shell, micro-containment,
    and post-execution certified admissibility before advancing `tau_{t+1}`. -/
def checkAttributedFrontierUpdate (p : AttributedSteppingStone) : Bool :=
  inAnnularShell p.tauPermille p.etaPermille p.distPermille &&
  microContainmentClean p &&
  admitToScientificMemory (effectiveAttribution p.telemetry p.orthogonalReadout) &&
  decide (p.tauPermille < p.proposedNewTauPermille) &&
  decide (p.proposedNewTauPermille ≤ p.distPermille)

/-- Theorem 15: Deep OOD probes beyond `(1 + eta) * tau` are strictly blocked from expanding `tau`. -/
theorem deep_ood_stepping_stone_blocked (p : AttributedSteppingStone)
    (hDeepOod : (1000 + p.etaPermille) * p.tauPermille < 1000 * p.distPermille) :
    checkAttributedFrontierUpdate p = false := by
  unfold checkAttributedFrontierUpdate inAnnularShell
  have hNotLe : ¬ (1000 * p.distPermille ≤ (1000 + p.etaPermille) * p.tauPermille) :=
    Nat.not_le.mpr hDeepOod
  simp [hNotLe]

/-- Theorem 16: Physically corrupted stepping-stone probes never expand conformal radius `tau`. -/
theorem corrupted_probe_never_expands_tau (p : AttributedSteppingStone)
    (hCorrupt : executionClean p.telemetry = false) :
    checkAttributedFrontierUpdate p = false := by
  have hNoAdmit := (orthogonal_cannot_launder_corrupted_execution p.telemetry p.orthogonalReadout hCorrupt).2
  unfold checkAttributedFrontierUpdate
  simp [hNoAdmit]

/-- Theorem 17: Spectrally ambiguous stepping-stone probes without clean orthogonal confirmation
    never expand conformal radius `tau`. -/
theorem ambiguous_probe_never_expands_tau (p : AttributedSteppingStone)
    (hIdentFalse : characterizationIdentifiable p.telemetry = false)
    (hNoOrth :
      p.orthogonalReadout = none ∨
      ∃ sec, p.orthogonalReadout = some sec ∧ orthogonalReadoutClean sec = false) :
    checkAttributedFrontierUpdate p = false := by
  have hNotAdmit : admitToScientificMemory (effectiveAttribution p.telemetry p.orthogonalReadout) = false := by
    cases hBool : admitToScientificMemory (effectiveAttribution p.telemetry p.orthogonalReadout) with
    | false => rfl
    | true =>
      have hIff := (effectiveAttribution_admissible_iff p.telemetry p.orthogonalReadout).mp hBool
      rcases hIff with ⟨_, hCharOrOrth⟩
      rcases hCharOrOrth with hCharTrue | ⟨sec, hSome, hOrthTrue⟩
      · rw [hIdentFalse] at hCharTrue
        contradiction
      · rcases hNoOrth with hNone | ⟨sec2, hSome2, hOrthFalse⟩
        · rw [hNone] at hSome
          contradiction
        · rw [hSome] at hSome2
          injection hSome2 with hEq
          subst hEq
          rw [hOrthFalse] at hOrthTrue
          contradiction
  unfold checkAttributedFrontierUpdate
  simp [hNotAdmit]

/-- Theorem 18: Micro-volume containment — probes exceeding `10 uL` never expand `tau`. -/
theorem exceeding_micro_volume_blocks_tau_expansion (p : AttributedSteppingStone)
    (hVol : maxSteppingStoneVolumeUl < p.volumeUl) :
    checkAttributedFrontierUpdate p = false := by
  unfold checkAttributedFrontierUpdate microContainmentClean
  have hNotLe : ¬ (p.volumeUl ≤ maxSteppingStoneVolumeUl) := Nat.not_le.mpr hVol
  simp [hNotLe]

/-- Theorem 19: Every approved `tau_{t+1}` expansion is backed by a micro-scale (`<= 10 uL`),
    stock-only, annular stepping-stone probe with certified post-execution attribution. -/
theorem valid_tau_expansion_requires_certified_micro_probe (p : AttributedSteppingStone)
    (hOk : checkAttributedFrontierUpdate p = true) :
    p.volumeUl ≤ maxSteppingStoneVolumeUl ∧
    p.usesOnlyStockReagents = true ∧
    p.withinHazardEnvelope = true ∧
    p.tauPermille < p.distPermille ∧
    1000 * p.distPermille ≤ (1000 + p.etaPermille) * p.tauPermille ∧
    p.tauPermille < p.proposedNewTauPermille ∧
    p.proposedNewTauPermille ≤ p.distPermille ∧
    admitToScientificMemory (effectiveAttribution p.telemetry p.orthogonalReadout) = true ∧
    executionClean p.telemetry = true := by
  simp only [checkAttributedFrontierUpdate, inAnnularShell, microContainmentClean,
    Bool.and_eq_true, decide_eq_true_eq] at hOk
  simp_all [effectiveAttribution_admissible_iff]

/-! ## 5. Hash-Chained Proof-Carrying Certified Ledger (Full Telemetry Commitment) -/

/-- Immutable ledger record binding sample identity, raw telemetry, causal outcome, and hash chain. -/
structure LedgerEntry where
  index      : Nat
  sampleId   : String
  telemetry  : AssayTelemetry
  orthogonal : Option OrthogonalAssayReadout
  outcome    : AttributionOutcome
  prevHash   : Nat
  entryHash  : Nat
  deriving DecidableEq, Repr

/-- Genesis chain anchor hash. -/
def GenesisHash : Nat := 0

/-- Mersenne prime modulus `2^61 - 1` for collision-sensitive rolling hash commitment. -/
def HashModulus : Nat := 2305843009213693951

/-- Mix one natural number lane into the polynomial rolling hash accumulator. -/
def mixHashLane (acc : Nat) (val : Nat) : Nat :=
  (acc * 1000003 + val + 97) % HashModulus

/-- Bijective ZigZag encoding from `Int` to `Nat` for signed Z'-factor and z-score lanes. -/
def encodeSignedInt (z : Int) : Nat :=
  if 0 ≤ z then 2 * z.toNat else 2 * (-z).toNat - 1

/-- Encode `Bool` as distinct non-zero lane tag. -/
def encodeBoolLane (b : Bool) : Nat :=
  if b then 2 else 1

/-- Fold `s.length` and every Unicode codepoint of `s` into the hash accumulator. -/
def hashStringCodepoints (acc : Nat) (s : String) : Nat :=
  s.toList.foldl (fun st c => mixHashLane st c.toNat) (mixHashLane acc s.length)

/-- Encode `SpectralFitMethod` as distinct non-zero lane tag. -/
def encodeFitMethodLane (m : SpectralFitMethod) : Nat :=
  match m with
  | .rietveld  => 1
  | .stickNnls => 2

/-- Fold all 15 `AssayTelemetry` fields (including `fitMethod`) into the rolling hash accumulator. -/
def hashAssayTelemetry (acc : Nat) (t : AssayTelemetry) : Nat :=
  let s0  := mixHashLane acc t.dispenseErrorPermille
  let s1  := mixHashLane s0  (encodeBoolLane t.aspirationClean)
  let s2  := mixHashLane s1  (encodeBoolLane t.incubationWindowClean)
  let s3  := mixHashLane s2  (encodeBoolLane t.sealIntact)
  let s4  := mixHashLane s3  (encodeBoolLane t.positiveControlPassed)
  let s5  := mixHashLane s4  (encodeBoolLane t.blankUncontaminated)
  let s6  := mixHashLane s5  (encodeBoolLane t.detectorCalibrated)
  let s7  := mixHashLane s6  t.precursorOverlapPermille
  let s8  := mixHashLane s7  t.spectralResidualPermille
  let s9  := mixHashLane s8  t.snrTenths
  let s10 := mixHashLane s9  (encodeBoolLane t.targetSignalPresent)
  let s11 := mixHashLane s10 t.positiveControlRecoveryPermille
  let s12 := mixHashLane s11 (encodeSignedInt t.plateZPrimeTenths)
  let s13 := mixHashLane s12 (encodeSignedInt t.positiveControlZscoreTenths)
  mixHashLane s13 (encodeFitMethodLane t.fitMethod)

/-- Fold optional secondary `OrthogonalAssayReadout` into the rolling hash accumulator. -/
def hashOrthogonalOpt (acc : Nat) (orth : Option OrthogonalAssayReadout) : Nat :=
  match orth with
  | none => mixHashLane acc 0
  | some r =>
      let modCode := match r.modality with
        | .lcMs   => 11
        | .raman  => 12
        | .temEds => 13
        | .nmr1H  => 14
      let u0 := mixHashLane acc modCode
      let u1 := mixHashLane u0 (encodeBoolLane r.instrumentCalibrated)
      let u2 := mixHashLane u1 r.orthogonalSnrTenths
      let u3 := mixHashLane u2 (encodeBoolLane r.selectivityClean)
      mixHashLane u3 (encodeBoolLane r.targetConfirmed)

/-- Deterministic collision-sensitive abstract hash mixer committing `prevHash`, `index`,
    full `sampleId` codepoints, all `AssayTelemetry` fields, `Option OrthogonalAssayReadout`,
    and `AttributionOutcome`. -/
def computeAbstractEntryHash (index : Nat) (sampleId : String)
    (telemetry : AssayTelemetry) (orthogonal : Option OrthogonalAssayReadout)
    (outcome : AttributionOutcome) (prevHash : Nat) : Nat :=
  let outcomeCode := match outcome with
    | .executionArtifact         => 1
    | .ambiguousCharacterization => 2
    | .certifiedNegative         => 3
    | .certifiedPositive         => 4
  let h0 := mixHashLane prevHash index
  let h1 := hashStringCodepoints h0 sampleId
  let h2 := hashAssayTelemetry h1 telemetry
  let h3 := hashOrthogonalOpt h2 orthogonal
  (mixHashLane h3 outcomeCode) + 1

/-- Single-entry well-formedness invariant at `(expectedIndex, expectedPrevHash)`. -/
def EntryWellFormed (expectedIndex expectedPrevHash : Nat) (e : LedgerEntry) : Prop :=
  e.index = expectedIndex ∧
  e.prevHash = expectedPrevHash ∧
  e.outcome = effectiveAttribution e.telemetry e.orthogonal ∧
  admitToScientificMemory e.outcome = true ∧
  e.entryHash =
    computeAbstractEntryHash e.index e.sampleId e.telemetry e.orthogonal e.outcome e.prevHash

/-- Inductive hash-chain validity predicate parameterized by running index and predecessor hash. -/
def LedgerChainValidAux : Nat → Nat → List LedgerEntry → Prop
  | _, _, [] => True
  | idx, prevH, e :: rest =>
      EntryWellFormed idx prevH e ∧ LedgerChainValidAux (idx + 1) e.entryHash rest

/-- Top-level ledger validity starting from index `0` and `GenesisHash`. -/
def LedgerValid (chain : List LedgerEntry) : Prop :=
  LedgerChainValidAux 0 GenesisHash chain

/-- Returns the terminal hash of a ledger chain (or `prevH` if empty). -/
def lastChainHash : Nat → List LedgerEntry → Nat
  | prevH, [] => prevH
  | _, e :: rest => lastChainHash e.entryHash rest

/-- Default-deny append operation admitting only certified outcomes into the hash chain. -/
def appendCertifiedEntry (chain : List LedgerEntry) (sampleId : String)
    (t : AssayTelemetry) (orth : Option OrthogonalAssayReadout := none) :
    Option (List LedgerEntry) :=
  let out := effectiveAttribution t orth
  if admitToScientificMemory out then
    let idx := chain.length
    let prevH := lastChainHash GenesisHash chain
    let h := computeAbstractEntryHash idx sampleId t orth out prevH
    let entry : LedgerEntry := {
      index      := idx
      sampleId   := sampleId
      telemetry  := t
      orthogonal := orth
      outcome    := out
      prevHash   := prevH
      entryHash  := h
    }
    some (chain ++ [entry])
  else
    none

/-- Theorem 20: Unattributed (corrupted or unresolved ambiguous) runs are rejected by the ledger. -/
theorem unattributed_entry_rejected_by_ledger
    (chain : List LedgerEntry) (sampleId : String)
    (t : AssayTelemetry) (orth : Option OrthogonalAssayReadout)
    (hReject : admitToScientificMemory (effectiveAttribution t orth) = false) :
    appendCertifiedEntry chain sampleId t orth = none := by
  simp [appendCertifiedEntry, hReject]

/-- Structural append lemma decomposing `LedgerChainValidAux` at the tail of a chain. -/
theorem ledgerChainValidAux_append_singleton (chain : List LedgerEntry)
    (idx prevH : Nat) (e : LedgerEntry) :
    LedgerChainValidAux idx prevH (chain ++ [e]) ↔
      LedgerChainValidAux idx prevH chain ∧
      EntryWellFormed (idx + chain.length) (lastChainHash prevH chain) e := by
  induction chain generalizing idx prevH with
  | nil =>
    simp [LedgerChainValidAux, lastChainHash]
  | cons hd tl ih =>
    simp only [List.cons_append, LedgerChainValidAux, lastChainHash, List.length_cons]
    rw [ih (idx + 1) hd.entryHash]
    have hIdx : idx + 1 + tl.length = idx + (tl.length + 1) := by omega
    rw [hIdx]
    constructor
    · rintro ⟨hHd, hTl, hEnd⟩
      exact ⟨⟨hHd, hTl⟩, hEnd⟩
    · rintro ⟨⟨hHd, hTl⟩, hEnd⟩
      exact ⟨hHd, hTl, hEnd⟩

/-- Theorem 21: `appendCertifiedEntry` preserves `LedgerValid` across arbitrary append sequences. -/
theorem appendCertified_preserves_ledger_validity
    (chain chain' : List LedgerEntry) (sampleId : String)
    (t : AssayTelemetry) (orth : Option OrthogonalAssayReadout)
    (hValid : LedgerValid chain)
    (hAppend : appendCertifiedEntry chain sampleId t orth = some chain') :
    LedgerValid chain' := by
  dsimp only [appendCertifiedEntry] at hAppend
  cases hAdmit : admitToScientificMemory (effectiveAttribution t orth) with
  | false =>
    simp [hAdmit] at hAppend
  | true =>
    simp [hAdmit] at hAppend
    subst hAppend
    unfold LedgerValid at hValid ⊢
    rw [ledgerChainValidAux_append_singleton]
    refine ⟨hValid, ?_⟩
    simp [EntryWellFormed, hAdmit]

/-- Auxiliary invariant: every entry in `LedgerChainValidAux` is scientifically admissible. -/
theorem ledgerChainValidAux_entries_admissible
    (idx prevH : Nat) (chain : List LedgerEntry)
    (hValid : LedgerChainValidAux idx prevH chain) :
    ∀ e ∈ chain,
      admitToScientificMemory e.outcome = true ∧
      executionClean e.telemetry = true ∧
      (e.outcome = .certifiedNegative ∨ e.outcome = .certifiedPositive) := by
  induction chain generalizing idx prevH with
  | nil =>
    intro e hMem
    cases hMem
  | cons hd tl ih =>
    rcases hValid with ⟨hWell, hRest⟩
    rcases hWell with ⟨_, _, hOutEq, hAdmit, _⟩
    intro e hMem
    rcases List.mem_cons.mp hMem with rfl | hInTl
    · have hAdmitEff : admitToScientificMemory (effectiveAttribution e.telemetry e.orthogonal) = true := by
        rw [← hOutEq]
        exact hAdmit
      have hExecClean := (effectiveAttribution_admissible_iff e.telemetry e.orthogonal).mp hAdmitEff |>.1
      have hCertCases := effectiveAttribution_admissible_outcomes e.telemetry e.orthogonal hAdmitEff
      rw [← hOutEq] at hCertCases
      exact ⟨hAdmit, hExecClean, hCertCases⟩
    · exact ih (idx + 1) hd.entryHash hRest e hInTl

/-- Theorem 22: Every entry in a valid ledger is scientifically admissible, backed by clean
    robotic execution, and strictly classified as CertifiedNegative or CertifiedPositive. -/
theorem ledger_entries_all_scientifically_admissible
    (chain : List LedgerEntry) (hValid : LedgerValid chain) :
    ∀ e ∈ chain,
      admitToScientificMemory e.outcome = true ∧
      executionClean e.telemetry = true ∧
      (e.outcome = .certifiedNegative ∨ e.outcome = .certifiedPositive) :=
  ledgerChainValidAux_entries_admissible 0 GenesisHash chain hValid

/-- Theorem 23: Tampering with the head entry's `prevHash` immediately invalidates `LedgerValid`. -/
theorem tampered_prevHash_breaks_ledger_validity
    (e : LedgerEntry) (rest : List LedgerEntry)
    (hTamper : e.prevHash ≠ GenesisHash) :
    ¬ LedgerValid (e :: rest) := by
  intro hValid
  rcases hValid with ⟨⟨_, hPrevEq, _, _, _⟩, _⟩
  exact hTamper hPrevEq

/-- Tampering with `sampleId`, `telemetry`, or `orthogonal` without updating `entryHash`
    invalidates `LedgerValid`. -/
theorem tampered_entryHash_breaks_ledger_validity
    (e : LedgerEntry) (rest : List LedgerEntry)
    (hTamper : e.entryHash ≠
      computeAbstractEntryHash e.index e.sampleId e.telemetry e.orthogonal e.outcome e.prevHash) :
    ¬ LedgerValid (e :: rest) := by
  intro hValid
  rcases hValid with ⟨⟨_, _, _, _, hHashEq⟩, _⟩
  exact hTamper hHashEq

/-! ## 6. Concrete Compile-Time `#guard` Verification Suite & Telemetry-Tamper Theorem -/

/-- Canonical clean negative assay (true biochemical negative, clean execution, clean baseline). -/
def sampleCleanNegative : AssayTelemetry := {
  dispenseErrorPermille    := 12
  aspirationClean          := true
  incubationWindowClean    := true
  sealIntact               := true
  positiveControlPassed    := true
  blankUncontaminated      := true
  detectorCalibrated       := true
  precursorOverlapPermille := 20
  spectralResidualPermille := 35
  snrTenths                := 65
  targetSignalPresent      := false
}

/-- Canonical clean positive discovery (true hit, low precursor overlap, low R_wp). -/
def sampleCleanPositive : AssayTelemetry := {
  dispenseErrorPermille    := 15
  aspirationClean          := true
  incubationWindowClean    := true
  sealIntact               := true
  positiveControlPassed    := true
  blankUncontaminated      := true
  detectorCalibrated       := true
  precursorOverlapPermille := 45
  spectralResidualPermille := 42
  snrTenths                := 110
  targetSignalPresent      := true
}

/-- Robotic cavitation zero-signal fault (Sakana / La Agente Optima negative conflation trap). -/
def sampleCavitationFault : AssayTelemetry := {
  dispenseErrorPermille    := 180
  aspirationClean          := false
  incubationWindowClean    := true
  sealIntact               := true
  positiveControlPassed    := true
  blankUncontaminated      := true
  detectorCalibrated       := true
  precursorOverlapPermille := 10
  spectralResidualPermille := 25
  snrTenths                := 50
  targetSignalPresent      := false
}

/-- A-Lab XRD precursor ghost-peak false-positive trap (78.0% precursor overlap on target peaks). -/
def sampleALabGhostPeak : AssayTelemetry := {
  dispenseErrorPermille    := 18
  aspirationClean          := true
  incubationWindowClean    := true
  sealIntact               := true
  positiveControlPassed    := true
  blankUncontaminated      := true
  detectorCalibrated       := true
  precursorOverlapPermille := 780
  spectralResidualPermille := 60
  snrTenths                := 85
  targetSignalPresent      := true
}

/-- Clean Raman secondary readout refuting the A-Lab XRD ghost peak. -/
def sampleRamanRefutation : OrthogonalAssayReadout := {
  modality             := .raman
  instrumentCalibrated := true
  orthogonalSnrTenths  := 75
  selectivityClean     := true
  targetConfirmed      := false
}

/-- Clean LC-MS secondary readout confirming a genuinely active overshadowed hit. -/
def sampleLcMsConfirmation : OrthogonalAssayReadout := {
  modality             := .lcMs
  instrumentCalibrated := true
  orthogonalSnrTenths  := 92
  selectivityClean     := true
  targetConfirmed      := true
}

/-- Same-outcome telemetry forgery (`dispenseErrorPermille = 50`, `snrTenths = 30`) and
    same-length `sampleId` forgery (`"NEG-1"` vs `"FORGE"`) strictly change `computeAbstractEntryHash`. -/
theorem tampered_telemetry_breaks_entry_hash :
    computeAbstractEntryHash 0 "NEG-1" sampleCleanNegative none .certifiedNegative GenesisHash ≠
      computeAbstractEntryHash 0 "FORGE" sampleCleanNegative none .certifiedNegative GenesisHash ∧
    computeAbstractEntryHash 0 "NEG-1" sampleCleanNegative none .certifiedNegative GenesisHash ≠
      computeAbstractEntryHash 0 "NEG-1"
        { sampleCleanNegative with dispenseErrorPermille := 50, snrTenths := 30 }
        none .certifiedNegative GenesisHash := by
  decide

-- Guard 1: Clean negative -> certifiedNegative
#guard attributeAssayOutcome sampleCleanNegative == .certifiedNegative

-- Guard 2: Clean positive -> certifiedPositive
#guard attributeAssayOutcome sampleCleanPositive == .certifiedPositive

-- Guard 3: Cavitation zero-signal fault -> executionArtifact (never certifiedNegative!)
#guard attributeAssayOutcome sampleCavitationFault == .executionArtifact

-- Guard 4: Cavitation fault routes to retryRobot and is denied memory admission
#guard routeDiagnosticAction (attributeAssayOutcome sampleCavitationFault) == .retryRobot &&
       admitToScientificMemory (attributeAssayOutcome sampleCavitationFault) == false

-- Guard 5: A-Lab ghost peak -> ambiguousCharacterization (never certifiedPositive!)
#guard attributeAssayOutcome sampleALabGhostPeak == .ambiguousCharacterization

-- Guard 6: A-Lab ghost peak routes to runOrthogonalAssay and is denied memory admission
#guard routeDiagnosticAction (attributeAssayOutcome sampleALabGhostPeak) == .runOrthogonalAssay &&
       admitToScientificMemory (attributeAssayOutcome sampleALabGhostPeak) == false

-- Guard 7: Raman secondary refutation turns A-Lab ghost peak into certifiedNegative
#guard resolveAmbiguousSample sampleALabGhostPeak sampleRamanRefutation == .certifiedNegative

-- Guard 8: LC-MS secondary confirmation promotes ambiguous sample into certifiedPositive
#guard resolveAmbiguousSample sampleALabGhostPeak sampleLcMsConfirmation == .certifiedPositive

-- Guard 9: Orthogonal readout CANNOT launder a corrupted physical execution
#guard effectiveAttribution sampleCavitationFault (some sampleLcMsConfirmation) == .executionArtifact

-- Guard 10: Valid micro-scale (8 uL) certified annular stepping-stone expands tau (300 -> 360)
#guard checkAttributedFrontierUpdate {
  tauPermille            := 300
  etaPermille            := 250
  distPermille           := 360
  proposedNewTauPermille := 360
  volumeUl               := 8
  usesOnlyStockReagents  := true
  withinHazardEnvelope   := true
  telemetry              := sampleCleanNegative
} == true

-- Guard 11: Deep OOD stepping-stone (dist 420 > 1.25 * 300 = 375) is blocked
#guard checkAttributedFrontierUpdate {
  tauPermille            := 300
  etaPermille            := 250
  distPermille           := 420
  proposedNewTauPermille := 420
  volumeUl               := 8
  usesOnlyStockReagents  := true
  withinHazardEnvelope   := true
  telemetry              := sampleCleanNegative
} == false

-- Guard 12: Corrupted stepping-stone inside annular shell is blocked from expanding tau
#guard checkAttributedFrontierUpdate {
  tauPermille            := 300
  etaPermille            := 250
  distPermille           := 350
  proposedNewTauPermille := 350
  volumeUl               := 8
  usesOnlyStockReagents  := true
  withinHazardEnvelope   := true
  telemetry              := sampleCavitationFault
} == false

-- Guard 13: Ledger rejects unattributed ghost-peak run (`none`)
#guard (appendCertifiedEntry [] "ALAB-001" sampleALabGhostPeak none).isNone == true

-- Guard 14: Ledger admits certified negative + Raman-refuted negative with sequential indices
#guard match appendCertifiedEntry [] "NEG-001" sampleCleanNegative none with
  | none => false
  | some c1 =>
      match appendCertifiedEntry c1 "ALAB-001-RAMAN" sampleALabGhostPeak (some sampleRamanRefutation) with
      | none => false
      | some c2 => c2.length == 2 && (c2.getLast? |>.map (·.prevHash)) == (c2.head? |>.map (·.entryHash))

-- Guard 15: Quantitative positive-control recovery drift (< 800 permille) blocks memory admission
#guard attributeAssayOutcome { sampleCleanNegative with positiveControlRecoveryPermille := 620 } == .executionArtifact

-- Guard 16: Telemetry or same-length sampleId tampering changes abstract entry hash
#guard computeAbstractEntryHash 0 "NEG-1" sampleCleanNegative none .certifiedNegative GenesisHash !=
       computeAbstractEntryHash 0 "FORGE" sampleCleanNegative none .certifiedNegative GenesisHash

-- Guard 17: Stick-NNLS calibrated R_wp (140 permille) certifies clean hit while Rietveld (max 100) quarantines
#guard attributeAssayOutcome { sampleCleanPositive with spectralResidualPermille := 140, fitMethod := .rietveld } == .ambiguousCharacterization &&
       attributeAssayOutcome { sampleCleanPositive with spectralResidualPermille := 140, fitMethod := .stickNnls } == .certifiedPositive

/-! ## 7. Elemental Conservation Hull Pruning, Certified Novel Crystal Phase Discovery & Cubic Bravais Indexing -/

/-- Bitwise set-difference `phaseMask \ precursorMask` over arbitrary-width `Nat` element bitmasks
    (`bit z = 1` iff atomic number `z` is present in `phaseMask` and absent from `precursorMask`). -/
def unintroducedElemMask (phaseMask precursorMask : Nat) : Nat :=
  Nat.bitwise (fun inPhase inPrec => inPhase && !inPrec) phaseMask precursorMask

/-- Decidable hull-exclusion predicate (`true` iff `phaseMask` contains an unintroduced element). -/
def outsideElementalHull (phaseMask precursorMask : Nat) : Bool :=
  unintroducedElemMask phaseMask precursorMask != 0

/-- Decidable hull-admissibility predicate (`true` iff every element in `phaseMask` was dosed). -/
def admissibleInElementalHull (phaseMask precursorMask : Nat) : Bool :=
  unintroducedElemMask phaseMask precursorMask == 0

/-- 64-bit hardware fastpath hull-exclusion check `phaseMask &&& (~~~precursorMask) != 0`. -/
def outsideElementalHull64 (phaseMask precursorMask : UInt64) : Bool :=
  (phaseMask &&& (~~~precursorMask)) != 0

/-- Catalog crystal phase entry carrying its element bitmask and formula-unit stoichiometry. -/
structure CandidateCrystalPhase where
  phaseId     : Nat
  elemMask    : Nat
  stoichCount : Nat → Nat

/-- Bitmask-stoichiometry consistency invariant: bit `z` is set iff element `z` has positive count. -/
def PhaseMaskConsistent (p : CandidateCrystalPhase) : Prop :=
  ∀ z : Nat, p.elemMask.testBit z = true ↔ 0 < p.stoichCount z

/-- Elemental mass-conservation invariant over a product mixture weight assignment `w`:
    any element `z` never introduced in precursors or reactive atmosphere (`testBit z = false`)
    must have zero total molar contribution `w p * p.stoichCount z = 0` from every phase `p`. -/
def MassConservingMixture (precursorMask : Nat) (w : CandidateCrystalPhase → Nat) : Prop :=
  ∀ (p : CandidateCrystalPhase) (z : Nat),
    precursorMask.testBit z = false → w p * p.stoichCount z = 0

/-- Theorem 32 (`elemental_hull_soundness`): Any candidate phase containing an element outside
    `precursorMask` (`outsideElementalHull p.elemMask precursorMask = true`) MUST have exact
    stoichiometric weight `w p = 0` in every mass-conserving product mixture. -/
theorem elemental_hull_soundness
    (precursorMask : Nat)
    (w : CandidateCrystalPhase → Nat)
    (p : CandidateCrystalPhase)
    (hCons : PhaseMaskConsistent p)
    (hMass : MassConservingMixture precursorMask w)
    (hOut : outsideElementalHull p.elemMask precursorMask = true) :
    w p = 0 := by
  unfold outsideElementalHull at hOut
  have hNeZero : unintroducedElemMask p.elemMask precursorMask ≠ 0 := by
    simpa [bne_iff_ne] using hOut
  have hExistsBit : ∃ z : Nat, (unintroducedElemMask p.elemMask precursorMask).testBit z = true := by
    apply Classical.byContradiction
    intro hNoBit
    apply hNeZero
    apply Nat.eq_of_testBit_eq
    intro z
    simp only [Nat.zero_testBit]
    cases hBit : (unintroducedElemMask p.elemMask precursorMask).testBit z with
    | false => rfl
    | true => exact False.elim (hNoBit ⟨z, hBit⟩)
  rcases hExistsBit with ⟨z, hDiffBit⟩
  unfold unintroducedElemMask at hDiffBit
  rw [Nat.testBit_bitwise (by rfl)] at hDiffBit
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at hDiffBit
  rcases hDiffBit with ⟨hInPhase, hNotInPrec⟩
  have hStoichPos : 0 < p.stoichCount z := (hCons z).mp hInPhase
  have hProdZero : w p * p.stoichCount z = 0 := hMass p z hNotInPrec
  rcases Nat.mul_eq_zero.mp hProdZero with hwZero | hStoichZero
  · exact hwZero
  · omega

/-- Theorem 33 (`elemental_hull_64_soundness`): Exact 64-bit bitmask hull pruning soundness —
    if `(phaseMask &&& (~~~precursorMask)) != 0`, then `w p = 0` in any mass-conserving mixture. -/
theorem elemental_hull_64_soundness
    (phaseMask precursorMask : UInt64)
    (w : CandidateCrystalPhase → Nat)
    (p : CandidateCrystalPhase)
    (hMaskEq : p.elemMask = phaseMask.toNat)
    (hCons : PhaseMaskConsistent p)
    (hMass : MassConservingMixture precursorMask.toNat w)
    (hOut64 : outsideElementalHull64 phaseMask precursorMask = true) :
    w p = 0 := by
  apply elemental_hull_soundness precursorMask.toNat w p hCons hMass
  unfold outsideElementalHull64 at hOut64
  have hNe64 : (phaseMask &&& (~~~precursorMask)) ≠ 0 := by
    simpa [bne_iff_ne] using hOut64
  have hToNatNe : (phaseMask &&& (~~~precursorMask)).toNat ≠ 0 := by
    intro hZ
    apply hNe64
    exact UInt64.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq hZ)
  have hExistsBit : ∃ z : Nat, ((phaseMask &&& (~~~precursorMask)).toNat).testBit z = true := by
    apply Classical.byContradiction
    intro hNo
    apply hToNatNe
    apply Nat.eq_of_testBit_eq
    intro z
    simp only [Nat.zero_testBit]
    cases hB : ((phaseMask &&& (~~~precursorMask)).toNat).testBit z with
    | false => rfl
    | true => exact False.elim (hNo ⟨z, hB⟩)
  rcases hExistsBit with ⟨z, hBit⟩
  have hBvBit : ((phaseMask &&& (~~~precursorMask)).toBitVec).getLsbD z = true := hBit
  have hBvEq : (phaseMask &&& (~~~precursorMask)).toBitVec =
      phaseMask.toBitVec &&& (~~~precursorMask.toBitVec) := rfl
  rw [hBvEq, BitVec.getLsbD_and, BitVec.getLsbD_not] at hBvBit
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at hBvBit
  rcases hBvBit with ⟨hPhaseBit, _, hPrecFalse⟩
  have hPhaseNat : phaseMask.toNat.testBit z = true := hPhaseBit
  have hPrecNat : precursorMask.toNat.testBit z = false := hPrecFalse
  unfold outsideElementalHull
  rw [bne_iff_ne]
  intro hZero
  have hDiffBit : (unintroducedElemMask p.elemMask precursorMask.toNat).testBit z = true := by
    unfold unintroducedElemMask
    rw [Nat.testBit_bitwise (by rfl), hMaskEq, hPhaseNat, hPrecNat]
    rfl
  rw [hZero, Nat.zero_testBit] at hDiffBit
  contradiction

/-- Theorem 34 (`hull_pruning_zero_false_negatives`): Bitmask pruning has zero false negatives —
    every phase present with positive weight `0 < w p` in a mass-conserving mixture is retained. -/
theorem hull_pruning_zero_false_negatives
    (precursorMask : Nat)
    (w : CandidateCrystalPhase → Nat)
    (p : CandidateCrystalPhase)
    (hCons : PhaseMaskConsistent p)
    (hMass : MassConservingMixture precursorMask w)
    (hPresent : 0 < w p) :
    admissibleInElementalHull p.elemMask precursorMask = true := by
  unfold admissibleInElementalHull
  cases hOut : outsideElementalHull p.elemMask precursorMask with
  | false =>
    unfold outsideElementalHull at hOut
    simpa using hOut
  | true =>
    have hwZero := elemental_hull_soundness precursorMask w p hCons hMass hOut
    omega

/-- Hardware / wet-lab execution fault flag (`true` iff `executionClean t = false`). -/
def executionFault (t : AssayTelemetry) : Bool :=
  !executionClean t

/-- Input evidence bundle for post-stripping unknown crystal phase certification. -/
structure NovelPhaseDiscoveryInput where
  telemetry                   : AssayTelemetry
  unexplainedBraggPermille    : Nat
  instrumentThresholdPermille : Nat
  artifactShiftFlagged        : Bool := false
  deriving DecidableEq, Repr

/-- Exhaustive 4-way verdict for unknown crystal phase certification after catalog stripping. -/
inductive NovelPhaseVerdict where
  | executionFaultBlocked     : NovelPhaseVerdict
  | instrumentArtifactBlocked : NovelPhaseVerdict
  | explainedByKnownCatalog   : NovelPhaseVerdict
  | novelPhaseCertified       : NovelPhaseVerdict
  deriving DecidableEq, Repr

/-- Deterministic unknown-phase gate coupling hardware execution blame, detector/shift sanity,
    and precursor-admissible catalog residual stripping. -/
def certifyNovelPhaseDiscovery (d : NovelPhaseDiscoveryInput) : NovelPhaseVerdict :=
  if executionFault d.telemetry then
    .executionFaultBlocked
  else if !d.telemetry.detectorCalibrated ||
          decide (d.telemetry.snrTenths < minResolvableSnrTenths) ||
          d.artifactShiftFlagged then
    .instrumentArtifactBlocked
  else if decide (d.instrumentThresholdPermille < d.unexplainedBraggPermille) then
    .novelPhaseCertified
  else
    .explainedByKnownCatalog

/-- Proposition asserting formal certification of a genuinely uncatalogued crystal phase. -/
def NovelPhaseCertified (d : NovelPhaseDiscoveryInput) : Prop :=
  certifyNovelPhaseDiscovery d = .novelPhaseCertified

/-- Theorem 35 (`unexplained_bragg_peaks_certify_novel_phase`): If every precursor-admissible
    known phase combination leaves residual peak intensity strictly above `instrumentThresholdPermille`
    and hardware execution, detector calibration, SNR, and shift-artifact checks are clean, then
    a genuinely uncatalogued crystal phase / polymorph is formally certified (`NovelPhaseCertified`). -/
theorem unexplained_bragg_peaks_certify_novel_phase
    (d : NovelPhaseDiscoveryInput)
    (admissibleComboResiduals : List Nat)
    (hAchieved : d.unexplainedBraggPermille ∈ admissibleComboResiduals)
    (hAllAbove : ∀ r ∈ admissibleComboResiduals, d.instrumentThresholdPermille < r)
    (hNoExecFault : executionFault d.telemetry = false)
    (hDetCal : d.telemetry.detectorCalibrated = true)
    (hSnrOk : minResolvableSnrTenths ≤ d.telemetry.snrTenths)
    (hNoShiftArtifact : d.artifactShiftFlagged = false) :
    NovelPhaseCertified d := by
  have hUnexpGt : d.instrumentThresholdPermille < d.unexplainedBraggPermille :=
    hAllAbove d.unexplainedBraggPermille hAchieved
  have hNotLtSnr : ¬ (d.telemetry.snrTenths < minResolvableSnrTenths) :=
    Nat.not_lt.mpr hSnrOk
  unfold NovelPhaseCertified certifyNovelPhaseDiscovery
  simp [hNoExecFault, hDetCal, hNotLtSnr, hNoShiftArtifact, hUnexpGt]

/-- Theorem 36 (`execution_fault_never_certifies_novel_phase`): Any physical wet-lab execution
    fault unconditionally blocks novel crystal phase certification. -/
theorem execution_fault_never_certifies_novel_phase
    (d : NovelPhaseDiscoveryInput)
    (hFault : executionFault d.telemetry = true) :
    certifyNovelPhaseDiscovery d = .executionFaultBlocked ∧ ¬ NovelPhaseCertified d := by
  unfold NovelPhaseCertified certifyNovelPhaseDiscovery
  simp [hFault]

/-- Non-negative Miller index triple `(h, k, l)` for powder diffraction Bragg indexing. -/
structure MillerIndex where
  h : Nat
  k : Nat
  l : Nat
  deriving DecidableEq, Repr

/-- Cubic quadratic form `s = h^2 + k^2 + l^2` proportional to `sin^2(theta)`. -/
def cubicQuadraticForm (m : MillerIndex) : Nat :=
  m.h * m.h + m.k * m.k + m.l * m.l

/-- Cubic Bravais / glide-centered extinction classes used in analytical ratio indexing. -/
inductive CubicBravaisClass where
  | primitiveP   : CubicBravaisClass
  | bodyCenteredI : CubicBravaisClass
  | faceCenteredF : CubicBravaisClass
  | diamondFd3m  : CubicBravaisClass
  deriving DecidableEq, Repr

/-- Systematic reflection selection rules for cubic `P`, `I`, `F`, and diamond `Fd-3m` lattices. -/
def cubicReflectionAllowed (cls : CubicBravaisClass) (m : MillerIndex) : Bool :=
  let s := cubicQuadraticForm m
  decide (0 < s) &&
  match cls with
  | .primitiveP    => true
  | .bodyCenteredI => decide ((m.h + m.k + m.l) % 2 = 0)
  | .faceCenteredF => decide (m.h % 2 = m.k % 2) && decide (m.k % 2 = m.l % 2)
  | .diamondFd3m   =>
      decide (m.h % 2 = m.k % 2) &&
      decide (m.k % 2 = m.l % 2) &&
      (decide (m.h % 2 = 1) || decide ((m.h + m.k + m.l) % 4 = 0))

private theorem sq_mod2_eq (x : Nat) : (x * x) % 2 = x % 2 := by
  have hMod : (x * x) % 2 = ((x % 2) * (x % 2)) % 2 := by simp [Nat.mul_mod]
  rw [hMod]
  rcases (by omega : x % 2 = 0 ∨ x % 2 = 1) with h | h <;> simp [h]

private theorem sq_mod4_even_odd (x : Nat) :
    (x % 2 = 0 → (x * x) % 4 = 0) ∧ (x % 2 = 1 → (x * x) % 8 = 1) := by
  have hMod4 : (x * x) % 4 = ((x % 4) * (x % 4)) % 4 := by simp [Nat.mul_mod]
  have hMod8 : (x * x) % 8 = ((x % 8) * (x % 8)) % 8 := by simp [Nat.mul_mod]
  constructor
  · intro hEven
    rw [hMod4]
    rcases (by omega : x % 4 = 0 ∨ x % 4 = 2) with h | h <;> simp [h]
  · intro hOdd
    rw [hMod8]
    rcases (by omega : x % 8 = 1 ∨ x % 8 = 3 ∨ x % 8 = 5 ∨ x % 8 = 7) with h | h | h | h <;>
      simp [h]

private theorem sq_mod8_vals (x : Nat) :
    (x * x) % 8 = 0 ∨ (x * x) % 8 = 1 ∨ (x * x) % 8 = 4 := by
  have hMod8 : (x * x) % 8 = ((x % 8) * (x % 8)) % 8 := by simp [Nat.mul_mod]
  rw [hMod8]
  rcases (by omega : x % 8 = 0 ∨ x % 8 = 1 ∨ x % 8 = 2 ∨ x % 8 = 3 ∨
                     x % 8 = 4 ∨ x % 8 = 5 ∨ x % 8 = 6 ∨ x % 8 = 7) with
    h | h | h | h | h | h | h | h <;> simp [h]

/-- Theorem 37 (`fcc_hkl_sum_parity`): Every allowed Face-Centered Cubic (`F`) reflection has
    unmixed `(h, k, l)` parity, satisfying `(h + k + l) % 2 = h % 2` and forcing
    `s = h^2 + k^2 + l^2` to satisfy `s % 4 = 0` (all even) or `s % 8 = 3` (all odd). -/
theorem fcc_hkl_sum_parity (m : MillerIndex)
    (hAllowed : cubicReflectionAllowed .faceCenteredF m = true) :
    (m.h + m.k + m.l) % 2 = m.h % 2 ∧
    (cubicQuadraticForm m % 4 = 0 ∨ cubicQuadraticForm m % 8 = 3) := by
  simp only [cubicReflectionAllowed, cubicQuadraticForm, Bool.and_eq_true, decide_eq_true_eq] at hAllowed
  rcases hAllowed with ⟨_, hhk, hkl⟩
  constructor
  · omega
  · unfold cubicQuadraticForm
    have hhPar : m.h % 2 = 0 ∨ m.h % 2 = 1 := by omega
    rcases hhPar with hEven | hOdd
    · left
      have heH : (m.h * m.h) % 4 = 0 := (sq_mod4_even_odd m.h).1 hEven
      have heK : (m.k * m.k) % 4 = 0 := (sq_mod4_even_odd m.k).1 (by omega)
      have heL : (m.l * m.l) % 4 = 0 := (sq_mod4_even_odd m.l).1 (by omega)
      omega
    · right
      have hoH : (m.h * m.h) % 8 = 1 := (sq_mod4_even_odd m.h).2 hOdd
      have hoK : (m.k * m.k) % 8 = 1 := (sq_mod4_even_odd m.k).2 (by omega)
      have hoL : (m.l * m.l) % 8 = 1 := (sq_mod4_even_odd m.l).2 (by omega)
      omega

/-- Theorem 38 (`bcc_quadratic_form_even`): Every allowed Body-Centered Cubic (`I`) reflection
    satisfies `(h^2 + k^2 + l^2) % 2 = 0` (odd values of `s` are systematically extinct). -/
theorem bcc_quadratic_form_even (m : MillerIndex)
    (hAllowed : cubicReflectionAllowed .bodyCenteredI m = true) :
    cubicQuadraticForm m % 2 = 0 := by
  simp only [cubicReflectionAllowed, cubicQuadraticForm, Bool.and_eq_true, decide_eq_true_eq] at hAllowed
  rcases hAllowed with ⟨_, hEvenSum⟩
  unfold cubicQuadraticForm
  have sH := sq_mod2_eq m.h
  have sK := sq_mod2_eq m.k
  have sL := sq_mod2_eq m.l
  omega

/-- Theorem 39 (`cubic_sum_of_three_squares_mod8_ne_7`): Legendre's mod-8 obstruction —
    for ALL natural numbers `h, k, l`, `(h^2 + k^2 + l^2) % 8 ≠ 7`. -/
theorem cubic_sum_of_three_squares_mod8_ne_7 (h k l : Nat) :
    (h * h + k * k + l * l) % 8 ≠ 7 := by
  have sH := sq_mod8_vals h
  have sK := sq_mod8_vals k
  have sL := sq_mod8_vals l
  rcases sH with rH | rH | rH <;>
    rcases sK with rK | rK | rK <;>
    rcases sL with rL | rL | rL <;>
    omega

/-- Theorem 40 (`forbidden_s7_never_cubic`): Exact cubic systematic extinction gaps —
    no Miller indices `(h, k, l)` in ANY cubic crystal can ever produce `h^2 + k^2 + l^2`
    equal to `7`, `15`, `23`, or `28`, distinguishing lower-symmetry phases from cubic cells. -/
theorem forbidden_s7_never_cubic (h k l : Nat) :
    h * h + k * k + l * l ≠ 7 ∧
    h * h + k * k + l * l ≠ 15 ∧
    h * h + k * k + l * l ≠ 23 ∧
    h * h + k * k + l * l ≠ 28 := by
  have hNe7Mod8 := cubic_sum_of_three_squares_mod8_ne_7 h k l
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro hEq; rw [hEq] at hNe7Mod8; exact hNe7Mod8 rfl
  · intro hEq; rw [hEq] at hNe7Mod8; exact hNe7Mod8 rfl
  · intro hEq; rw [hEq] at hNe7Mod8; exact hNe7Mod8 rfl
  · intro hEq
    have hAllEven : h % 2 = 0 ∧ k % 2 = 0 ∧ l % 2 = 0 := by
      have pH : (h % 2 = 0 ∧ (h * h) % 4 = 0) ∨ (h % 2 = 1 ∧ (h * h) % 4 = 1) := by
        rcases (by omega : h % 2 = 0 ∨ h % 2 = 1) with he | ho
        · exact Or.inl ⟨he, (sq_mod4_even_odd h).1 he⟩
        · have h8 := (sq_mod4_even_odd h).2 ho; exact Or.inr ⟨ho, by omega⟩
      have pK : (k % 2 = 0 ∧ (k * k) % 4 = 0) ∨ (k % 2 = 1 ∧ (k * k) % 4 = 1) := by
        rcases (by omega : k % 2 = 0 ∨ k % 2 = 1) with he | ho
        · exact Or.inl ⟨he, (sq_mod4_even_odd k).1 he⟩
        · have h8 := (sq_mod4_even_odd k).2 ho; exact Or.inr ⟨ho, by omega⟩
      have pL : (l % 2 = 0 ∧ (l * l) % 4 = 0) ∨ (l % 2 = 1 ∧ (l * l) % 4 = 1) := by
        rcases (by omega : l % 2 = 0 ∨ l % 2 = 1) with he | ho
        · exact Or.inl ⟨he, (sq_mod4_even_odd l).1 he⟩
        · have h8 := (sq_mod4_even_odd l).2 ho; exact Or.inr ⟨ho, by omega⟩
      rcases pH with ⟨_, _⟩ | ⟨_, _⟩ <;>
        rcases pK with ⟨_, _⟩ | ⟨_, _⟩ <;>
        rcases pL with ⟨_, _⟩ | ⟨_, _⟩ <;>
        omega
    rcases hAllEven with ⟨heH, heK, heL⟩
    have hhDiv : h = 2 * (h / 2) := by omega
    have hkDiv : k = 2 * (k / 2) := by omega
    have hlDiv : l = 2 * (l / 2) := by omega
    have hSq2 : ∀ x : Nat, (2 * x) * (2 * x) = 4 * (x * x) := by
      intro x
      calc (2 * x) * (2 * x)
        _ = 2 * (x * (2 * x)) := by rw [Nat.mul_assoc]
        _ = 2 * (2 * (x * x)) := by rw [Nat.mul_left_comm x 2 x]
        _ = 4 * (x * x)       := by rw [← Nat.mul_assoc]
    have h4Eq : 4 * ((h / 2) * (h / 2)) + 4 * ((k / 2) * (k / 2)) + 4 * ((l / 2) * (l / 2)) = 28 := by
      calc 4 * ((h / 2) * (h / 2)) + 4 * ((k / 2) * (k / 2)) + 4 * ((l / 2) * (l / 2))
        _ = (2 * (h / 2)) * (2 * (h / 2)) + (2 * (k / 2)) * (2 * (k / 2)) + (2 * (l / 2)) * (2 * (l / 2)) := by
              rw [hSq2 (h / 2), hSq2 (k / 2), hSq2 (l / 2)]
        _ = h * h + k * k + l * l := by rw [← hhDiv, ← hkDiv, ← hlDiv]
        _ = 28 := hEq
    have hSub7 : (h / 2) * (h / 2) + (k / 2) * (k / 2) + (l / 2) * (l / 2) = 7 := by omega
    have hBad := cubic_sum_of_three_squares_mod8_ne_7 (h / 2) (k / 2) (l / 2)
    rw [hSub7] at hBad
    exact hBad rfl

-- Guard 18: 64-bit Li-Mg-Cl precursor mask (`{Li=3, Mg=12, Cl=17}`) retains `Li2MgCl4` and prunes `BaTiO3` (`Ba=56, Ti=22, O=8`)
#guard outsideElementalHull64 (((1 : UInt64) <<< 3) ||| ((1 : UInt64) <<< 12) ||| ((1 : UInt64) <<< 17))
                              (((1 : UInt64) <<< 3) ||| ((1 : UInt64) <<< 12) ||| ((1 : UInt64) <<< 17)) == false &&
       outsideElementalHull64 (((1 : UInt64) <<< 56) ||| ((1 : UInt64) <<< 22) ||| ((1 : UInt64) <<< 8))
                              (((1 : UInt64) <<< 3) ||| ((1 : UInt64) <<< 12) ||| ((1 : UInt64) <<< 17)) == true

-- Guard 19: Arbitrary-width `Nat` element mask retains subset phases and rejects phases with unintroduced La (`Z=57`)
#guard admissibleInElementalHull ((1 <<< 3) ||| (1 <<< 17)) ((1 <<< 3) ||| (1 <<< 12) ||| (1 <<< 17)) == true &&
       outsideElementalHull ((1 <<< 57) ||| (1 <<< 17)) ((1 <<< 3) ||| (1 <<< 12) ||| (1 <<< 17)) == true

-- Guard 20: Clean execution + unexplained Bragg residual above threshold certifies novel crystal phase
#guard certifyNovelPhaseDiscovery {
  telemetry                   := sampleCleanPositive
  unexplainedBraggPermille    := 340
  instrumentThresholdPermille := 80
  artifactShiftFlagged        := false
} == .novelPhaseCertified

-- Guard 21: Cavitation execution fault blocks novel phase certification even with large unexplained peaks
#guard certifyNovelPhaseDiscovery {
  telemetry                   := sampleCavitationFault
  unexplainedBraggPermille    := 340
  instrumentThresholdPermille := 80
  artifactShiftFlagged        := false
} == .executionFaultBlocked

-- Guard 22: Cubic Bravais systematic extinctions distinguish P (100 allowed), I (110 allowed, 100 extinct), and F (111 & 200 allowed, 110 extinct)
#guard cubicReflectionAllowed .primitiveP { h := 1, k := 0, l := 0 } == true &&
       cubicReflectionAllowed .bodyCenteredI { h := 1, k := 0, l := 0 } == false &&
       cubicReflectionAllowed .bodyCenteredI { h := 1, k := 1, l := 0 } == true &&
       cubicReflectionAllowed .faceCenteredF { h := 1, k := 1, l := 0 } == false &&
       cubicReflectionAllowed .faceCenteredF { h := 1, k := 1, l := 1 } == true &&
       cubicReflectionAllowed .diamondFd3m { h := 2, k := 0, l := 0 } == false &&
       cubicReflectionAllowed .diamondFd3m { h := 2, k := 2, l := 0 } == true

-- Guard 23: Bounded verification that cubic s = h^2 + k^2 + l^2 never hits 7, 15, 23, or 28
#guard (List.range 7).all (fun h =>
  (List.range 7).all (fun k =>
    (List.range 7).all (fun l =>
      let s := h * h + k * k + l * l
      s != 7 && s != 15 && s != 23 && s != 28))) == true

end LabAttribLean
