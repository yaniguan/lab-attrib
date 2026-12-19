"""Multi-hypothesis phase search ahead of the identifiability gate (issue #22).

The single-fit gate cannot tell "two phase sets explain this pattern equally well" apart from
"nothing explains it": both land in ``AMBIGUOUS_CHARACTERIZATION``. This module runs a bounded
best-first search over candidate phase subsets, refits each with the existing batched FISTA
non-negative solver, ranks them by a BIC-style score, and returns the top-k hypotheses plus a
``hypothesis_margin_permille`` telemetry field (the BIC gap between the best and second-best
phase set, squashed into permille). That margin feeds ``characterization_identifiable`` as the
fifth conjunct (mirrored in ``LabAttribLean.characterizationIdentifiable``): a small margin means
competing phase sets fit comparably, so the characterization is not uniquely identifiable.

CPU-only; scoped to patterns the caller already has in hand (the issue restricts the primary
metric to in-repo raw-pattern cases).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover - keeps the gate import numpy-free
    np = None  # type: ignore[assignment]  # runtime search raises below if used

from .blame import AssayTelemetry, SpectralFitMethod
from .deconvolution import deconvolve_batch_fista


@dataclass(frozen=True)
class PhaseHypothesis:
    """One candidate phase subset and its refined non-negative fit."""

    phases: tuple[int, ...]
    weights: tuple[float, ...]
    sse: float
    bic: float
    n_params: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "phases": list(self.phases),
            "weights": [round(w, 8) for w in self.weights],
            "sse": round(self.sse, 12),
            "bic": round(self.bic, 8),
            "n_params": self.n_params,
        }


@dataclass(frozen=True)
class MultiHypothesisResult:
    """Ranked top-k phase hypotheses with the identifiability margin in permille."""

    hypotheses: tuple[PhaseHypothesis, ...]
    hypothesis_margin_permille: int
    n_evaluated: int
    n_points: int

    @property
    def best(self) -> PhaseHypothesis:
        return self.hypotheses[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_margin_permille": self.hypothesis_margin_permille,
            "n_evaluated": self.n_evaluated,
            "n_points": self.n_points,
            "hypotheses": [h.to_dict() for h in self.hypotheses],
        }


def bic_score(sse: float, n_points: int, n_params: int) -> float:
    """Gaussian-likelihood BIC: ``N*ln(SSE/N) + k*ln(N)`` (lower is better)."""
    if n_points <= 0:
        raise ValueError("n_points must be positive")
    mean_sse = max(float(sse), 1e-300) / n_points
    return n_points * math.log(mean_sse) + n_params * math.log(n_points)


def _as_matrix(dictionary: Any) -> np.ndarray:
    d = np.asarray(dictionary, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError("dictionary must be a 2D array of shape (N, K)")
    return d


def _fit_subset(
    pattern: np.ndarray,
    dictionary: np.ndarray,
    subset: tuple[int, ...],
    *,
    l2_alpha: float,
    backend: str,
) -> tuple[tuple[float, ...], float]:
    sub = dictionary[:, list(subset)]
    res = deconvolve_batch_fista(
        pattern[None, :], sub, l2_alpha=l2_alpha, backend=backend
    )
    weights = tuple(float(w) for w in np.asarray(res.weights, dtype=np.float64)[0])
    sse = float(res.mse_per_spectrum[0]) * pattern.shape[0]
    return weights, sse


def multi_hypothesis_phase_search(
    pattern: Sequence[float],
    dictionary: Any,
    *,
    max_phases: int = 3,
    beam_width: int = 6,
    top_k: int = 5,
    l2_alpha: float = 1e-9,
    margin_scale: float | None = None,
    backend: str = "auto",
) -> MultiHypothesisResult:
    """Bounded best-first subset search ranked by BIC, with a permille identifiability margin.

    Parameters
    ----------
    pattern: observed 1D spectrum of length ``N``.
    dictionary: reference basis ``D`` of shape ``(N, K)``; column ``j`` is candidate phase ``j``.
    max_phases: largest subset size to consider.
    beam_width: candidates kept per search level (best-first beam).
    top_k: hypotheses returned, ranked by BIC ascending.
    margin_scale: BIC-gap scale for the permille squash; defaults to ``ln(N)`` (one extra-parameter
        penalty maps to ~632 permille).
    """
    if np is None:  # pragma: no cover - exercised only in numpy-free installs
        raise RuntimeError(
            "multi_hypothesis_phase_search needs numpy; install the 'accel' extra"
        )
    y = np.asarray(pattern, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("pattern must be 1D")
    d = _as_matrix(dictionary)
    n_points, n_phases = d.shape
    if d.shape[0] != y.shape[0]:
        raise ValueError("pattern length must equal dictionary row count N")
    if n_phases == 0:
        raise ValueError("dictionary must have at least one phase column")
    if max_phases < 1:
        raise ValueError("max_phases must be >= 1")
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    max_phases = min(max_phases, n_phases)

    evaluated: dict[tuple[int, ...], PhaseHypothesis] = {}

    def _evaluate(subset: tuple[int, ...]) -> PhaseHypothesis:
        key = tuple(sorted(subset))
        if key in evaluated:
            return evaluated[key]
        weights, sse = _fit_subset(y, d, key, l2_alpha=l2_alpha, backend=backend)
        # Effective parameters: phases whose refined weight is non-negligible.
        n_active = sum(1 for w in weights if w > 1e-9) or 1
        hyp = PhaseHypothesis(
            phases=key, weights=weights, sse=sse,
            bic=bic_score(sse, n_points, n_active), n_params=n_active,
        )
        evaluated[key] = hyp
        return hyp

    # Level 1: all singletons.
    level = [_evaluate((j,)) for j in range(n_phases)]
    level.sort(key=lambda h: h.bic)
    beam = level[:beam_width]

    # Levels 2..max_phases: expand each beam subset by one unused phase.
    for _ in range(2, max_phases + 1):
        children: list[PhaseHypothesis] = []
        seen: set[tuple[int, ...]] = set()
        for parent in beam:
            for j in range(n_phases):
                if j in parent.phases:
                    continue
                key = tuple(sorted(parent.phases + (j,)))
                if key in seen:
                    continue
                seen.add(key)
                children.append(_evaluate(key))
        if not children:
            break
        children.sort(key=lambda h: h.bic)
        beam = children[:beam_width]

    raw_ranked = sorted(evaluated.values(), key=lambda h: (h.bic, len(h.phases), h.phases))
    ranked: list[PhaseHypothesis] = []
    seen_active: set[tuple[int, ...]] = set()
    for hyp in raw_ranked:
        active_key = tuple(p_idx for p_idx, w in zip(hyp.phases, hyp.weights) if w > 1e-9)
        if active_key not in seen_active:
            seen_active.add(active_key)
            ranked.append(hyp)
    top = tuple(ranked[:top_k])

    scale = margin_scale if margin_scale is not None else math.log(n_points)
    scale = scale if scale > 0 else 1.0
    if len(ranked) >= 2:
        delta = max(0.0, ranked[1].bic - ranked[0].bic)
        margin_permille = int(round(1000.0 * (1.0 - math.exp(-delta / scale))))
    else:
        margin_permille = 1000
    margin_permille = max(0, min(1000, margin_permille))

    return MultiHypothesisResult(
        hypotheses=top,
        hypothesis_margin_permille=margin_permille,
        n_evaluated=len(evaluated),
        n_points=n_points,
    )


def telemetry_with_margin(
    base: AssayTelemetry,
    margin_permille: int,
) -> AssayTelemetry:
    """Return a copy of ``base`` carrying the multi-hypothesis identifiability margin."""
    from dataclasses import replace

    return replace(base, hypothesis_margin_permille=int(margin_permille))


def resolve_multi_hypothesis(
    pattern: Sequence[float],
    dictionary: Any,
    *,
    base_telemetry: AssayTelemetry | None = None,
    fit_method: SpectralFitMethod | str = SpectralFitMethod.STICK_NNLS,
    **search_kwargs: Any,
) -> tuple[MultiHypothesisResult, AssayTelemetry]:
    """Run the search and lift its margin into telemetry for the identifiability gate.

    When ``base_telemetry`` is given, only its ``hypothesis_margin_permille`` is overwritten, so
    the margin can gate an otherwise-clean run. Otherwise a minimal clean telemetry is built with
    the search margin, leaving the other analytical fields at their passing defaults.
    """
    result = multi_hypothesis_phase_search(pattern, dictionary, **search_kwargs)
    if base_telemetry is not None:
        telemetry = telemetry_with_margin(base_telemetry, result.hypothesis_margin_permille)
    else:
        telemetry = AssayTelemetry(
            dispense_error_permille=0,
            aspiration_clean=True,
            incubation_window_clean=True,
            seal_intact=True,
            positive_control_passed=True,
            blank_uncontaminated=True,
            detector_calibrated=True,
            precursor_overlap_permille=0,
            spectral_residual_permille=0,
            snr_tenths=100,
            target_signal_present=True,
            fit_method=fit_method,
            hypothesis_margin_permille=result.hypothesis_margin_permille,
        )
    return result, telemetry
