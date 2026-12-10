"""Learn-then-Test risk certificates for blame-gate thresholds (issue #23).

Each candidate gate configuration is a null hypothesis "risk > alpha".
Hoeffding-Bentkus p-values (Bates et al. 2021; Angelopoulos et al. 2021,
arXiv:2110.01052) are tested with fixed-sequence testing, from the strictest
configuration to the loosest, stopping at the first one that cannot be
rejected. Every rejected configuration has risk <= alpha with probability at
least 1 - delta (family-wise), and the least strict of them is returned.

The risk here is conditional on the gate's decision: the false-discovery
rate among certified positives, or the false-omission rate among certified
negatives. Conditional on how many cases a configuration certifies, its errors
are i.i.d. Bernoulli draws under exchangeability, so the binomial bound is
applied with ``n`` equal to that count.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence


def _kl_bernoulli(a: float, b: float) -> float:
    a = min(max(a, 0.0), 1.0)
    out = 0.0
    if a > 0.0:
        out += a * math.log(a / b)
    if a < 1.0:
        out += (1.0 - a) * math.log((1.0 - a) / (1.0 - b))
    return out


def _binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    total = 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    for i in range(k + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
    return min(1.0, total)


def hoeffding_bentkus_pvalue(errors: int, n: int, alpha: float) -> float:
    """p-value for H0: risk > alpha after ``errors`` mistakes in ``n`` Bernoulli trials."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if n <= 0:
        return 1.0
    if errors < 0 or errors > n:
        raise ValueError("errors must lie in [0, n]")
    r_hat = errors / n
    hoeff = math.exp(-n * _kl_bernoulli(min(r_hat, alpha), alpha))
    bentkus = math.e * _binom_cdf(int(math.ceil(n * r_hat)), n, alpha)
    return min(1.0, hoeff, bentkus)


def min_certifiable_alpha(n: int, delta: float, errors: int = 0, *, tol: float = 1e-6) -> float:
    """Smallest alpha whose HB p-value is <= delta for ``errors``/``n`` (1.0 if none)."""
    if n <= 0 or hoeffding_bentkus_pvalue(errors, n, 1.0 - 1e-9) > delta:
        return 1.0
    lo, hi = errors / n, 1.0 - 1e-9
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if mid > 0 and hoeffding_bentkus_pvalue(errors, n, mid) <= delta:
            hi = mid
        else:
            lo = mid
    return hi


@dataclass(frozen=True)
class GateCertificate:
    """Record of one LTT certification, suitable for storing next to ledger entries."""

    config: dict[str, float]
    alpha: float
    delta: float
    n_calibration: int
    n_decisions: int
    n_errors: int
    p_value: float
    risk_type: str  # "fdr_certified_positive" or "for_certified_negative"
    label_source: str
    n_configs_tested: int
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class LTTResult:
    certified: list[int]  # indices into configs, in testing order
    chosen: int | None
    p_values: list[float]
    certificate: GateCertificate | None


def calibrate_gate_ltt(
    configs: Sequence[dict[str, float]],
    decide: Callable[[dict[str, float], Any], bool | None],
    is_error: Callable[[Any], bool],
    cases: Sequence[Any],
    *,
    alpha: float,
    delta: float,
    risk_type: str,
    label_source: str,
    benefit: Callable[[dict[str, float]], float] | None = None,
) -> LTTResult:
    """Fixed-sequence LTT over ``configs`` ordered from strictest to loosest.

    ``decide(config, case)`` returns True when the gate makes the decision
    whose risk is controlled (e.g. certifies a positive), False/None
    otherwise; ``is_error(case)`` says whether that decision would be wrong.
    Configurations that make no decision on the calibration set are skipped
    (neither certified nor ending the sequence). The least strict certified
    configuration is chosen (or the one with the
    highest ``benefit`` among the certified prefix, if given).
    """
    p_vals: list[float] = []
    certified: list[int] = []
    stats: list[tuple[int, int]] = []
    for i, cfg in enumerate(configs):
        made = [c for c in cases if decide(cfg, c)]
        n, e = len(made), sum(1 for c in made if is_error(c))
        if n == 0:
            # No decisions: the conditional risk is undefined. Which configs make no decision
            # depends only on the gate inputs, not on labels, so skipping them keeps validity.
            p_vals.append(float("nan"))
            stats.append((0, 0))
            continue
        p = hoeffding_bentkus_pvalue(e, n, alpha)
        p_vals.append(p)
        stats.append((n, e))
        if p <= delta:
            certified.append(i)
        else:
            break
    for j in range(len(p_vals), len(configs)):
        p_vals.append(float("nan"))
    if not certified:
        return LTTResult([], None, p_vals, None)
    chosen = max(certified, key=lambda i: (benefit(configs[i]) if benefit else i))
    n, e = stats[chosen]
    cert = GateCertificate(
        config=dict(configs[chosen]), alpha=float(alpha), delta=float(delta), n_calibration=len(cases),
        n_decisions=n, n_errors=e, p_value=float(p_vals[chosen]), risk_type=risk_type,
        label_source=label_source, n_configs_tested=sum(1 for p in p_vals if p == p),
    )
    return LTTResult(certified, chosen, p_vals, cert)


__all__ = [
    "GateCertificate",
    "LTTResult",
    "calibrate_gate_ltt",
    "hoeffding_bentkus_pvalue",
    "min_certifiable_alpha",
]
