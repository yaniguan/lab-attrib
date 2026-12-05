"""Formal Unknown Crystal Phase Discovery & Analytical Bravais Ratio Indexer.

Implements the 3-stage post-execution unknown crystal phase discovery pipeline
mirrored 1-to-1 with Section 7 of `lean/LabAttribLean.lean`:

1. **Stage 1 — 64-Bit Elemental Bitmask Hull Filter (`< 50 us` on 100,000+ phases)**:
   Encodes dosed precursors + reactive atmosphere into a 64-bit hardware element
   mask (`precursor_mask_u64`) paired with an arbitrary-width 118-element IUPAC
   mask (`precursor_mask_nat`). Uses exact submask bucket lookup (`(sub - 1) & mask`)
   for low-arity chemical systems (`<= 12` elements) with vectorized `uint64`
   `(phase_mask & ~precursor_mask) == 0` fallback, guaranteeing zero false negatives
   under elemental mass conservation (`LabAttribLean.elemental_hull_soundness`,
   `LabAttribLean.hull_pruning_zero_false_negatives`).

2. **Stage 2 — Active-Set NNLS Known-Phase Stripping + Execution-Artifact Guard**:
   Enforces physical wet-lab execution blame (`execution_clean` -> blocks dosing
   and cavitation faults via `LabAttribLean.execution_fault_never_certifies_novel_phase`)
   and sample-displacement / zero-point shift elimination (`instrument_shift`) before
   certifying unexplained residual Bragg peaks (`LabAttribLean.unexplained_bragg_peaks_certify_novel_phase`).

3. **Stage 3 — Analytical `sin^2(theta_i) / sin^2(theta_j)` Rational Ratio &
   Systematic-Extinction Indexer + `Try-Again@5` Space-Group Hypothesis Refinement**:
   Indexes residual Bragg reflections across `cubic_P` (`Pm-3m`), `cubic_I` (`Im-3m`),
   `cubic_F` (`Fm-3m`), `cubic_Fd-3m` (`Fd-3m` diamond/spinel glide), `tetragonal_P`
   (`P4/mmm`), `tetragonal_I` (`I4/mmm`), and `hexagonal_P` (`P6/mmm`) directly from
   analytical rational ratios and 2x2 Hesse-Lipson determinants, enforcing formal
   systematic extinctions (`LabAttribLean.fcc_hkl_sum_parity`,
   `LabAttribLean.bcc_quadratic_form_even`, `LabAttribLean.forbidden_s7_never_cubic`).

Zero-dependency Python 3.10+ stdlib core with optional `numpy` fastpath.
CLI entrypoint: `python -m lab_attrib.formal_phase_discovery`.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

from lab_attrib.blame import (
    MIN_RESOLVABLE_SNR_TENTHS,
    AssayTelemetry,
    execution_clean,
)
from lab_attrib.xrd_deconvolve import (
    _catmull_rom_warp,
    _solve_nnls_numpy,
    _solve_nnls_stdlib,
    build_gaussian_spectrum,
)

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _np = None

# Cu K-alpha1 X-ray wavelength in Angstroms
CU_KALPHA1_WAVELENGTH_ANGSTROM: float = 1.54056

# 118 IUPAC chemical symbols (1-indexed by atomic number Z = 1..118)
IUPAC_ELEMENTS: tuple[str, ...] = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)

ATOMIC_NUMBER_BY_SYMBOL: dict[str, int] = {
    sym: idx + 1 for idx, sym in enumerate(IUPAC_ELEMENTS)
}

# Bijective 64-lane hardware bitmask assignment covering the 64 most common
# inorganic solid-state, halide, oxide, chalcogenide, pnictide, and metal elements.
PRIMARY_64_ELEMENTS: tuple[str, ...] = (
    "H", "Li", "Be", "B", "C", "N", "O", "F",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "K",
    "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co",
    "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Ru", "Rh",
    "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",
    "Cs", "Ba", "La", "Ce", "Nd", "Sm", "Eu", "Gd",
    "Yb", "Hf", "Ta", "W", "Re", "Pt", "Au", "Bi",
)

BIT64_LANE_BY_SYMBOL: dict[str, int] = {
    sym: lane for lane, sym in enumerate(PRIMARY_64_ELEMENTS)
}

_UINT64_MASK: int = (1 << 64) - 1
_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")

FORBIDDEN_CUBIC_S_VALUES: frozenset[int] = frozenset(
    s
    for s in range(1, 96)
    if (
        (s // (4 ** (0 if s % 4 != 0 else (1 if (s // 4) % 4 != 0 else (2 if (s // 16) % 4 != 0 else 3)))))
        % 8
        == 7
    )
)


def is_forbidden_cubic_s(s: int) -> bool:
    """Return `True` iff `s = 4^a (8b + 7)` cannot be written as `h^2 + k^2 + l^2`."""
    if s <= 0:
        return True
    rem = int(s)
    while rem % 4 == 0:
        rem //= 4
    return (rem % 8) == 7


def parse_formula_elements(formula: str | Sequence[str]) -> tuple[str, ...]:
    """Parse chemical symbols from a formula string (e.g. `'Li2MgCl4'`) or symbol list."""
    if not isinstance(formula, str):
        symbols: list[str] = []
        seen: set[str] = set()
        for tok in formula:
            sym = str(tok).strip()
            if sym not in ATOMIC_NUMBER_BY_SYMBOL:
                raise ValueError(f"Unknown IUPAC chemical symbol: {sym!r}")
            if sym not in seen:
                seen.add(sym)
                symbols.append(sym)
        if not symbols:
            raise ValueError("Element collection must be non-empty")
        return tuple(symbols)

    cleaned = formula.strip()
    if not cleaned:
        raise ValueError("Chemical formula must be non-empty")
    # Strip parentheses / hydrate dots while preserving element tokens
    stripped = re.sub(r"[()\[\]{}·.\s\-+]", "", cleaned)
    matches = list(_FORMULA_TOKEN_RE.finditer(stripped))
    if not matches or "".join(m.group(0) for m in matches) != stripped:
        raise ValueError(f"Malformed chemical formula: {formula!r}")

    symbols = []
    seen = set()
    for m in matches:
        sym = m.group(1)
        qty_str = m.group(2)
        if sym not in ATOMIC_NUMBER_BY_SYMBOL:
            raise ValueError(f"Unknown IUPAC element {sym!r} in formula {formula!r}")
        qty = float(qty_str) if qty_str else 1.0
        if qty <= 0.0:
            continue
        if sym not in seen:
            seen.add(sym)
            symbols.append(sym)
    if not symbols:
        raise ValueError(f"Formula {formula!r} has zero positive-stoichiometry elements")
    return tuple(symbols)


def encode_element_masks(formula_or_elements: str | Sequence[str]) -> tuple[int, int]:
    """Return `(mask_u64, mask_nat)` for `formula_or_elements`.

    - `mask_u64`: 64-bit hardware lane mask (`0 <= mask_u64 < 2^64`). Any element outside
      `PRIMARY_64_ELEMENTS` sets overflow sentinel bit `63` only if needed, while exact
      verification uses `mask_nat` whenever non-primary transuranic/lanthanide elements appear.
    - `mask_nat`: Exact 118-element bitmask (`bit Z = 1` for atomic number `Z`), mirroring
      `LabAttribLean.unintroducedElemMask`.
    """
    symbols = parse_formula_elements(formula_or_elements)
    mask_u64 = 0
    mask_nat = 0
    for sym in symbols:
        z = ATOMIC_NUMBER_BY_SYMBOL[sym]
        mask_nat |= 1 << z
        lane = BIT64_LANE_BY_SYMBOL.get(sym)
        if lane is not None:
            mask_u64 |= 1 << lane
    return mask_u64, mask_nat


def outside_elemental_hull_u64(phase_mask_u64: int, precursor_mask_u64: int) -> bool:
    """Exact Python mirror of `LabAttribLean.outsideElementalHull64`."""
    inv_prec = (~int(precursor_mask_u64)) & _UINT64_MASK
    return ((int(phase_mask_u64) & inv_prec) != 0)


def outside_elemental_hull_nat(phase_mask_nat: int, precursor_mask_nat: int) -> bool:
    """Exact Python mirror of `LabAttribLean.outsideElementalHull`."""
    return (int(phase_mask_nat) & (~int(precursor_mask_nat))) != 0


class NovelPhaseVerdict(str, Enum):
    """Exact Python mirror of `LabAttribLean.NovelPhaseVerdict`."""

    EXECUTION_FAULT_BLOCKED = "EXECUTION_FAULT_BLOCKED"
    INSTRUMENT_ARTIFACT_BLOCKED = "INSTRUMENT_ARTIFACT_BLOCKED"
    EXPLAINED_BY_KNOWN_CATALOG = "EXPLAINED_BY_KNOWN_CATALOG"
    NOVEL_PHASE_CERTIFIED = "NOVEL_PHASE_CERTIFIED"


@dataclass(frozen=True)
class CatalogPhaseEntry:
    """Known reference crystal phase entry in a crystallography catalog."""

    phase_id: str
    formula: str
    elements: tuple[str, ...]
    elem_mask_u64: int
    elem_mask_nat: int
    bravais_class: str
    a_angstrom: float
    c_angstrom: float
    peaks_two_theta: tuple[tuple[float, float], ...]  # (two_theta_deg, rel_intensity)


class ElementalHullCatalog:
    """High-throughput crystallography phase catalog with `< 50 us` 64-bit bitmask hull pruning."""

    def __init__(self, entries: Sequence[CatalogPhaseEntry]) -> None:
        self.entries: tuple[CatalogPhaseEntry, ...] = tuple(entries)
        self.masks_u64: tuple[int, ...] = tuple(e.elem_mask_u64 for e in self.entries)
        self.masks_nat: tuple[int, ...] = tuple(e.elem_mask_nat for e in self.entries)
        self._np_masks_u64: Any = (
            _np.asarray(self.masks_u64, dtype=_np.uint64) if _np is not None else None
        )

        # Exact submask inverted index over `elem_mask_nat` for O(2^k) sub-50us hull lookup
        buckets: dict[int, list[int]] = {}
        u64_buckets: dict[int, list[int]] = {}
        has_non_primary = False
        for idx, entry in enumerate(self.entries):
            buckets.setdefault(entry.elem_mask_nat, []).append(idx)
            u64_buckets.setdefault(entry.elem_mask_u64, []).append(idx)
            if any(sym not in BIT64_LANE_BY_SYMBOL for sym in entry.elements):
                has_non_primary = True
        self._nat_buckets: dict[int, tuple[int, ...]] = {
            k: tuple(v) for k, v in buckets.items()
        }
        self._u64_buckets: dict[int, tuple[int, ...]] = {
            k: tuple(v) for k, v in u64_buckets.items()
        }
        self._all_primary_64: bool = not has_non_primary

    def __len__(self) -> int:
        return len(self.entries)

    def prune_admissible_indices(
        self,
        precursors_and_atmosphere: Sequence[str],
        *,
        mode: str = "auto",
        use_numpy: bool | None = None,
    ) -> tuple[list[int], float]:
        """Return `(admissible_indices, elapsed_us)` for phases inside the precursor elemental hull.

        Parameters
        ----------
        precursors_and_atmosphere:
            Chemical formulas or element symbols dosed into the vessel (plus reactive gas).
        mode:
            `"auto"` uses O(2^k) 64-bit submask enumeration when `k <= 12` dosed elements
            (`< 15 us` even on 500,000+ phases in pure stdlib!) and falls back to vectorized
            `uint64` bitwise scan when `k > 12`; `"vector_scan"` forces full-array bitwise scan.
        """
        combined_symbols: list[str] = []
        for item in precursors_and_atmosphere:
            combined_symbols.extend(parse_formula_elements(item))
        prec_u64, prec_nat = encode_element_masks(combined_symbols)
        all_in_primary = self._all_primary_64 and all(
            sym in BIT64_LANE_BY_SYMBOL for sym in combined_symbols
        )
        k_elems = prec_nat.bit_count()

        t0 = time.perf_counter_ns()
        if mode == "auto" and k_elems <= 12:
            matched: list[int] = []
            if all_in_primary:
                u64_map = self._u64_buckets
                sub = prec_u64
                while sub:
                    hit = u64_map.get(sub)
                    if hit is not None:
                        matched.extend(hit)
                    sub = (sub - 1) & prec_u64
            else:
                nat_map = self._nat_buckets
                sub = prec_nat
                while sub:
                    hit = nat_map.get(sub)
                    if hit is not None:
                        matched.extend(hit)
                    sub = (sub - 1) & prec_nat
            if len(matched) > 1:
                matched.sort()
        else:
            want_np = (_np is not None) if use_numpy is None else bool(use_numpy and _np is not None)
            if want_np and all_in_primary and self._np_masks_u64 is not None:
                inv_u64 = _np.uint64((~prec_u64) & _UINT64_MASK)
                matched = _np.flatnonzero((self._np_masks_u64 & inv_u64) == 0).tolist()
            elif all_in_primary:
                inv_py = (~prec_u64) & _UINT64_MASK
                matched = [
                    i for i, m in enumerate(self.masks_u64) if (m & inv_py) == 0
                ]
            else:
                inv_nat = ~prec_nat
                matched = [
                    i for i, m in enumerate(self.masks_nat) if (m & inv_nat) == 0
                ]
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        return matched, elapsed_us


# ---------------------------------------------------------------------------
# Crystallographic Powder Diffraction Physics & Systematic Extinction Tables
# ---------------------------------------------------------------------------


def cubic_reflection_allowed(bravais_class: str, h: int, k: int, l_idx: int) -> bool:
    """Exact Python mirror of `LabAttribLean.cubicReflectionAllowed`."""
    s = h * h + k * k + l_idx * l_idx
    if s <= 0:
        return False
    if bravais_class == "cubic_P":
        return True
    if bravais_class == "cubic_I":
        return ((h + k + l_idx) % 2) == 0
    if bravais_class == "cubic_F":
        return (h % 2 == k % 2) and (k % 2 == l_idx % 2)
    if bravais_class == "cubic_Fd-3m":
        same_parity = (h % 2 == k % 2) and (k % 2 == l_idx % 2)
        if not same_parity:
            return False
        # Diamond / spinel glide reflections: all odd, or all even with h + k + l == 4n
        return (h % 2 == 1) or (((h + k + l_idx) % 4) == 0)
    raise ValueError(f"Unsupported cubic Bravais class: {bravais_class!r}")


def _build_cubic_allowed_s_table(bravais_class: str, max_hkl: int = 8) -> tuple[tuple[int, tuple[int, int, int], int], ...]:
    """Return sorted `(s, canonical_hkl, multiplicity_proxy)` for a cubic Bravais class."""
    by_s: dict[int, tuple[tuple[int, int, int], int]] = {}
    for h in range(max_hkl, -1, -1):
        for k in range(h, -1, -1):
            for l_idx in range(k, -1, -1):
                if h == 0 and k == 0 and l_idx == 0:
                    continue
                if not cubic_reflection_allowed(bravais_class, h, k, l_idx):
                    continue
                s = h * h + k * k + l_idx * l_idx
                # Multiplicity weight proxy in cubic Oh point group
                nonzero = (1 if h > 0 else 0) + (1 if k > 0 else 0) + (1 if l_idx > 0 else 0)
                distinct = len({h, k, l_idx})
                mult = (2 ** nonzero) * (6 if distinct == 3 else (3 if distinct == 2 else 1))
                if s not in by_s:
                    by_s[s] = ((h, k, l_idx), mult)
                else:
                    prev_hkl, prev_mult = by_s[s]
                    by_s[s] = (prev_hkl, prev_mult + mult)
    return tuple((s, by_s[s][0], by_s[s][1]) for s in sorted(by_s))


CUBIC_ALLOWED_TABLES: dict[str, tuple[tuple[int, tuple[int, int, int], int], ...]] = {
    cls: _build_cubic_allowed_s_table(cls, max_hkl=8)
    for cls in ("cubic_P", "cubic_I", "cubic_F", "cubic_Fd-3m")
}

CUBIC_SORTED_S: dict[str, tuple[int, ...]] = {
    cls: tuple(row[0] for row in tbl)
    for cls, tbl in CUBIC_ALLOWED_TABLES.items()
}

_NP_CUBIC_S: dict[str, Any] = (
    {
        cls: _np.asarray(s_tup, dtype=_np.float64)
        for cls, s_tup in CUBIC_SORTED_S.items()
    }
    if _np is not None
    else {}
)


def _build_uniaxial_reflections(
    bravais_class: str,
    max_hk: int = 5,
    max_l: int = 6,
) -> tuple[tuple[int, int, tuple[int, int, int], int], ...]:
    """Return `(m_hk, l_sq, canonical_hkl, mult_proxy)` for tetragonal/hexagonal classes."""
    entries: dict[tuple[int, int], tuple[tuple[int, int, int], int]] = {}
    for h in range(max_hk, -1, -1):
        for k in range(h, -1, -1):
            for l_idx in range(0, max_l + 1):
                if h == 0 and k == 0 and l_idx == 0:
                    continue
                if bravais_class == "tetragonal_P":
                    m_hk = h * h + k * k
                elif bravais_class == "tetragonal_I":
                    if ((h + k + l_idx) % 2) != 0:
                        continue
                    m_hk = h * h + k * k
                elif bravais_class == "hexagonal_P":
                    m_hk = h * h + h * k + k * k
                else:
                    raise ValueError(f"Unsupported uniaxial class: {bravais_class!r}")
                l_sq = l_idx * l_idx
                mult = 2 * (2 if l_idx > 0 else 1) * (4 if h > 0 and k > 0 and h != k else 2)
                key = (m_hk, l_sq)
                if key not in entries:
                    entries[key] = ((h, k, l_idx), mult)
                else:
                    prev_hkl, prev_m = entries[key]
                    entries[key] = (prev_hkl, prev_m + mult)
    return tuple(
        (m_hk, l_sq, entries[(m_hk, l_sq)][0], entries[(m_hk, l_sq)][1])
        for (m_hk, l_sq) in sorted(entries)
    )


UNIAXIAL_ALLOWED_TABLES: dict[str, tuple[tuple[int, int, tuple[int, int, int], int], ...]] = {
    cls: _build_uniaxial_reflections(cls)
    for cls in ("tetragonal_P", "tetragonal_I", "hexagonal_P")
}

# Compact low-order reflection tables (`m_hk <= 16, l_sq <= 25`) for sub-millisecond Stage-3 indexing
UNIAXIAL_INDEXING_TABLES: dict[str, tuple[tuple[int, int, tuple[int, int, int], int], ...]] = {
    cls: tuple(row for row in tbl if row[0] <= 16 and row[1] <= 25)
    for cls, tbl in UNIAXIAL_ALLOWED_TABLES.items()
}

_NP_UNIAXIAL_M: dict[str, Any] = (
    {
        cls: _np.asarray([r[0] for r in tbl], dtype=_np.float64)
        for cls, tbl in UNIAXIAL_INDEXING_TABLES.items()
    }
    if _np is not None
    else {}
)
_NP_UNIAXIAL_L: dict[str, Any] = (
    {
        cls: _np.asarray([r[1] for r in tbl], dtype=_np.float64)
        for cls, tbl in UNIAXIAL_INDEXING_TABLES.items()
    }
    if _np is not None
    else {}
)

SPACE_GROUP_EXEMPLAR: dict[str, str] = {
    "cubic_P": "Pm-3m (No. 221)",
    "cubic_I": "Im-3m (No. 229)",
    "cubic_F": "Fm-3m (No. 225)",
    "cubic_Fd-3m": "Fd-3m (No. 227)",
    "tetragonal_P": "P4/mmm (No. 123)",
    "tetragonal_I": "I4/mmm (No. 139)",
    "hexagonal_P": "P6/mmm (No. 191)",
}


def simulate_bragg_peaks(
    bravais_class: str,
    a_angstrom: float,
    c_angstrom: float | None = None,
    *,
    wavelength: float = CU_KALPHA1_WAVELENGTH_ANGSTROM,
    two_theta_min: float = 10.0,
    two_theta_max: float = 85.0,
    max_peaks: int = 12,
) -> list[tuple[float, float, tuple[int, int, int]]]:
    """Compute `(two_theta_deg, relative_intensity, hkl)` Bragg peaks from lattice parameters."""
    if a_angstrom <= 0.0:
        raise ValueError("a_angstrom must be positive")
    c_val = a_angstrom if c_angstrom is None else float(c_angstrom)
    if c_val <= 0.0:
        raise ValueError("c_angstrom must be positive")

    raw_peaks: list[tuple[float, float, tuple[int, int, int]]] = []
    if bravais_class in CUBIC_ALLOWED_TABLES:
        inv_a2 = 1.0 / (a_angstrom * a_angstrom)
        for s, hkl, mult in CUBIC_ALLOWED_TABLES[bravais_class]:
            q_val = s * inv_a2
            sin_sq = 0.25 * wavelength * wavelength * q_val
            if sin_sq <= 0.0 or sin_sq >= 0.98:
                continue
            theta_rad = math.asin(math.sqrt(sin_sq))
            two_theta = 2.0 * math.degrees(theta_rad)
            if two_theta_min <= two_theta <= two_theta_max:
                # Lorentz-polarization * multiplicity * Debye-Waller decay
                lp = (1.0 + math.cos(2.0 * theta_rad) ** 2) / max(
                    1e-6, (math.sin(theta_rad) ** 2) * math.cos(theta_rad)
                )
                intensity = mult * lp * math.exp(-0.35 * q_val)
                raw_peaks.append((two_theta, intensity, hkl))
    elif bravais_class in UNIAXIAL_ALLOWED_TABLES:
        inv_a_term = (
            4.0 / (3.0 * a_angstrom * a_angstrom)
            if bravais_class == "hexagonal_P"
            else 1.0 / (a_angstrom * a_angstrom)
        )
        inv_c2 = 1.0 / (c_val * c_val)
        for m_hk, l_sq, hkl, mult in UNIAXIAL_ALLOWED_TABLES[bravais_class]:
            q_val = m_hk * inv_a_term + l_sq * inv_c2
            sin_sq = 0.25 * wavelength * wavelength * q_val
            if sin_sq <= 0.0 or sin_sq >= 0.98:
                continue
            theta_rad = math.asin(math.sqrt(sin_sq))
            two_theta = 2.0 * math.degrees(theta_rad)
            if two_theta_min <= two_theta <= two_theta_max:
                lp = (1.0 + math.cos(2.0 * theta_rad) ** 2) / max(
                    1e-6, (math.sin(theta_rad) ** 2) * math.cos(theta_rad)
                )
                intensity = mult * lp * math.exp(-0.35 * q_val)
                raw_peaks.append((two_theta, intensity, hkl))
    else:
        raise ValueError(f"Unknown bravais_class: {bravais_class!r}")

    raw_peaks.sort(key=lambda item: item[0])
    # Merge exact/accidental overlaps within 0.04 deg so observed peak count matches physical doublets
    merged: list[tuple[float, float, tuple[int, int, int]]] = []
    for tt, inten, hkl in raw_peaks:
        if merged and abs(tt - merged[-1][0]) < 0.04:
            p_tt, p_int, p_hkl = merged[-1]
            tot = p_int + inten
            w_tt = (p_tt * p_int + tt * inten) / tot
            merged[-1] = (w_tt, tot, p_hkl if p_int >= inten else hkl)
        else:
            merged.append((tt, inten, hkl))

    merged = merged[:max_peaks]
    if not merged:
        return []
    max_int = max(item[1] for item in merged)
    return [(tt, max(0.12, inten / max_int), hkl) for tt, inten, hkl in merged]


def render_phase_spectrum(
    two_theta_grid: Sequence[float],
    peaks_two_theta: Sequence[tuple[float, float]],
    *,
    peak_sigma_deg: float = 0.14,
    use_numpy: bool | None = None,
) -> list[float]:
    """Synthesize a normalized 1D powder XRD profile from `(two_theta_deg, rel_intensity)` peaks."""
    m = len(two_theta_grid)
    if m == 0:
        return []
    half_win = 5.5 * peak_sigma_deg
    inv_2s2 = -0.5 / (peak_sigma_deg * peak_sigma_deg)
    want_np = (_np is not None) if use_numpy is None else bool(use_numpy and _np is not None)
    if want_np and _np is not None:
        grid = _np.asarray(two_theta_grid, dtype=_np.float64)
        prof = _np.zeros(m, dtype=_np.float64)
        for center, height in peaks_two_theta:
            c_f = float(center)
            h_f = float(height)
            if h_f <= 0.0:
                continue
            lo = int(_np.searchsorted(grid, c_f - half_win, side="left"))
            hi = int(_np.searchsorted(grid, c_f + half_win, side="right"))
            if lo < hi:
                diff = grid[lo:hi] - c_f
                prof[lo:hi] += h_f * _np.exp(inv_2s2 * diff * diff)
        max_v = float(_np.max(prof))
        if max_v > 1e-12:
            prof /= max_v
        return [float(x) for x in prof.tolist()]

    prof_py = [0.0] * m
    for center, height in peaks_two_theta:
        c_f = float(center)
        h_f = float(height)
        if h_f <= 0.0:
            continue
        lo = bisect.bisect_left(two_theta_grid, c_f - half_win)
        hi = bisect.bisect_right(two_theta_grid, c_f + half_win)
        for idx in range(lo, hi):
            diff_v = float(two_theta_grid[idx]) - c_f
            prof_py[idx] += h_f * math.exp(inv_2s2 * diff_v * diff_v)
    max_v = max(prof_py)
    if max_v > 1e-12:
        inv_m = 1.0 / max_v
        return [v * inv_m for v in prof_py]
    return prof_py


# ---------------------------------------------------------------------------
# Stage 2 & Stage 3 Dataclasses and Algorithms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexedReflection:
    """Single residual Bragg peak matched to Miller indices `(h, k, l)`."""

    observed_two_theta_deg: float
    predicted_two_theta_deg: float
    observed_q: float
    predicted_q: float
    hkl: tuple[int, int, int]
    relative_intensity: float


@dataclass(frozen=True)
class TryAgainHypothesisRecord:
    """Audit record for one `Try-Again@5` space-group / unit-cell indexing hypothesis."""

    rank: int
    bravais_class: str
    space_group_exemplar: str
    a_angstrom: float
    c_angstrom: float
    zero_shift_deg: float
    indexed_peak_count: int
    total_peak_count: int
    missing_low_angle_reflections: int
    rms_delta_q: float
    de_wolff_m_score: float
    composite_score: float
    rejection_or_refinement_note: str


@dataclass(frozen=True)
class UnknownPhaseDiscoveryResult:
    """Complete proof-carrying result of Stages 1-3 unknown crystal phase discovery."""

    verdict: NovelPhaseVerdict
    novel_phase_certified: bool
    lean_theorem_tag: str
    catalog_size: int
    admissible_phase_count: int
    pruning_fraction: float
    stage1_hull_filter_us: float
    stage2_nnls_strip_ms: float
    stage3_indexing_ms: float
    unexplained_bragg_permille: int
    instrument_threshold_permille: int
    artifact_shift_flagged: bool
    fitted_known_phases: dict[str, float]
    residual_peaks_two_theta_deg: tuple[float, ...]
    indexed_bravais_class: str | None
    indexed_space_group: str | None
    indexed_a_angstrom: float | None
    indexed_c_angstrom: float | None
    de_wolff_m_score: float
    indexed_reflections: tuple[IndexedReflection, ...]
    try_again_top5: tuple[TryAgainHypothesisRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "novel_phase_certified": self.novel_phase_certified,
            "lean_theorem_tag": self.lean_theorem_tag,
            "catalog_size": self.catalog_size,
            "admissible_phase_count": self.admissible_phase_count,
            "pruning_fraction": round(self.pruning_fraction, 6),
            "stage1_hull_filter_us": round(self.stage1_hull_filter_us, 3),
            "stage2_nnls_strip_ms": round(self.stage2_nnls_strip_ms, 3),
            "stage3_indexing_ms": round(self.stage3_indexing_ms, 3),
            "unexplained_bragg_permille": self.unexplained_bragg_permille,
            "instrument_threshold_permille": self.instrument_threshold_permille,
            "artifact_shift_flagged": self.artifact_shift_flagged,
            "fitted_known_phases": {
                k: round(v, 5) for k, v in self.fitted_known_phases.items()
            },
            "residual_peaks_two_theta_deg": [
                round(p, 4) for p in self.residual_peaks_two_theta_deg
            ],
            "indexed_bravais_class": self.indexed_bravais_class,
            "indexed_space_group": self.indexed_space_group,
            "indexed_a_angstrom": (
                round(self.indexed_a_angstrom, 5)
                if self.indexed_a_angstrom is not None
                else None
            ),
            "indexed_c_angstrom": (
                round(self.indexed_c_angstrom, 5)
                if self.indexed_c_angstrom is not None
                else None
            ),
            "de_wolff_m_score": round(self.de_wolff_m_score, 2),
            "indexed_reflections": [
                {
                    "observed_two_theta_deg": round(r.observed_two_theta_deg, 4),
                    "predicted_two_theta_deg": round(r.predicted_two_theta_deg, 4),
                    "hkl": list(r.hkl),
                    "relative_intensity": round(r.relative_intensity, 4),
                }
                for r in self.indexed_reflections
            ],
            "try_again_top5": [
                {
                    "rank": rec.rank,
                    "bravais_class": rec.bravais_class,
                    "space_group_exemplar": rec.space_group_exemplar,
                    "a_angstrom": round(rec.a_angstrom, 5),
                    "c_angstrom": round(rec.c_angstrom, 5),
                    "indexed_peak_count": rec.indexed_peak_count,
                    "total_peak_count": rec.total_peak_count,
                    "missing_low_angle_reflections": rec.missing_low_angle_reflections,
                    "rms_delta_q": round(rec.rms_delta_q, 7),
                    "de_wolff_m_score": round(rec.de_wolff_m_score, 2),
                    "composite_score": round(rec.composite_score, 3),
                    "note": rec.rejection_or_refinement_note,
                }
                for rec in self.try_again_top5
            ],
        }


def extract_subbin_bragg_peaks(
    two_theta_grid: Sequence[float],
    residual_profile: Any,
    *,
    min_rel_prominence: float = 0.08,
    min_abs_height: float = 0.04,
    min_separation_deg: float = 0.28,
) -> list[tuple[float, float]]:
    """Extract `(two_theta_deg, height)` residual peaks via 3-point parabolic vertex interpolation."""
    m = len(residual_profile)
    if m < 5:
        return []
    max_val = float(_np.max(residual_profile)) if (_np is not None and isinstance(residual_profile, _np.ndarray)) else max(residual_profile)
    if max_val < min_abs_height:
        return []
    floor = max(min_abs_height, min_rel_prominence * max_val)

    candidates: list[tuple[float, float]] = []
    if _np is not None:
        r_arr = _np.asarray(residual_profile, dtype=_np.float64)
        c_mid = r_arr[2:-2]
        loc_mask = (
            (c_mid >= floor)
            & (c_mid >= r_arr[1:-3])
            & (c_mid > r_arr[3:-1])
            & (c_mid >= r_arr[:-4])
            & (c_mid >= r_arr[4:])
        )
        peak_indices = (_np.flatnonzero(loc_mask) + 2).tolist()
    else:
        peak_indices = [
            i
            for i in range(2, m - 2)
            if float(residual_profile[i]) >= floor
            and float(residual_profile[i]) >= float(residual_profile[i - 1])
            and float(residual_profile[i]) > float(residual_profile[i + 1])
            and float(residual_profile[i]) >= float(residual_profile[i - 2])
            and float(residual_profile[i]) >= float(residual_profile[i + 2])
        ]

    for i in peak_indices:
        yi = float(residual_profile[i])
        ym1 = float(residual_profile[i - 1])
        yp1 = float(residual_profile[i + 1])
        denom = ym1 - 2.0 * yi + yp1
        dx = float(two_theta_grid[i + 1] - two_theta_grid[i - 1]) * 0.5
        offset = 0.0
        peak_h = yi
        if abs(denom) > 1e-12:
            delta_bin = max(-0.5, min(0.5, 0.5 * (ym1 - yp1) / denom))
            offset = delta_bin * dx
            peak_h = max(yi, yi - 0.25 * (ym1 - yp1) * delta_bin)
        candidates.append((float(two_theta_grid[i]) + offset, peak_h))

    # Non-maximum suppression within `min_separation_deg`
    candidates.sort(key=lambda item: item[1], reverse=True)
    kept: list[tuple[float, float]] = []
    for center, height in candidates:
        if all(abs(center - prev_c) >= min_separation_deg for prev_c, _ in kept):
            kept.append((center, height))
    kept.sort(key=lambda item: item[0])
    if not kept:
        return []
    top_h = max(h for _, h in kept)
    return [(c, h / top_h) for c, h in kept]


def _two_theta_to_q(two_theta_deg: float, wavelength: float = CU_KALPHA1_WAVELENGTH_ANGSTROM) -> float:
    theta_rad = 0.5 * math.radians(two_theta_deg)
    s = math.sin(theta_rad)
    return 4.0 * s * s / (wavelength * wavelength)


def _q_to_two_theta(q_val: float, wavelength: float = CU_KALPHA1_WAVELENGTH_ANGSTROM) -> float:
    sin_sq = 0.25 * wavelength * wavelength * max(0.0, q_val)
    if sin_sq >= 0.999999:
        return 179.0
    return 2.0 * math.degrees(math.asin(math.sqrt(sin_sq)))


def _evaluate_cubic_hypothesis(
    bravais_class: str,
    inv_a2_init: float,
    obs_peaks: Sequence[tuple[float, float]],
    *,
    wavelength: float,
    two_theta_min: float,
    two_theta_max: float,
    q_tol: float = 0.0028,
) -> tuple[float, float, list[IndexedReflection], int, float, float, str]:
    """Refine a cubic `inv_a2 = 1/a^2` seed (+ tiny zero-shift) and compute De Wolff M score."""
    table = CUBIC_ALLOWED_TABLES[bravais_class]
    s_sorted = CUBIC_SORTED_S[bravais_class]
    n_tbl = len(s_sorted)
    n_obs = len(obs_peaks)

    def _nearest_cubic_row(target_s: float) -> tuple[int, tuple[int, int, int], int]:
        pos = bisect.bisect_left(s_sorted, target_s)
        if pos <= 0:
            return table[0]
        if pos >= n_tbl:
            return table[n_tbl - 1]
        if (target_s - s_sorted[pos - 1]) <= (s_sorted[pos] - target_s):
            return table[pos - 1]
        return table[pos]

    best_zero_deg = 0.0
    inv_a2 = inv_a2_init
    matched: list[IndexedReflection] = []

    # 2-round Try-Again polish over zero-point shift in {-0.02, 0.0, +0.02} deg if needed
    for zero_try in (0.0, -0.015, 0.015):
        q_obs_list = [_two_theta_to_q(tt - zero_try, wavelength) for tt, _ in obs_peaks]
        trial_inv_a2 = inv_a2_init
        for _ in range(2):
            num = 0.0
            den = 0.0
            inv_scale = 1.0 / max(1e-9, trial_inv_a2)
            for q_o, (_, rel_i) in zip(q_obs_list, obs_peaks):
                s_est = q_o * inv_scale
                s_round = int(round(s_est))
                # Enforce formal cubic forbidden s check (`LabAttribLean.forbidden_s7_never_cubic`)
                if is_forbidden_cubic_s(s_round):
                    continue
                best_row = _nearest_cubic_row(s_est)
                err = abs(best_row[0] * trial_inv_a2 - q_o)
                if err <= q_tol:
                    w = 0.5 + rel_i
                    num += w * best_row[0] * q_o
                    den += w * (best_row[0] ** 2)
            if den > 0.0:
                trial_inv_a2 = num / den

        cur_matched: list[IndexedReflection] = []
        used_s: set[int] = set()
        inv_scale_final = 1.0 / max(1e-9, trial_inv_a2)
        for (tt_o, rel_i), q_o in zip(obs_peaks, q_obs_list):
            best_row = _nearest_cubic_row(q_o * inv_scale_final)
            q_pred = best_row[0] * trial_inv_a2
            if abs(q_pred - q_o) <= q_tol:
                used_s.add(best_row[0])
                cur_matched.append(
                    IndexedReflection(
                        observed_two_theta_deg=tt_o,
                        predicted_two_theta_deg=_q_to_two_theta(q_pred, wavelength) + zero_try,
                        observed_q=q_o,
                        predicted_q=q_pred,
                        hkl=best_row[1],
                        relative_intensity=rel_i,
                    )
                )
        if len(cur_matched) > len(matched) or (
            len(cur_matched) == len(matched)
            and cur_matched
            and sum((r.observed_q - r.predicted_q) ** 2 for r in cur_matched)
            < sum((r.observed_q - r.predicted_q) ** 2 for r in matched)
        ):
            matched = cur_matched
            inv_a2 = trial_inv_a2
            best_zero_deg = zero_try
            if zero_try == 0.0:
                if len(cur_matched) == n_obs:
                    rms_check = math.sqrt(
                        sum((r.observed_q - r.predicted_q) ** 2 for r in cur_matched) / len(cur_matched)
                    )
                    if rms_check < 8e-4:
                        break
                elif len(cur_matched) < max(2, n_obs - 2):
                    # A 0.015 deg zero-point shift cannot rescue a completely mismatched symmetry class
                    break

    if inv_a2 <= 1e-6:
        return 0.0, 0.0, [], n_obs, 1.0, -1e6, "Invalid non-positive reciprocal lattice parameter"

    a_val = 1.0 / math.sqrt(inv_a2)
    if not (2.4 <= a_val <= 22.0) or not matched:
        return a_val, best_zero_deg, matched, n_obs, 1.0, -1e6, "Lattice constant outside physical bounds"

    max_obs_q = max(_two_theta_to_q(tt - best_zero_deg, wavelength) for tt, _ in obs_peaks)
    q_min_win = _two_theta_to_q(two_theta_min, wavelength)
    q_max_win = min(_two_theta_to_q(two_theta_max, wavelength), max_obs_q * 1.02)

    calc_in_range = [
        row[0]
        for row in table
        if q_min_win <= row[0] * inv_a2 <= q_max_win
    ]
    matched_s_set = {
        r.hkl[0] ** 2 + r.hkl[1] ** 2 + r.hkl[2] ** 2 for r in matched
    }
    # Count predicted low-angle reflections missing from observation (critical extinction check!)
    low_angle_calc = calc_in_range[: min(6, len(calc_in_range))]
    missing_low = sum(1 for s_val in low_angle_calc if s_val not in matched_s_set)

    mean_abs_dq = max(
        2.5e-5,
        sum(abs(r.observed_q - r.predicted_q) for r in matched) / len(matched),
    )
    rms_dq = math.sqrt(
        sum((r.observed_q - r.predicted_q) ** 2 for r in matched) / len(matched)
    )
    n_calc = max(1, len(calc_in_range))
    de_wolff_m = max_obs_q / (2.0 * mean_abs_dq * n_calc)
    frac_indexed = len(matched) / float(n_obs)

    # Parsimony-aware composite score: rewards 100% peak indexing, zero missing low-angle lines,
    # high De Wolff M_N, and 1-parameter cubic symmetry over 2-parameter uniaxial cells.
    composite = (
        220.0 * frac_indexed
        + min(120.0, de_wolff_m)
        - 42.0 * missing_low
        - 8.0 * max(0, n_calc - len(matched))
        + 18.0  # 1-DOF cubic parsimony bonus
    )
    note = (
        "Certified 100% peak match with exact systematic-extinction agreement"
        if (len(matched) == n_obs and missing_low == 0)
        else (
            f"Unindexed peaks ({n_obs - len(matched)}) or extinct/missing lines ({missing_low})"
        )
    )
    return a_val, best_zero_deg, matched, missing_low, rms_dq, composite, note


def _evaluate_uniaxial_hypothesis(
    bravais_class: str,
    inv_a_init: float,
    inv_c_init: float,
    obs_peaks: Sequence[tuple[float, float]],
    *,
    wavelength: float,
    two_theta_min: float,
    two_theta_max: float,
    q_tol: float = 0.0028,
) -> tuple[float, float, list[IndexedReflection], int, float, float, str]:
    """Refine `(inv_a_term, inv_c2)` for tetragonal or hexagonal symmetry via 2x2 least squares."""
    table = UNIAXIAL_INDEXING_TABLES[bravais_class]
    n_obs = len(obs_peaks)
    q_obs_list = [_two_theta_to_q(tt, wavelength) for tt, _ in obs_peaks]

    if _np is None:
        # Fast analytical pre-filter in pure-Python mode
        probe_qs = q_obs_list[: min(4, n_obs)]
        rough_hits = 0
        rough_tol = q_tol * 2.2
        for q_p in probe_qs:
            for row in table:
                if abs(row[0] * inv_a_init + row[1] * inv_c_init - q_p) <= rough_tol:
                    rough_hits += 1
                    break
        if rough_hits < min(len(probe_qs), 3):
            return 0.0, 0.0, [], n_obs, 1.0, -1e6, "Analytical seed rejected by low-Q pre-filter"

    a_term = inv_a_init
    c_term = inv_c_init
    if _np is not None:
        m_vec = _NP_UNIAXIAL_M[bravais_class]
        l_vec = _NP_UNIAXIAL_L[bravais_class]
        q_arr = _np.asarray(q_obs_list, dtype=_np.float64)
        w_arr = _np.asarray([0.5 + rel_i for _, rel_i in obs_peaks], dtype=_np.float64)
        for _ in range(3):
            q_tbl = m_vec * a_term + l_vec * c_term
            diffs = _np.abs(q_tbl[:, None] - q_arr[None, :])
            best_idx = _np.argmin(diffs, axis=0)
            min_err = diffs[best_idx, _np.arange(n_obs)]
            mask = min_err <= (q_tol * 1.4)
            if int(_np.sum(mask)) < 2:
                break
            m_sel = m_vec[best_idx[mask]]
            l_sel = l_vec[best_idx[mask]]
            w_sel = w_arr[mask]
            q_sel = q_arr[mask]
            s_mm = float(_np.sum(w_sel * m_sel * m_sel))
            s_ml = float(_np.sum(w_sel * m_sel * l_sel))
            s_ll = float(_np.sum(w_sel * l_sel * l_sel))
            s_mq = float(_np.sum(w_sel * m_sel * q_sel))
            s_lq = float(_np.sum(w_sel * l_sel * q_sel))
            det = s_mm * s_ll - s_ml * s_ml
            if abs(det) > 1e-12:
                new_a = (s_ll * s_mq - s_ml * s_lq) / det
                new_c = (s_mm * s_lq - s_ml * s_mq) / det
                if new_a > 1e-5 and new_c > 1e-5:
                    a_term = new_a
                    c_term = new_c
    else:
        for _ in range(3):
            s_mm = 0.0
            s_ml = 0.0
            s_ll = 0.0
            s_mq = 0.0
            s_lq = 0.0
            matched_count = 0
            for q_o, (_, rel_i) in zip(q_obs_list, obs_peaks):
                best_row = min(table, key=lambda row: abs(row[0] * a_term + row[1] * c_term - q_o))
                err = abs(best_row[0] * a_term + best_row[1] * c_term - q_o)
                if err <= q_tol * 1.4:
                    w = 0.5 + rel_i
                    m_v = float(best_row[0])
                    l_v = float(best_row[1])
                    s_mm += w * m_v * m_v
                    s_ml += w * m_v * l_v
                    s_ll += w * l_v * l_v
                    s_mq += w * m_v * q_o
                    s_lq += w * l_v * q_o
                    matched_count += 1
            det = s_mm * s_ll - s_ml * s_ml
            if matched_count >= 2 and abs(det) > 1e-12:
                new_a = (s_ll * s_mq - s_ml * s_lq) / det
                new_c = (s_mm * s_lq - s_ml * s_mq) / det
                if new_a > 1e-5 and new_c > 1e-5:
                    a_term = new_a
                    c_term = new_c

    if a_term <= 1e-5 or c_term <= 1e-5:
        return 0.0, 0.0, [], n_obs, 1.0, -1e6, "Non-positive reciprocal parameters"

    a_val = (
        math.sqrt(4.0 / (3.0 * a_term))
        if bravais_class == "hexagonal_P"
        else 1.0 / math.sqrt(a_term)
    )
    c_val = 1.0 / math.sqrt(c_term)
    if not (2.4 <= a_val <= 20.0 and 2.4 <= c_val <= 25.0):
        return a_val, c_val, [], n_obs, 1.0, -1e6, "Lattice parameters outside physical bounds"

    # Guard against degenerate c/a == 1.0 pseudo-cubic overfitting in tetragonal classes
    if bravais_class.startswith("tetragonal") and abs(c_val / a_val - 1.0) < 0.02:
        return a_val, c_val, [], n_obs, 1.0, -1e6, "Degenerate c/a ~ 1 reduces to cubic symmetry"

    matched: list[IndexedReflection] = []
    matched_keys: set[tuple[int, int]] = set()
    if _np is not None:
        q_tbl_f = _NP_UNIAXIAL_M[bravais_class] * a_term + _NP_UNIAXIAL_L[bravais_class] * c_term
        q_arr_f = _np.asarray(q_obs_list, dtype=_np.float64)
        best_idx_f = _np.argmin(_np.abs(q_tbl_f[:, None] - q_arr_f[None, :]), axis=0).tolist()
        for p_i, row_i in enumerate(best_idx_f):
            best_row = table[row_i]
            q_pred = float(q_tbl_f[row_i])
            q_o = q_obs_list[p_i]
            if abs(q_pred - q_o) <= q_tol:
                tt_o, rel_i = obs_peaks[p_i]
                matched_keys.add((best_row[0], best_row[1]))
                matched.append(
                    IndexedReflection(
                        observed_two_theta_deg=tt_o,
                        predicted_two_theta_deg=_q_to_two_theta(q_pred, wavelength),
                        observed_q=q_o,
                        predicted_q=q_pred,
                        hkl=best_row[2],
                        relative_intensity=rel_i,
                    )
                )
    else:
        for (tt_o, rel_i), q_o in zip(obs_peaks, q_obs_list):
            best_row = min(table, key=lambda row: abs(row[0] * a_term + row[1] * c_term - q_o))
            q_pred = best_row[0] * a_term + best_row[1] * c_term
            if abs(q_pred - q_o) <= q_tol:
                matched_keys.add((best_row[0], best_row[1]))
                matched.append(
                    IndexedReflection(
                        observed_two_theta_deg=tt_o,
                        predicted_two_theta_deg=_q_to_two_theta(q_pred, wavelength),
                        observed_q=q_o,
                        predicted_q=q_pred,
                        hkl=best_row[2],
                        relative_intensity=rel_i,
                    )
                )

    if not matched:
        return a_val, c_val, [], n_obs, 1.0, -1e6, "Zero reflections matched within Q tolerance"

    max_obs_q = max(q_obs_list)
    q_min_win = _two_theta_to_q(two_theta_min, wavelength)
    q_max_win = min(_two_theta_to_q(two_theta_max, wavelength), max_obs_q * 1.02)

    # Collapse accidental near-coincident predicted Q lines in Q-space (avoiding repeated asin/sqrt)
    if _np is not None:
        q_all_tbl = _NP_UNIAXIAL_M[bravais_class] * a_term + _NP_UNIAXIAL_L[bravais_class] * c_term
        in_win = q_all_tbl[(q_all_tbl >= q_min_win) & (q_all_tbl <= q_max_win)]
        calc_q_sorted = _np.sort(in_win).tolist()
    else:
        calc_q_sorted = sorted(
            row[0] * a_term + row[1] * c_term
            for row in table
            if q_min_win <= (row[0] * a_term + row[1] * c_term) <= q_max_win
        )
    distinct_calc_q: list[float] = []
    for q_c in calc_q_sorted:
        if not distinct_calc_q or (q_c - distinct_calc_q[-1]) >= 0.00045:
            distinct_calc_q.append(q_c)

    low_calc_q = distinct_calc_q[: min(6, len(distinct_calc_q))]
    missing_low = sum(
        1
        for q_c in low_calc_q
        if all(abs(r.predicted_q - q_c) > q_tol for r in matched)
    )

    mean_abs_dq = max(
        2.5e-5,
        sum(abs(r.observed_q - r.predicted_q) for r in matched) / len(matched),
    )
    rms_dq = math.sqrt(
        sum((r.observed_q - r.predicted_q) ** 2 for r in matched) / len(matched)
    )
    n_calc = max(1, len(distinct_calc_q))
    de_wolff_m = max_obs_q / (2.0 * mean_abs_dq * n_calc)
    frac_indexed = len(matched) / float(n_obs)

    composite = (
        220.0 * frac_indexed
        + min(120.0, de_wolff_m)
        - 38.0 * missing_low
        - 7.5 * max(0, n_calc - len(matched))
    )
    note = (
        "Certified uniaxial (a, c) analytical determinant indexing"
        if (len(matched) == n_obs and missing_low == 0)
        else f"Indexed {len(matched)}/{n_obs} peaks (missing low-angle={missing_low})"
    )
    return a_val, c_val, matched, missing_low, rms_dq, composite, note


def index_residual_bragg_peaks(
    obs_peaks: Sequence[tuple[float, float]],
    *,
    wavelength: float = CU_KALPHA1_WAVELENGTH_ANGSTROM,
    two_theta_min: float = 10.0,
    two_theta_max: float = 85.0,
) -> tuple[
    str | None,
    str | None,
    float | None,
    float | None,
    float,
    tuple[IndexedReflection, ...],
    tuple[TryAgainHypothesisRecord, ...],
]:
    """Stage 3: Analytical `sin^2(theta)` ratio & 2x2 Hesse-Lipson indexer with `Try-Again@5`."""
    if len(obs_peaks) < 3:
        return None, None, None, None, 0.0, (), ()

    q1 = _two_theta_to_q(obs_peaks[0][0], wavelength)
    q2 = _two_theta_to_q(obs_peaks[1][0], wavelength)
    q3 = _two_theta_to_q(obs_peaks[2][0], wavelength)

    # Collect candidate hypotheses `(composite_score, de_wolff_m, bravais, a, c, zero_deg, matched, missing_low, rms_dq, note)`
    candidates: list[
        tuple[float, float, str, float, float, float, list[IndexedReflection], int, float, str]
    ] = []

    # 1. Analytical Cubic Ratio Seeding (`P`, `I`, `F`, `Fd-3m`)
    cubic_first_s_seeds: dict[str, tuple[int, ...]] = {
        "cubic_P": (1, 2, 3),
        "cubic_I": (2, 4, 6),
        "cubic_F": (3, 4, 8),
        "cubic_Fd-3m": (3, 8, 11),
    }
    q_probe_np = (
        _np.asarray([_two_theta_to_q(tt, wavelength) for tt, _ in obs_peaks[:6]], dtype=_np.float64)
        if _np is not None
        else None
    )
    for cls, s_seeds in cubic_first_s_seeds.items():
        if _np is not None and q_probe_np is not None:
            # Pick best s1 seed analytically in one vectorized broadcast
            seed_inv = _np.asarray([q1 / float(s1) for s1 in s_seeds], dtype=_np.float64)[:, None, None]
            s_vec_c = _NP_CUBIC_S[cls][None, :, None]
            min_dc = _np.min(_np.abs(seed_inv * s_vec_c - q_probe_np[None, None, :]), axis=1)
            seed_sc = _np.sum(min_dc <= 0.0040, axis=1) * 10.0 - _np.sum(min_dc, axis=1) * 100.0
            best_s1 = s_seeds[int(_np.argmax(seed_sc))]
            seeds_to_eval: Sequence[int] = (best_s1,)
        else:
            seeds_to_eval = s_seeds

        best_for_cls: tuple[
            float, float, str, float, float, float, list[IndexedReflection], int, float, str
        ] | None = None
        for s1 in seeds_to_eval:
            inv_a2_seed = q1 / float(s1)
            a_val, z_deg, matched, miss_low, rms_dq, comp, note = _evaluate_cubic_hypothesis(
                cls,
                inv_a2_seed,
                obs_peaks,
                wavelength=wavelength,
                two_theta_min=two_theta_min,
                two_theta_max=two_theta_max,
            )
            if comp <= -1e5:
                continue
            max_q = max(_two_theta_to_q(tt, wavelength) for tt, _ in obs_peaks)
            mean_dq = max(2.5e-5, sum(abs(r.observed_q - r.predicted_q) for r in matched) / len(matched))
            m_score = max_q / (2.0 * mean_dq * max(1, len(matched) + miss_low))
            cand = (comp, m_score, cls, a_val, a_val, z_deg, matched, miss_low, rms_dq, note)
            if best_for_cls is None or cand[0] > best_for_cls[0]:
                best_for_cls = cand
        if best_for_cls is not None:
            candidates.append(best_for_cls)

    # Check if a cubic class already explains 100% of peaks with zero missing low-angle reflections
    cubic_exact_hit = any(
        len(c[6]) == len(obs_peaks) and c[7] <= 1 and c[8] < 4e-4
        for c in candidates
    )
    low_uniaxial_seeds: dict[str, tuple[tuple[int, int], ...]] = (
        {
            "tetragonal_P": ((1, 0), (0, 1), (1, 1)),
            "tetragonal_I": ((1, 1), (0, 2), (2, 0)),
            "hexagonal_P": ((1, 0), (0, 1), (0, 2)),
        }
        if cubic_exact_hit
        else {
            "tetragonal_P": ((1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (1, 2)),
            "tetragonal_I": ((1, 1), (0, 2), (2, 0), (1, 3), (0, 4)),
            "hexagonal_P": ((1, 0), (0, 1), (0, 2), (1, 1), (3, 0), (0, 4)),
        }
    )
    anchor_qs = [q1, q2, q3]
    if len(obs_peaks) >= 4:
        anchor_qs.append(_two_theta_to_q(obs_peaks[3][0], wavelength))
    anchor_pairs = [(0, 1)] if cubic_exact_hit else [(0, 1), (0, 2), (1, 2)]

    for u_cls, ml_pairs in low_uniaxial_seeds.items():
        best_u: tuple[
            float, float, str, float, float, float, list[IndexedReflection], int, float, str
        ] | None = None
        tested_seeds: set[tuple[int, int]] = set()
        raw_seeds: list[tuple[float, float]] = []
        for idx_a, idx_b in anchor_pairs:
            if idx_b >= len(anchor_qs):
                continue
            qa = anchor_qs[idx_a]
            qb = anchor_qs[idx_b]
            for m1, l1_sq in ml_pairs:
                for m2, l2_sq in ml_pairs:
                    det = m1 * l2_sq - m2 * l1_sq
                    if det == 0:
                        continue
                    inv_a = (qa * l2_sq - qb * l1_sq) / float(det)
                    inv_c = (m1 * qb - m2 * qa) / float(det)
                    if inv_a <= 2.2e-3 or inv_a >= 0.20 or inv_c <= 1.5e-3 or inv_c >= 0.20:
                        continue
                    seed_bucket = (int(round(inv_a * 2000.0)), int(round(inv_c * 2000.0)))
                    if seed_bucket in tested_seeds:
                        continue
                    tested_seeds.add(seed_bucket)
                    raw_seeds.append((inv_a, inv_c))

        if _np is not None and raw_seeds:
            # Vectorized NumPy batch pre-screening across all determinant seeds simultaneously
            sa = _np.asarray([s[0] for s in raw_seeds], dtype=_np.float64)[:, None, None]
            sc = _np.asarray([s[1] for s in raw_seeds], dtype=_np.float64)[:, None, None]
            m_vec = _NP_UNIAXIAL_M[u_cls][None, :, None]
            l_vec = _NP_UNIAXIAL_L[u_cls][None, :, None]
            q_all = _np.asarray(
                [_two_theta_to_q(tt, wavelength) for tt, _ in obs_peaks[:6]], dtype=_np.float64
            )[None, None, :]
            min_err = _np.min(_np.abs(sa * m_vec + sc * l_vec - q_all), axis=1)
            hit_counts = _np.sum(min_err <= 0.0062, axis=1)
            err_sums = _np.sum(min_err, axis=1)
            seed_scores = hit_counts * 10.0 - err_sums * 100.0
            top_k = min(1 if cubic_exact_hit else 4, len(raw_seeds))
            top_seed_idx = _np.argsort(seed_scores)[-top_k:][::-1].tolist()
            filtered_seeds = [raw_seeds[i] for i in top_seed_idx if int(hit_counts[i]) >= min(3, q_all.shape[2])]
        else:
            filtered_seeds = raw_seeds

        for inv_a, inv_c in filtered_seeds:
            a_v, c_v, matched, miss_low, rms_dq, comp, note = _evaluate_uniaxial_hypothesis(
                u_cls,
                inv_a,
                inv_c,
                obs_peaks,
                wavelength=wavelength,
                two_theta_min=two_theta_min,
                two_theta_max=two_theta_max,
            )
            if comp <= -1e5:
                continue
            max_q = max(_two_theta_to_q(tt, wavelength) for tt, _ in obs_peaks)
            mean_dq = max(
                2.5e-5,
                sum(abs(r.observed_q - r.predicted_q) for r in matched) / len(matched),
            )
            m_score = max_q / (2.0 * mean_dq * max(1, len(matched) + miss_low))
            cand = (comp, m_score, u_cls, a_v, c_v, 0.0, matched, miss_low, rms_dq, note)
            if best_u is None or cand[0] > best_u[0]:
                best_u = cand
        if best_u is not None:
            candidates.append(best_u)

    if not candidates:
        return None, None, None, None, 0.0, (), ()

    # Sort hypotheses for `Try-Again@5` (top 5 distinct Bravais / space-group hypotheses)
    candidates.sort(key=lambda item: item[0], reverse=True)
    top5_records: list[TryAgainHypothesisRecord] = []
    for rank_idx, item in enumerate(candidates[:5], start=1):
        comp, m_sc, cls, a_v, c_v, z_d, matched, miss_low, rms_dq, note = item
        role_note = (
            f"Try-Again Winner (Round {rank_idx}): {note}"
            if rank_idx == 1
            else f"Refuted vs Rank 1: {note}"
        )
        top5_records.append(
            TryAgainHypothesisRecord(
                rank=rank_idx,
                bravais_class=cls,
                space_group_exemplar=SPACE_GROUP_EXEMPLAR[cls],
                a_angstrom=a_v,
                c_angstrom=c_v,
                zero_shift_deg=z_d,
                indexed_peak_count=len(matched),
                total_peak_count=len(obs_peaks),
                missing_low_angle_reflections=miss_low,
                rms_delta_q=rms_dq,
                de_wolff_m_score=m_sc,
                composite_score=comp,
                rejection_or_refinement_note=role_note,
            )
        )

    win = candidates[0]
    return (
        win[2],
        SPACE_GROUP_EXEMPLAR[win[2]],
        win[3],
        win[4],
        win[1],
        tuple(win[6]),
        tuple(top5_records),
    )


def discover_and_index_unknown_phase(
    two_theta_grid: Sequence[float],
    observed_spectrum: Sequence[float],
    precursors_and_atmosphere: Sequence[str],
    catalog: ElementalHullCatalog,
    telemetry: AssayTelemetry,
    *,
    instrument_threshold_permille: int = 85,
    max_artifact_shift_deg: float = 0.28,
    peak_sigma_deg: float = 0.14,
    wavelength: float = CU_KALPHA1_WAVELENGTH_ANGSTROM,
    use_numpy: bool | None = None,
) -> UnknownPhaseDiscoveryResult:
    """Run full 3-stage formal unknown crystal phase discovery & unit-cell indexing."""
    m = len(two_theta_grid)
    if len(observed_spectrum) != m or m < 10:
        raise ValueError("two_theta_grid and observed_spectrum must match and have length >= 10")

    # Stage 0 / Blame Gate: Physical execution QC (`LabAttribLean.execution_fault_never_certifies_novel_phase`)
    if not execution_clean(telemetry):
        return UnknownPhaseDiscoveryResult(
            verdict=NovelPhaseVerdict.EXECUTION_FAULT_BLOCKED,
            novel_phase_certified=False,
            lean_theorem_tag="LabAttribLean.execution_fault_never_certifies_novel_phase",
            catalog_size=len(catalog),
            admissible_phase_count=0,
            pruning_fraction=1.0,
            stage1_hull_filter_us=0.0,
            stage2_nnls_strip_ms=0.0,
            stage3_indexing_ms=0.0,
            unexplained_bragg_permille=0,
            instrument_threshold_permille=instrument_threshold_permille,
            artifact_shift_flagged=False,
            fitted_known_phases={},
            residual_peaks_two_theta_deg=(),
            indexed_bravais_class=None,
            indexed_space_group=None,
            indexed_a_angstrom=None,
            indexed_c_angstrom=None,
            de_wolff_m_score=0.0,
            indexed_reflections=(),
            try_again_top5=(),
        )

    if (not telemetry.detector_calibrated) or (telemetry.snr_tenths < MIN_RESOLVABLE_SNR_TENTHS):
        return UnknownPhaseDiscoveryResult(
            verdict=NovelPhaseVerdict.INSTRUMENT_ARTIFACT_BLOCKED,
            novel_phase_certified=False,
            lean_theorem_tag="LabAttribLean.unidentifiable_spectrum_never_certified",
            catalog_size=len(catalog),
            admissible_phase_count=0,
            pruning_fraction=1.0,
            stage1_hull_filter_us=0.0,
            stage2_nnls_strip_ms=0.0,
            stage3_indexing_ms=0.0,
            unexplained_bragg_permille=0,
            instrument_threshold_permille=instrument_threshold_permille,
            artifact_shift_flagged=False,
            fitted_known_phases={},
            residual_peaks_two_theta_deg=(),
            indexed_bravais_class=None,
            indexed_space_group=None,
            indexed_a_angstrom=None,
            indexed_c_angstrom=None,
            de_wolff_m_score=0.0,
            indexed_reflections=(),
            try_again_top5=(),
        )

    # Stage 1: 64-bit Elemental Bitmask Hull Pruning (`LabAttribLean.elemental_hull_soundness`)
    admissible_idx, hull_us = catalog.prune_admissible_indices(
        precursors_and_atmosphere, mode="auto", use_numpy=use_numpy
    )
    pruning_frac = (
        1.0 - (len(admissible_idx) / float(len(catalog))) if len(catalog) > 0 else 0.0
    )

    # Stage 2: Hanawalt Non-Negative Major-Peak Upper-Bound Screen + Active-Set NNLS Stripping
    t2_start = time.perf_counter_ns()
    want_np = (_np is not None) if use_numpy is None else bool(use_numpy and _np is not None)
    if want_np and _np is not None:
        grid_arr = _np.asarray(two_theta_grid, dtype=_np.float64)
        y_arr = _np.maximum(0.0, _np.asarray(observed_spectrum, dtype=_np.float64))
        y_norm = float(_np.linalg.norm(y_arr))
        if y_norm <= 1e-12:
            raise ValueError("observed_spectrum has zero L2 norm")
        y_max = float(_np.max(y_arr))
        y_vec: list[float] = []
    else:
        grid_arr = None
        y_arr = None
        y_vec = [max(0.0, float(v)) for v in observed_spectrum]
        y_norm = math.sqrt(sum(v * v for v in y_vec))
        if y_norm <= 1e-12:
            raise ValueError("observed_spectrum has zero L2 norm")
        y_max = max(y_vec)
    noise_allowance = 0.045 * y_max

    def _hanawalt_present_entries(
        entries_sub: Sequence[CatalogPhaseEntry],
        spectrum_y: Any,
        *,
        window_deg: float = 0.22,
        min_weight: float = 0.04,
    ) -> list[CatalogPhaseEntry]:
        """Retain catalog phases whose major Bragg peaks (`I >= 0.35`) are supported in `spectrum_y`."""
        kept_entries: list[CatalogPhaseEntry] = []
        dx_step = float(two_theta_grid[1] - two_theta_grid[0])
        x0_val = float(two_theta_grid[0])
        win_bins = max(1, int(math.ceil(window_deg / max(1e-9, dx_step))))
        is_np_y = _np is not None and isinstance(spectrum_y, _np.ndarray)
        for entry in entries_sub:
            major_peaks = [p for p in entry.peaks_two_theta if p[1] >= 0.35]
            if not major_peaks and entry.peaks_two_theta:
                major_peaks = [entry.peaks_two_theta[0]]
            upper_w = float("inf")
            for tt_p, rel_h in major_peaks:
                center_bin = int(round((tt_p - x0_val) / dx_step))
                lo = max(0, center_bin - win_bins)
                hi = min(m, center_bin + win_bins + 1)
                if lo >= hi:
                    local_max = 0.0
                elif is_np_y:
                    local_max = float(_np.max(spectrum_y[lo:hi]))
                else:
                    local_max = max(spectrum_y[lo:hi])
                bound_k = (local_max + noise_allowance) / max(1e-6, rel_h)
                if bound_k < upper_w:
                    upper_w = bound_k
                    if upper_w < min_weight:
                        break
            if upper_w >= min_weight:
                kept_entries.append(entry)
        return kept_entries

    def _render_np_matrix(entries_sel: Sequence[CatalogPhaseEntry], g_arr: Any) -> Any:
        """Render `(m, k)` float64 basis matrix directly in NumPy with zero list marshaling."""
        assert _np is not None
        k_e = len(entries_sel)
        mat_out = _np.zeros((m, k_e), dtype=_np.float64)
        dx_s = float(g_arr[1] - g_arr[0])
        x0_s = float(g_arr[0])
        half_bins = max(2, int(math.ceil(5.5 * peak_sigma_deg / max(1e-9, dx_s))))
        inv_2s2 = -0.5 / (peak_sigma_deg * peak_sigma_deg)
        for col_j, ent in enumerate(entries_sel):
            for c_p, h_p in ent.peaks_two_theta:
                if h_p <= 0.0:
                    continue
                c_bin = int(round((c_p - x0_s) / dx_s))
                lo = max(0, c_bin - half_bins)
                hi = min(m, c_bin + half_bins + 1)
                if lo < hi:
                    d_v = g_arr[lo:hi] - c_p
                    mat_out[lo:hi, col_j] += h_p * _np.exp(inv_2s2 * d_v * d_v)
            col_max = float(_np.max(mat_out[:, col_j]))
            if col_max > 1e-12:
                mat_out[:, col_j] /= col_max
        return mat_out

    def _fast_small_nnls_mat(a_mat: Any, rhs_arr: Any) -> tuple[list[float], Any]:
        """Fast active-set NNLS in Gram space `(k x k)` directly on `(m, k)` ndarray."""
        assert _np is not None
        k_cols = int(a_mat.shape[1])
        gram = a_mat.T @ a_mat
        at_y = a_mat.T @ rhs_arr
        try:
            w_ols = _np.linalg.solve(gram + 1e-12 * _np.eye(k_cols), at_y)
            if bool(_np.all(w_ols >= -1e-12)):
                w_pos = _np.maximum(0.0, w_ols)
                return w_pos.tolist(), a_mat @ w_pos
        except _np.linalg.LinAlgError:
            pass
        cols_py = [a_mat[:, j].tolist() for j in range(k_cols)]
        w_py, fit_py, _, _ = _solve_nnls_numpy(cols_py, rhs_arr.tolist(), tol=1e-9, max_iter=300)
        return w_py, _np.asarray(fit_py, dtype=_np.float64)

    admissible_entries = [catalog.entries[i] for i in admissible_idx]
    supported_entries = _hanawalt_present_entries(
        admissible_entries, y_arr if (want_np and y_arr is not None) else y_vec
    )

    if supported_entries:
        if want_np and _np is not None and grid_arr is not None and y_arr is not None and len(supported_entries) <= 24:
            a_mat_np = _render_np_matrix(supported_entries, grid_arr)
            weights, fit_arr = _fast_small_nnls_mat(a_mat_np, y_arr)
            pos_res_arr = _np.maximum(0.0, y_arr - fit_arr)
            res_norm = float(_np.linalg.norm(pos_res_arr))
            pos_residual: Any = pos_res_arr
        else:
            basis_cols = [
                render_phase_spectrum(
                    two_theta_grid,
                    entry.peaks_two_theta,
                    peak_sigma_deg=peak_sigma_deg,
                    use_numpy=want_np,
                )
                for entry in supported_entries
            ]
            if not y_vec and y_arr is not None:
                y_vec = y_arr.tolist()
            if want_np:
                weights, fitted_known, _, _ = _solve_nnls_numpy(
                    basis_cols, y_vec, tol=1e-9, max_iter=400
                )
            else:
                weights, fitted_known, _, _ = _solve_nnls_stdlib(
                    basis_cols, y_vec, tol=1e-9, max_iter=400
                )
            pos_residual = [max(0.0, y_vec[i] - fitted_known[i]) for i in range(m)]
            res_norm = math.sqrt(sum(r * r for r in pos_residual))
    else:
        weights = []
        pos_residual = y_arr if (want_np and y_arr is not None) else y_vec
        res_norm = y_norm

    unexplained_permille = int(math.ceil(1000.0 * res_norm / y_norm))

    fitted_map = {
        entry.phase_id: float(w)
        for entry, w in zip(supported_entries, weights)
        if w > 0.02
    }

    # Execution-Artifact Shift Guard (`instrument_shift` / sample displacement check):
    # A rigid zero-point shift `|delta| <= max_artifact_shift_deg` can explain the residual ONLY if
    # every prominent residual Bragg peak lies within `max_artifact_shift_deg + 3.5 * peak_sigma_deg`
    # of at least one Bragg reflection in the hull-admissible catalog.
    artifact_shift_flagged = False
    prelim_res_peaks = extract_subbin_bragg_peaks(two_theta_grid, pos_residual)
    if (
        unexplained_permille > instrument_threshold_permille
        and admissible_entries
        and max_artifact_shift_deg > 0.0
        and prelim_res_peaks
    ):
        shift_reach_deg = max_artifact_shift_deg + 0.09
        all_admissible_centers = sorted(
            tt_c for entry in admissible_entries for tt_c, _ in entry.peaks_two_theta
        )
        can_be_rigid_shift = True
        for r_tt, r_rel in prelim_res_peaks:
            if r_rel < 0.20:
                continue
            pos_idx = bisect.bisect_left(all_admissible_centers, r_tt)
            dist_left = (
                abs(r_tt - all_admissible_centers[pos_idx - 1])
                if pos_idx > 0
                else float("inf")
            )
            dist_right = (
                abs(all_admissible_centers[pos_idx] - r_tt)
                if pos_idx < len(all_admissible_centers)
                else float("inf")
            )
            if min(dist_left, dist_right) > shift_reach_deg:
                can_be_rigid_shift = False
                break

        if can_be_rigid_shift:
            grid_np = grid_arr
            y_np = y_arr
            for shift_try in (-0.24, -0.16, -0.08, 0.08, 0.16, 0.24):
                if abs(shift_try) > max_artifact_shift_deg + 1e-9:
                    continue
                if grid_np is not None and y_np is not None and _np is not None:
                    shifted_y = _np.interp(
                        grid_np + shift_try, grid_np, y_np, left=0.0, right=0.0
                    ).tolist()
                else:
                    shifted_y = _catmull_rom_warp(
                        y_vec, two_theta_grid, -shift_try, 0.0, is_angles_deg=True
                    )
                shifted_supported = _hanawalt_present_entries(admissible_entries, shifted_y)
                if not shifted_supported:
                    continue
                shifted_cols = [
                    render_phase_spectrum(
                        two_theta_grid,
                        entry.peaks_two_theta,
                        peak_sigma_deg=peak_sigma_deg,
                        use_numpy=want_np,
                    )
                    for entry in shifted_supported
                ]
                if want_np:
                    _, fit_s, _, _ = _solve_nnls_numpy(
                        shifted_cols, shifted_y, tol=1e-8, max_iter=250
                    )
                else:
                    _, fit_s, _, _ = _solve_nnls_stdlib(
                        shifted_cols, shifted_y, tol=1e-8, max_iter=250
                    )
                pos_res_s = [max(0.0, shifted_y[i] - fit_s[i]) for i in range(m)]
                shifted_norm = math.sqrt(sum(v * v for v in shifted_y))
                if shifted_norm > 1e-12:
                    shifted_permille = int(
                        math.ceil(1000.0 * math.sqrt(sum(r * r for r in pos_res_s)) / shifted_norm)
                    )
                    if shifted_permille <= instrument_threshold_permille:
                        artifact_shift_flagged = True
                        break

    stage2_ms = (time.perf_counter_ns() - t2_start) / 1e6

    if artifact_shift_flagged:
        return UnknownPhaseDiscoveryResult(
            verdict=NovelPhaseVerdict.INSTRUMENT_ARTIFACT_BLOCKED,
            novel_phase_certified=False,
            lean_theorem_tag="LabAttribLean.unidentifiable_spectrum_never_certified",
            catalog_size=len(catalog),
            admissible_phase_count=len(admissible_idx),
            pruning_fraction=pruning_frac,
            stage1_hull_filter_us=hull_us,
            stage2_nnls_strip_ms=stage2_ms,
            stage3_indexing_ms=0.0,
            unexplained_bragg_permille=unexplained_permille,
            instrument_threshold_permille=instrument_threshold_permille,
            artifact_shift_flagged=True,
            fitted_known_phases=fitted_map,
            residual_peaks_two_theta_deg=(),
            indexed_bravais_class=None,
            indexed_space_group=None,
            indexed_a_angstrom=None,
            indexed_c_angstrom=None,
            de_wolff_m_score=0.0,
            indexed_reflections=(),
            try_again_top5=(),
        )

    if unexplained_permille <= instrument_threshold_permille:
        return UnknownPhaseDiscoveryResult(
            verdict=NovelPhaseVerdict.EXPLAINED_BY_KNOWN_CATALOG,
            novel_phase_certified=False,
            lean_theorem_tag="LabAttribLean.elemental_hull_soundness",
            catalog_size=len(catalog),
            admissible_phase_count=len(admissible_idx),
            pruning_fraction=pruning_frac,
            stage1_hull_filter_us=hull_us,
            stage2_nnls_strip_ms=stage2_ms,
            stage3_indexing_ms=0.0,
            unexplained_bragg_permille=unexplained_permille,
            instrument_threshold_permille=instrument_threshold_permille,
            artifact_shift_flagged=False,
            fitted_known_phases=fitted_map,
            residual_peaks_two_theta_deg=(),
            indexed_bravais_class=None,
            indexed_space_group=None,
            indexed_a_angstrom=None,
            indexed_c_angstrom=None,
            de_wolff_m_score=0.0,
            indexed_reflections=(),
            try_again_top5=(),
        )

    # Stage 3: Novel Phase Certified -> Extract Residual Peaks & Analytical Bravais Indexing
    t3_start = time.perf_counter_ns()
    obs_peaks = prelim_res_peaks
    (
        idx_cls,
        idx_sg,
        idx_a,
        idx_c,
        m_score,
        idx_refs,
        top5,
    ) = index_residual_bragg_peaks(
        obs_peaks,
        wavelength=wavelength,
        two_theta_min=float(two_theta_grid[0]),
        two_theta_max=float(two_theta_grid[-1]),
    )
    stage3_ms = (time.perf_counter_ns() - t3_start) / 1e6

    return UnknownPhaseDiscoveryResult(
        verdict=NovelPhaseVerdict.NOVEL_PHASE_CERTIFIED,
        novel_phase_certified=True,
        lean_theorem_tag="LabAttribLean.unexplained_bragg_peaks_certify_novel_phase",
        catalog_size=len(catalog),
        admissible_phase_count=len(admissible_idx),
        pruning_fraction=pruning_frac,
        stage1_hull_filter_us=hull_us,
        stage2_nnls_strip_ms=stage2_ms,
        stage3_indexing_ms=stage3_ms,
        unexplained_bragg_permille=unexplained_permille,
        instrument_threshold_permille=instrument_threshold_permille,
        artifact_shift_flagged=False,
        fitted_known_phases=fitted_map,
        residual_peaks_two_theta_deg=tuple(p[0] for p in obs_peaks),
        indexed_bravais_class=idx_cls,
        indexed_space_group=idx_sg,
        indexed_a_angstrom=idx_a,
        indexed_c_angstrom=idx_c,
        de_wolff_m_score=m_score,
        indexed_reflections=idx_refs,
        try_again_top5=top5,
    )


def build_synthetic_crystallography_catalog(
    n_phases: int = 50_000,
    *,
    seed_known_entries: Sequence[CatalogPhaseEntry] = (),
) -> ElementalHullCatalog:
    """Build a deterministic `n_phases` multi-element inorganic catalog spanning 64 elements.

    Combines `seed_known_entries` (exact precursor/competing phases in target subsystems)
    with realistic binary, ternary, and quaternary background phases distributed across
    `PRIMARY_64_ELEMENTS` so hull-pruning selectivity (~99.9%) mirrors COD / MP-20 / ICSD.
    """
    if n_phases < len(seed_known_entries):
        raise ValueError("n_phases must be >= len(seed_known_entries)")

    entries: list[CatalogPhaseEntry] = list(seed_known_entries)
    pool = PRIMARY_64_ELEMENTS
    n_pool = len(pool)
    classes = ("cubic_P", "cubic_I", "cubic_F", "cubic_Fd-3m", "tetragonal_P", "hexagonal_P")

    # Fast deterministic 64-bit SplitMix64 hash for realistic MP-20 / ICSD arity distribution
    # (~10% binary, ~45% ternary, ~45% quaternary across 64 elements)
    state = 0x9E3779B97F4A7C15
    for idx in range(len(seed_known_entries), n_phases):
        state = (state + 0x9E3779B97F4A7C15) & _UINT64_MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
        z = (z ^ (z >> 31)) & _UINT64_MASK

        r_mod = idx % 20
        arity = 2 if r_mod < 2 else (3 if r_mod < 11 else 4)
        elems: list[str] = []
        shift_cursor = 0
        step_prime = 17
        while len(elems) < arity:
            cand_sym = pool[((z >> shift_cursor) + step_prime * len(elems)) % n_pool]
            if cand_sym not in elems:
                elems.append(cand_sym)
            shift_cursor = (shift_cursor + 7) % 52
            step_prime += 13

        mask_u64 = 0
        mask_nat = 0
        for sym in elems:
            mask_u64 |= 1 << BIT64_LANE_BY_SYMBOL[sym]
            mask_nat |= 1 << ATOMIC_NUMBER_BY_SYMBOL[sym]

        cls = classes[idx % len(classes)]
        a_val = 3.6 + ((idx * 17) % 65) * 0.11
        c_val = a_val if cls.startswith("cubic") else (4.2 + ((idx * 29) % 70) * 0.13)
        # Lightweight 5-peak synthetic reference fingerprint for background catalog entries
        base_tt = 16.0 + ((idx * 13) % 240) * 0.12
        peaks = (
            (base_tt, 1.0),
            (min(82.0, base_tt + 7.4 + (idx % 7) * 0.8), 0.72),
            (min(83.0, base_tt + 15.8 + (idx % 5) * 1.1), 0.54),
            (min(84.0, base_tt + 24.5 + (idx % 9) * 0.9), 0.38),
        )
        formula = "".join(f"{sym}{(j + 1)}" for j, sym in enumerate(elems))
        entries.append(
            CatalogPhaseEntry(
                phase_id=f"CAT-{idx:06d}",
                formula=formula,
                elements=tuple(elems),
                elem_mask_u64=mask_u64,
                elem_mask_nat=mask_nat,
                bravais_class=cls,
                a_angstrom=a_val,
                c_angstrom=c_val,
                peaks_two_theta=peaks,
            )
        )
    return ElementalHullCatalog(entries)


def make_catalog_phase(
    phase_id: str,
    formula: str,
    bravais_class: str,
    a_angstrom: float,
    c_angstrom: float | None = None,
    *,
    wavelength: float = CU_KALPHA1_WAVELENGTH_ANGSTROM,
) -> CatalogPhaseEntry:
    """Construct a physically exact `CatalogPhaseEntry` from crystal symmetry and lattice constants."""
    elems = parse_formula_elements(formula)
    m_u64, m_nat = encode_element_masks(elems)
    c_val = a_angstrom if c_angstrom is None else float(c_angstrom)
    bragg = simulate_bragg_peaks(
        bravais_class, a_angstrom, c_val, wavelength=wavelength
    )
    return CatalogPhaseEntry(
        phase_id=phase_id,
        formula=formula,
        elements=elems,
        elem_mask_u64=m_u64,
        elem_mask_nat=m_nat,
        bravais_class=bravais_class,
        a_angstrom=a_angstrom,
        c_angstrom=c_val,
        peaks_two_theta=tuple((tt, rel_i) for tt, rel_i, _ in bragg),
    )


def run_cli_demo(
    *,
    catalog_size: int = 100_000,
    use_numpy: bool | None = None,
) -> Mapping[str, Any]:
    """Run an end-to-end 100,000-phase unknown spinel discovery & indexing showcase."""
    grid = [10.0 + 0.05 * i for i in range(1501)]  # 10.0 .. 85.0 deg (0.05 deg step)
    licl = make_catalog_phase("KNOWN-LiCl", "LiCl", "cubic_F", 5.139)
    mgcl2 = make_catalog_phase("KNOWN-MgCl2", "MgCl2", "hexagonal_P", 3.636, 5.920)
    zrcl4 = make_catalog_phase("KNOWN-ZrCl4", "ZrCl4", "cubic_P", 6.360)

    catalog = build_synthetic_crystallography_catalog(
        catalog_size,
        seed_known_entries=(licl, mgcl2, zrcl4),
    )

    # Novel uncatalogued halide spinel phase Li2MgZrCl6 (`cubic_Fd-3m`, a = 10.420 A)
    novel_peaks = simulate_bragg_peaks("cubic_Fd-3m", 10.420)
    s_licl = render_phase_spectrum(grid, licl.peaks_two_theta, use_numpy=use_numpy)
    s_mgcl2 = render_phase_spectrum(grid, mgcl2.peaks_two_theta, use_numpy=use_numpy)
    s_novel = render_phase_spectrum(
        grid, [(tt, rel_i) for tt, rel_i, _ in novel_peaks], use_numpy=use_numpy
    )
    observed = [0.42 * s_licl[i] + 0.28 * s_mgcl2[i] + 0.88 * s_novel[i] for i in range(len(grid))]

    clean_telemetry = AssayTelemetry(
        dispense_error_permille=14,
        aspiration_clean=True,
        incubation_window_clean=True,
        seal_intact=True,
        positive_control_passed=True,
        blank_uncontaminated=True,
        detector_calibrated=True,
        precursor_overlap_permille=35,
        spectral_residual_permille=40,
        snr_tenths=95,
        target_signal_present=True,
    )

    # Warm hull lookup cache once, then measure median of 5 hull-filter queries
    hull_times: list[float] = []
    for _ in range(5):
        _, dt_us = catalog.prune_admissible_indices(
            ("LiCl", "MgCl2", "ZrCl4"), mode="auto", use_numpy=use_numpy
        )
        hull_times.append(dt_us)
    hull_times.sort()

    res = discover_and_index_unknown_phase(
        grid,
        observed,
        ("LiCl", "MgCl2", "ZrCl4"),
        catalog,
        clean_telemetry,
        use_numpy=use_numpy,
    )
    payload = res.to_dict()
    payload["median_stage1_hull_filter_us"] = round(hull_times[2], 3)
    payload["ground_truth"] = {
        "novel_formula": "Li2MgZrCl6",
        "bravais_class": "cubic_Fd-3m",
        "a_angstrom": 10.420,
    }
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Formal unknown crystal phase discovery & analytical Bravais ratio indexer."
    )
    parser.add_argument(
        "--catalog-size",
        type=int,
        default=100_000,
        help="Number of multi-element phases in synthetic catalog (default: 100000).",
    )
    parser.add_argument(
        "--pure-python",
        action="store_true",
        help="Force zero-dependency pure-Python stdlib path without NumPy.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    args = parser.parse_args(argv)

    use_np = False if args.pure_python else None
    report = run_cli_demo(catalog_size=args.catalog_size, use_numpy=use_np)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[formal_phase_discovery] Verdict={report['verdict']} "
            f"[{report['lean_theorem_tag']}] | "
            f"Catalog={report['catalog_size']:,} -> {report['admissible_phase_count']} admissible "
            f"({report['pruning_fraction'] * 100.0:.2f}% pruned in {report['median_stage1_hull_filter_us']:.2f} us) | "
            f"Indexed={report['indexed_bravais_class']} ({report['indexed_space_group']}) "
            f"a={report['indexed_a_angstrom']:.4f} A (true a={report['ground_truth']['a_angstrom']:.4f} A, "
            f"M={report['de_wolff_m_score']:.1f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
