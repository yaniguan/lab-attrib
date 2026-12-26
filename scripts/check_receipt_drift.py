#!/usr/bin/env python3
"""Regenerate the committed results/*.json receipts from the pinned real assets and fail on drift.

Each receipt is regenerated into a scratch directory with its own script, then compared with
the committed file after dropping fields that depend on the machine or the clock: keys that
contain ``seconds``, ``elapsed``, ``_ms``, ``per_sec``, ``speedup``, ``latency``, ``wall`` or
``throughput``, and the ``hardware`` block. Timing values nested under such keys are dropped
with them. The optional torch path of the R14 receipt is compared only when both files record
it as available, because CI does not install torch.

Exit codes: 0 when every receipt matches, 1 on a numeric or structural difference, and 3 when
the pinned assets cannot be fetched or verified (an upstream outage, which CI treats as a skip).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import benchmark_real_spectra as brs  # noqa: E402

TIMING_TOKENS = ("seconds", "elapsed", "_ms", "per_sec", "speedup", "latency", "wall", "throughput")
DROPPED_KEYS = frozenset({"hardware"})

RECEIPTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("results/real_spectra_benchmark.json", ("scripts/benchmark_real_spectra.py", "--offline")),
    ("results/ltt_gate_certificates.json", ("scripts/benchmark_ltt_gate.py",)),
    ("results/multi_hypothesis_real_cases.json", ("scripts/benchmark_multi_hypothesis_real.py",)),
    ("results/r14_plate_and_fista_squeeze.json", ("scripts/benchmark_r14_plate_and_fista.py",)),
)

EXIT_DRIFT = 1
EXIT_ASSETS_UNAVAILABLE = 3


def _is_timing_key(key: str) -> bool:
    lowered = key.lower()
    return key in DROPPED_KEYS or any(token in lowered for token in TIMING_TOKENS)


def strip_nondeterministic(value: Any) -> Any:
    """Drop timing, throughput and hardware fields from a decoded JSON value."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if _is_timing_key(key):
                continue
            if key.endswith("_torch") and isinstance(item, dict) and item.get("available") is False:
                out[key] = {"available": False}
                continue
            out[key] = strip_nondeterministic(item)
        return out
    if isinstance(value, list):
        return [strip_nondeterministic(item) for item in value]
    return value


def diff_values(expected: Any, actual: Any, path: str = "") -> list[str]:
    """Return human-readable differences between two decoded JSON values."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        diffs: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            child = f"{path}/{key}"
            if key not in expected:
                diffs.append(f"{child}: unexpected key (regenerated {json.dumps(actual[key])[:120]})")
            elif key not in actual:
                diffs.append(f"{child}: missing key (committed {json.dumps(expected[key])[:120]})")
            else:
                diffs.extend(diff_values(expected[key], actual[key], child))
        return diffs
    if isinstance(expected, list) and isinstance(actual, list):
        diffs = []
        if len(expected) != len(actual):
            diffs.append(f"{path}: length {len(expected)} committed vs {len(actual)} regenerated")
        for index, (left, right) in enumerate(zip(expected, actual)):
            diffs.extend(diff_values(left, right, f"{path}[{index}]"))
        return diffs
    if expected != actual or type(expected) is not type(actual):
        return [f"{path}: committed {json.dumps(expected)[:120]} vs regenerated {json.dumps(actual)[:120]}"]
    return []


def _drop_unavailable_torch(expected: Any, actual: Any) -> tuple[Any, Any]:
    """Ignore torch timing blocks when either side ran without torch."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        left: dict[str, Any] = {}
        right: dict[str, Any] = {}
        for key in set(expected) | set(actual):
            lv, rv = expected.get(key), actual.get(key)
            if (
                key.endswith("_torch")
                and isinstance(lv, dict)
                and isinstance(rv, dict)
                and (lv.get("available") is False or rv.get("available") is False)
            ):
                if key in expected:
                    left[key] = {"available": lv.get("available")}
                if key in actual:
                    right[key] = {"available": rv.get("available")}
                # Availability itself depends on the installed packages, not on the code.
                left[key] = right[key] = {"available": "ignored"}
                continue
            if key in expected and key in actual:
                left[key], right[key] = _drop_unavailable_torch(lv, rv)
            else:
                if key in expected:
                    left[key] = lv
                if key in actual:
                    right[key] = rv
        return left, right
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        pairs = [_drop_unavailable_torch(lv, rv) for lv, rv in zip(expected, actual)]
        return [p[0] for p in pairs], [p[1] for p in pairs]
    return expected, actual


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "open_datasets" / "real_benchmark")
    parser.add_argument("--scratch-dir", type=Path, default=None)
    parser.add_argument("--offline", action="store_true", help="never download; fail if pinned assets are missing")
    parser.add_argument("--max-diffs", type=int, default=20)
    args = parser.parse_args(argv)

    try:
        rows = brs.ensure_pinned_assets(args.data_dir, offline=args.offline)
    except (brs.MissingOrCorruptedSpectraError, OSError) as exc:
        print(f"PINNED ASSETS UNAVAILABLE: {exc}", file=sys.stderr)
        return EXIT_ASSETS_UNAVAILABLE
    print(f"Pinned assets verified: {len(rows)}")

    scratch = args.scratch_dir or Path(tempfile.mkdtemp(prefix="receipt-drift-"))
    scratch.mkdir(parents=True, exist_ok=True)
    drifted = False
    for committed_rel, command in RECEIPTS:
        committed = REPO_ROOT / committed_rel
        regenerated = scratch / Path(committed_rel).name
        cmd = [sys.executable, *command, "--output", str(regenerated)]
        if "--data-dir" in Path(command[0]).read_text(encoding="utf-8"):
            cmd += ["--data-dir", str(args.data_dir)]
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        if proc.returncode != 0 or not regenerated.is_file():
            print(f"FAIL {committed_rel}: regeneration exited {proc.returncode}")
            print(proc.stderr[-2000:])
            drifted = True
            continue
        expected = json.loads(committed.read_text(encoding="utf-8"))
        actual = json.loads(regenerated.read_text(encoding="utf-8"))
        expected, actual = _drop_unavailable_torch(expected, actual)
        diffs = diff_values(strip_nondeterministic(expected), strip_nondeterministic(actual))
        if diffs:
            drifted = True
            print(f"DRIFT {committed_rel}: {len(diffs)} difference(s)")
            for line in diffs[: args.max_diffs]:
                print(f"  {line}")
        else:
            print(f"OK {committed_rel}: regenerated receipt matches apart from timing fields")
    return EXIT_DRIFT if drifted else 0


if __name__ == "__main__":
    raise SystemExit(main())
