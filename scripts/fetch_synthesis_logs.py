"""Fetch, SHA-256 verify, and extract CC-BY-4.0 autonomous synthesis execution + spectral logs.

Supports:
1. `aunp_autonomous_17786205` (`10.5281/zenodo.17786205`, `CC-BY-4.0`, `KIST_CSRC`):
   `TrainSet_withAL.zip` (69 runs) + `eval_set.zip` (50 runs) -> extracts compact (`<= 45 KB`)
   `src/lab_attrib/resources/aunp_synthesis_attribution.csv` with full DOI & `CC-BY-4.0` attribution.
2. `alab_solid_state_synthesis` (`10.5281/zenodo.19396297` `CC-BY-4.0`, `CederGroupHub/alab_gpss_public`
   & `CederGroupHub/alabos` `MIT`): live URL verification and offline solid-state synthesis attribution.

Raw `.zip` archives (`> 500 KB`) are cached exclusively in gitignored `data/synthesis_logs/` and
are never committed to Git.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from lab_attrib.synthesis_log_pipeline import (  # noqa: E402
    AUNP_EVAL_SHA256,
    AUNP_TRAIN_SHA256,
    BUNDLED_AUNP_ATTRIB_CSV,
    SYNTHESIS_LOG_DATASETS,
    SynthesisExecutionRecord,
    build_alab_reference_synthesis_fixtures,
    parse_aunp_execution_json,
    run_synthesis_attribution_pipeline,
)

DEFAULT_SYNTHESIS_CACHE_DIR = REPO_ROOT / "data" / "synthesis_logs"
MAX_RESOURCE_CSV_BYTES = 45 * 1024

ZENODO_ARCHIVES: dict[str, tuple[str, str, str]] = {
    "aunp_train": (
        "17786205_TrainSet_withAL.zip",
        "https://zenodo.org/api/records/17786205/files/TrainSet_withAL.zip/content",
        AUNP_TRAIN_SHA256,
    ),
    "aunp_eval": (
        "17786205_eval_set.zip",
        "https://zenodo.org/api/records/17786205/files/eval_set.zip/content",
        AUNP_EVAL_SHA256,
    ),
}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_zenodo_zip(
    key: str,
    *,
    cache_dir: Path,
    timeout: float = 90.0,
    force: bool = False,
) -> Path:
    fname, url, expected_sha = ZENODO_ARCHIVES[key]
    dest = cache_dir / fname
    if dest.is_file() and not force:
        if compute_sha256(dest).lower() == expected_sha.lower():
            return dest
        dest.unlink(missing_ok=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    part = cache_dir / f"{fname}.part.{os.getpid()}"
    req = urllib.request.Request(url, headers={"User-Agent": "lab-attrib-synthesis-fetcher/0.1.0"})
    hasher = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                hasher.update(chunk)
                out.write(chunk)
        digest = hasher.hexdigest()
        if digest.lower() != expected_sha.lower():
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {expected_sha}, got {digest}")
        os.replace(part, dest)
        return dest
    except Exception:
        part.unlink(missing_ok=True)
        raise


def extract_aunp_records_from_zips(
    train_zip: Path,
    eval_zip: Path,
) -> list[SynthesisExecutionRecord]:
    records: list[tuple[int, str, SynthesisExecutionRecord]] = []
    for split_tag, prefix_id, zpath in (
        ("eval_set", "EVAL", eval_zip),
        ("train_al", "AL", train_zip),
    ):
        with zipfile.ZipFile(zpath) as zf:
            jnames = sorted(
                (n for n in zf.namelist() if n.lower().endswith(".json")),
                key=lambda s: int("".join(ch for ch in os.path.basename(s) if ch.isdigit()) or "0"),
            )
            for jname in jnames:
                num = int("".join(ch for ch in os.path.basename(jname) if ch.isdigit()) or "0")
                sid = f"AUNP_{prefix_id}_{num:03d}"
                payload: Mapping[str, Any] = json.loads(zf.read(jname).decode("utf-8"))
                rec = parse_aunp_execution_json(payload, sample_id=sid, source_split=split_tag)
                rec.metadata["source_file"] = os.path.basename(jname)
                records.append((0 if split_tag == "eval_set" else 1, rec.timestamp, rec))

    records.sort(key=lambda item: (item[1], item[0], item[2].sample_id))
    return [item[2] for item in records]


def write_aunp_attribution_csv(
    records: Sequence[SynthesisExecutionRecord],
    out_path: Path,
) -> int:
    header_comments = [
        "# Dataset: Synthesis data of gold nanoparticle using autonomous lab (KIST_CSRC)",
        "# Source DOI: https://doi.org/10.5281/zenodo.17786205",
        "# License: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)",
        f"# Source Archive SHA-256 (TrainSet_withAL.zip): {AUNP_TRAIN_SHA256}",
        f"# Source Archive SHA-256 (eval_set.zip): {AUNP_EVAL_SHA256}",
        "# Extracted Execution + UV-Vis Spectral Residual Telemetry for lab-attrib Pipeline 7",
    ]
    columns = [
        "sample_id",
        "source_split",
        "source_file",
        "timestamp",
        "gold_uL",
        "AgNO3_uL",
        "HCl_uL",
        "AscorbicAcid_uL",
        "goldSeed_uL",
        "heat_setpoint_c",
        "stirrer_actual_c",
        "queue_wait_s",
        "turnaround_s",
        "ambient_temp_c",
        "ambient_humidity_pct",
        "plasmon_detected",
        "plasmon_lambda_max_nm",
        "plasmon_peak_abs",
        "plasmon_fwhm_nm",
        "aggregation_shoulder_permille",
        "spectral_residual_permille",
        "snr_tenths",
        "spectrometer_baseline_shift",
        "detector_corrupt",
    ]
    buf = io.StringIO()
    for c in header_comments:
        buf.write(c + "\n")
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for r in records:
        sp = r.spectral
        writer.writerow(
            {
                "sample_id": r.sample_id,
                "source_split": r.metadata.get("source_split", ""),
                "source_file": r.metadata.get("source_file", ""),
                "timestamp": r.timestamp,
                "gold_uL": r.actual_doses.get("gold", 0.0),
                "AgNO3_uL": r.actual_doses.get("AgNO3", 0.0),
                "HCl_uL": r.actual_doses.get("HCl", 0.0),
                "AscorbicAcid_uL": r.actual_doses.get("AscorbicAcid", 0.0),
                "goldSeed_uL": r.actual_doses.get("goldSeed", 0.0),
                "heat_setpoint_c": r.thermal_setpoint_c,
                "stirrer_actual_c": r.thermal_actual_c,
                "queue_wait_s": r.queue_wait_s,
                "turnaround_s": r.turnaround_s,
                "ambient_temp_c": r.ambient_temp_c,
                "ambient_humidity_pct": r.ambient_humidity_pct,
                "plasmon_detected": sp.target_signal_present,
                "plasmon_lambda_max_nm": sp.peak_position,
                "plasmon_peak_abs": sp.primary_metric_value,
                "plasmon_fwhm_nm": sp.peak_fwhm,
                "aggregation_shoulder_permille": sp.aggregation_or_ghost_permille,
                "spectral_residual_permille": sp.spectral_residual_permille,
                "snr_tenths": sp.snr_tenths,
                "spectrometer_baseline_shift": sp.spectrometer_baseline_shift,
                "detector_corrupt": sp.detector_saturated_or_corrupt,
            }
        )
    raw_bytes = buf.getvalue().encode("utf-8")
    if len(raw_bytes) > MAX_RESOURCE_CSV_BYTES:
        raise ValueError(
            f"Extracted AuNP attribution CSV exceeds {MAX_RESOURCE_CSV_BYTES} B limit: {len(raw_bytes)} B"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw_bytes)
    return len(raw_bytes)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fetch_synthesis_logs.py",
        description="Fetch Zenodo autonomous synthesis logs, verify SHA-256, and export CC-BY-4.0 resource CSV.",
    )
    parser.add_argument("--list", action="store_true", help="List registered synthesis log datasets.")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(DEFAULT_SYNTHESIS_CACHE_DIR),
        help="Directory for raw gitignored .zip archives (default: data/synthesis_logs/).",
    )
    parser.add_argument(
        "--export-resources",
        action="store_true",
        help="Write compact CC-BY-4.0 AuNP attribution CSV into src/lab_attrib/resources/.",
    )
    parser.add_argument("--aunp-out", type=str, default=str(BUNDLED_AUNP_ATTRIB_CSV))
    parser.add_argument("--attribute", action="store_true", help="Run joint blame attribution summary.")
    parser.add_argument("--force", action="store_true", help="Force re-download if cached.")
    parser.add_argument("--timeout", type=float, default=90.0, help="HTTP timeout in seconds.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.list:
        payload = list(SYNTHESIS_LOG_DATASETS.values())
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            for item in payload:
                print(f"{item['dataset_id']:<30} {item['spdx_license']:<10} {item['doi']}  {item['title']}")
        return 0

    cache_dir = Path(args.cache_dir)
    tr_zip = ensure_zenodo_zip("aunp_train", cache_dir=cache_dir, timeout=args.timeout, force=args.force)
    ev_zip = ensure_zenodo_zip("aunp_eval", cache_dir=cache_dir, timeout=args.timeout, force=args.force)
    aunp_records = extract_aunp_records_from_zips(tr_zip, ev_zip)

    out_summary: dict[str, Any] = {
        "aunp_autonomous_17786205": {
            "n_records": len(aunp_records),
            "train_zip": str(tr_zip),
            "eval_zip": str(ev_zip),
        }
    }

    if args.export_resources:
        n_bytes = write_aunp_attribution_csv(aunp_records, Path(args.aunp_out))
        out_summary["aunp_autonomous_17786205"]["resource_csv"] = str(args.aunp_out)
        out_summary["aunp_autonomous_17786205"]["resource_bytes"] = n_bytes

    if args.attribute:
        aunp_attr = run_synthesis_attribution_pipeline(aunp_records)
        alab_attr = run_synthesis_attribution_pipeline(build_alab_reference_synthesis_fixtures())
        out_summary["attribution"] = {
            "aunp_autonomous_17786205": {k: v for k, v in aunp_attr.items() if k != "packets"},
            "alab_solid_state_synthesis": {k: v for k, v in alab_attr.items() if k != "packets"},
        }

    if args.json:
        print(json.dumps(out_summary, indent=2))
    else:
        print(f"Verified 10.5281/zenodo.17786205 archives: {len(aunp_records)} AuNP synthesis logs")
        if args.export_resources:
            print(
                f"Exported CC-BY-4.0 resource CSV: {args.aunp_out} "
                f"({out_summary['aunp_autonomous_17786205']['resource_bytes']} B)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
