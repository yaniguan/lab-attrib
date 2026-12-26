"""Tests for the results receipt drift check and COD canonical pin verification (issue #28)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import benchmark_real_spectra as brs  # noqa: E402
import check_receipt_drift as drift  # noqa: E402


def test_strip_nondeterministic_drops_timing_and_hardware_only() -> None:
    payload = {
        "elapsed_seconds": 1.0,
        "hardware": {"os": "Linux"},
        "score": 0.5,
        "nested": {"plate_384_p50_ms": 2.0, "spectra_per_sec": 3.0, "f1": 0.9},
        "rows": [{"search_seconds_mean": 0.1, "tp": 3}],
    }
    assert drift.strip_nondeterministic(payload) == {
        "score": 0.5,
        "nested": {"f1": 0.9},
        "rows": [{"tp": 3}],
    }


def test_diff_values_reports_changed_missing_and_extra_fields() -> None:
    diffs = drift.diff_values({"a": 1, "b": [1, 2]}, {"a": 2, "c": 3})
    assert any(d.startswith("/a:") for d in diffs)
    assert any(d.startswith("/b: missing") for d in diffs)
    assert any(d.startswith("/c: unexpected") for d in diffs)
    assert drift.diff_values({"a": [1.0]}, {"a": [1.0]}) == []


def test_cod_canonical_digest_ignores_keyword_expansion_but_not_structure() -> None:
    asset = next(a for a in brs.PINNED_REAL_SPECTRA_ASSETS if a.asset_id == "cod_quartz_cif")
    body = b"data_9009666\n_cell_length_a 4.9158\n"
    vilnius = b"#$Date: 2024-05-06 10:39:41 +0300 (Mon, 06 May 2024) $\n#$Revision: 291735 $\n" + body
    ugr = b"#$Date: 2024-05-06 09:39:41 +0200 (Mon 06 de May de 2024) $\n#$Revision: 291735 $\n" + body
    assert brs.canonical_cod_cif_bytes(vilnius) == brs.canonical_cod_cif_bytes(ugr)
    digest = hashlib.sha256(brs.canonical_cod_cif_bytes(vilnius)).hexdigest()
    assert digest != brs.COD_CANONICAL_SHA256[asset.asset_id]
    assert not brs.pinned_asset_matches(asset, vilnius)
    changed = vilnius.replace(b"4.9158", b"4.9999")
    assert brs.canonical_cod_cif_bytes(changed) != brs.canonical_cod_cif_bytes(vilnius)


def test_cached_cod_cifs_match_canonical_pins() -> None:
    data_dir = REPO_ROOT / "data" / "open_datasets" / "real_benchmark"
    checked = 0
    for asset in brs.PINNED_REAL_SPECTRA_ASSETS:
        if asset.asset_id not in brs.COD_CANONICAL_SHA256:
            continue
        path = data_dir / asset.relative_path
        if path.is_file():
            assert brs.pinned_asset_matches(asset, path.read_bytes()), asset.asset_id
            checked += 1
        assert brs.pinned_asset_urls(asset)[0] == asset.url
        assert len(brs.pinned_asset_urls(asset)) == 2
    assert set(brs.COD_CANONICAL_SHA256) == {
        a.asset_id for a in brs.PINNED_REAL_SPECTRA_ASSETS if a.url.startswith(brs.COD_CIF_PRIMARY_PREFIX)
    }


def test_non_cod_assets_keep_strict_byte_pins() -> None:
    for asset in brs.PINNED_REAL_SPECTRA_ASSETS:
        if not asset.url.startswith(brs.COD_CIF_PRIMARY_PREFIX):
            assert asset.asset_id not in brs.COD_CANONICAL_SHA256
            assert brs.pinned_asset_urls(asset) == [asset.url]
