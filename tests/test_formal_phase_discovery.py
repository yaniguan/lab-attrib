"""Unit, parity, and 180x+ benchmark tests for `lab_attrib.formal_phase_discovery`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from lab_attrib.blame import AssayTelemetry
from lab_attrib.formal_phase_discovery import (
    NovelPhaseVerdict,
    build_synthetic_crystallography_catalog,
    cubic_reflection_allowed,
    discover_and_index_unknown_phase,
    encode_element_masks,
    is_forbidden_cubic_s,
    main as cli_main,
    make_catalog_phase,
    outside_elemental_hull_nat,
    outside_elemental_hull_u64,
    parse_formula_elements,
    render_phase_spectrum,
    simulate_bragg_peaks,
)
from lab_attrib.xrd_deconvolve import _catmull_rom_warp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _clean_telemetry(**overrides: int | bool) -> AssayTelemetry:
    base: dict[str, int | bool] = {
        "dispense_error_permille": 12,
        "aspiration_clean": True,
        "incubation_window_clean": True,
        "seal_intact": True,
        "positive_control_passed": True,
        "blank_uncontaminated": True,
        "detector_calibrated": True,
        "precursor_overlap_permille": 30,
        "spectral_residual_permille": 40,
        "snr_tenths": 95,
        "target_signal_present": True,
    }
    base.update(overrides)
    return AssayTelemetry(**base)  # type: ignore[arg-type]


def test_stage1_64bit_elemental_hull_pruning_sub_50us_and_zero_false_negatives() -> None:
    licl = make_catalog_phase("P-LiCl", "LiCl", "cubic_F", 5.139)
    mgcl2 = make_catalog_phase("P-MgCl2", "MgCl2", "hexagonal_P", 3.636, 5.920)
    zrcl4 = make_catalog_phase("P-ZrCl4", "ZrCl4", "cubic_P", 6.360)
    batio3 = make_catalog_phase("P-BaTiO3", "BaTiO3", "tetragonal_P", 3.992, 4.036)

    catalog = build_synthetic_crystallography_catalog(
        100_000,
        seed_known_entries=(licl, mgcl2, zrcl4, batio3),
    )

    # Warm once, then measure median latency across 9 runs
    timings_np: list[float] = []
    timings_py: list[float] = []
    idx_auto: list[int] = []
    for _ in range(9):
        idx_auto, dt_np = catalog.prune_admissible_indices(
            ("LiCl", "MgCl2", "ZrCl4"), mode="auto", use_numpy=True
        )
        idx_py, dt_py = catalog.prune_admissible_indices(
            ("LiCl", "MgCl2", "ZrCl4"), mode="auto", use_numpy=False
        )
        assert idx_auto == idx_py
        timings_np.append(dt_np)
        timings_py.append(dt_py)

    idx_vec_np, _ = catalog.prune_admissible_indices(
        ("LiCl", "MgCl2", "ZrCl4"), mode="vector_scan", use_numpy=True
    )
    idx_vec_py, _ = catalog.prune_admissible_indices(
        ("LiCl", "MgCl2", "ZrCl4"), mode="vector_scan", use_numpy=False
    )
    assert idx_auto == idx_vec_np == idx_vec_py

    # Zero false negatives on all 3 dosed precursors; BaTiO3 (Ba, Ti, O) strictly excluded
    assert 0 in idx_auto and 1 in idx_auto and 2 in idx_auto
    assert 3 not in idx_auto
    assert len(idx_auto) < 200  # > 99.8% of 100,000 phases pruned

    timings_np.sort()
    timings_py.sort()
    assert timings_np[4] < 50.0, f"Expected < 50 us hull pruning, got {timings_np[4]:.2f} us"
    assert timings_py[4] < 50.0, f"Expected < 50 us stdlib hull pruning, got {timings_py[4]:.2f} us"

    # Full 118-element IUPAC Nat bitmask check (actinides Th/U outside primary 64)
    _, uo2_nat = encode_element_masks("UO2")
    _, tho2_nat = encode_element_masks("ThO2")
    assert outside_elemental_hull_nat(uo2_nat, tho2_nat) is True
    _, u_th_o_nat = encode_element_masks(("U", "Th", "O"))
    assert outside_elemental_hull_nat(uo2_nat, u_th_o_nat) is False

    u64_licl, _ = encode_element_masks("LiCl")
    u64_nacl, _ = encode_element_masks("NaCl")
    assert outside_elemental_hull_u64(u64_licl, u64_nacl) is True
    assert parse_formula_elements("Li2MgZrCl6") == ("Li", "Mg", "Zr", "Cl")


def test_cubic_extinction_rules_and_forbidden_sums_match_lean_theorems() -> None:
    for s_forb in (7, 15, 23, 28, 31, 39, 47, 55, 60, 63):
        assert is_forbidden_cubic_s(s_forb) is True
    for s_ok in (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16, 19, 20, 24, 27, 32):
        assert is_forbidden_cubic_s(s_ok) is False

    # Mirror Guard 22 in LabAttribLean.lean
    assert cubic_reflection_allowed("cubic_P", 1, 0, 0) is True
    assert cubic_reflection_allowed("cubic_I", 1, 0, 0) is False
    assert cubic_reflection_allowed("cubic_I", 1, 1, 0) is True
    assert cubic_reflection_allowed("cubic_F", 1, 1, 0) is False
    assert cubic_reflection_allowed("cubic_F", 1, 1, 1) is True
    assert cubic_reflection_allowed("cubic_Fd-3m", 2, 0, 0) is False
    assert cubic_reflection_allowed("cubic_Fd-3m", 2, 2, 0) is True


def test_stage2_dosing_fault_instrument_shift_and_known_mixture_guards() -> None:
    grid = [10.0 + 0.05 * i for i in range(1501)]
    bao = make_catalog_phase("PREC-BaO", "BaO", "cubic_F", 5.539)
    zro2 = make_catalog_phase("PREC-ZrO2", "ZrO2", "tetragonal_P", 3.605, 5.180)
    catalog = build_synthetic_crystallography_catalog(5_000, seed_known_entries=(bao, zro2))

    s_bao = render_phase_spectrum(grid, bao.peaks_two_theta)
    s_zro2 = render_phase_spectrum(grid, zro2.peaks_two_theta)
    y_known = [0.60 * s_bao[i] + 0.40 * s_zro2[i] for i in range(len(grid))]

    # 1. Clean unreacted precursor mixture -> EXPLAINED_BY_KNOWN_CATALOG
    res_known = discover_and_index_unknown_phase(
        grid, y_known, ("BaO", "ZrO2"), catalog, _clean_telemetry()
    )
    assert res_known.verdict is NovelPhaseVerdict.EXPLAINED_BY_KNOWN_CATALOG
    assert res_known.novel_phase_certified is False

    # 2. Dosing / cavitation fault -> EXECUTION_FAULT_BLOCKED
    res_fault = discover_and_index_unknown_phase(
        grid,
        y_known,
        ("BaO", "ZrO2"),
        catalog,
        _clean_telemetry(dispense_error_permille=120, aspiration_clean=False),
    )
    assert res_fault.verdict is NovelPhaseVerdict.EXECUTION_FAULT_BLOCKED
    assert res_fault.novel_phase_certified is False
    assert res_fault.lean_theorem_tag == "LabAttribLean.execution_fault_never_certifies_novel_phase"

    # 3. Rigid sample-displacement 2-theta shift (+0.16 deg) -> INSTRUMENT_ARTIFACT_BLOCKED
    y_shifted = _catmull_rom_warp(y_known, grid, 0.16, 0.0, is_angles_deg=True)
    res_shift = discover_and_index_unknown_phase(
        grid, y_shifted, ("BaO", "ZrO2"), catalog, _clean_telemetry()
    )
    assert res_shift.verdict is NovelPhaseVerdict.INSTRUMENT_ARTIFACT_BLOCKED
    assert res_shift.artifact_shift_flagged is True
    assert res_shift.novel_phase_certified is False


@pytest.mark.parametrize(
    ("bravais_cls", "true_a", "true_c"),
    [
        ("cubic_P", 4.193, 4.193),
        ("cubic_I", 7.640, 7.640),
        ("cubic_F", 10.180, 10.180),
        ("cubic_Fd-3m", 10.420, 10.420),
        ("tetragonal_P", 4.035, 8.741),
        ("tetragonal_I", 3.884, 7.460),
        ("hexagonal_P", 6.480, 6.070),
    ],
)
def test_stage3_all_seven_symmetry_classes_and_numpy_stdlib_parity(
    bravais_cls: str,
    true_a: float,
    true_c: float,
) -> None:
    grid = [10.0 + 0.05 * i for i in range(1501)]
    licl = make_catalog_phase("PREC-LiCl", "LiCl", "cubic_F", 5.139)
    ycl3 = make_catalog_phase("PREC-YCl3", "YCl3", "hexagonal_P", 6.920, 6.440)
    catalog = build_synthetic_crystallography_catalog(4_000, seed_known_entries=(licl, ycl3))

    s_licl = render_phase_spectrum(grid, licl.peaks_two_theta)
    s_ycl3 = render_phase_spectrum(grid, ycl3.peaks_two_theta)
    novel_peaks = simulate_bragg_peaks(bravais_cls, true_a, true_c)
    s_novel = render_phase_spectrum(grid, [(tt, rel_i) for tt, rel_i, _ in novel_peaks])
    y_mix = [0.32 * s_licl[i] + 0.22 * s_ycl3[i] + 0.88 * s_novel[i] for i in range(len(grid))]

    res_np = discover_and_index_unknown_phase(
        grid, y_mix, ("LiCl", "YCl3"), catalog, _clean_telemetry(), use_numpy=True
    )
    res_py = discover_and_index_unknown_phase(
        grid, y_mix, ("LiCl", "YCl3"), catalog, _clean_telemetry(), use_numpy=False
    )

    for res in (res_np, res_py):
        assert res.verdict is NovelPhaseVerdict.NOVEL_PHASE_CERTIFIED
        assert res.novel_phase_certified is True
        assert res.indexed_bravais_class == bravais_cls
        assert res.indexed_a_angstrom == pytest.approx(true_a, rel=3e-3)
        assert res.indexed_c_angstrom == pytest.approx(true_c, rel=3e-3)
        assert len(res.try_again_top5) >= 3


def test_50k_catalog_benchmark_exceeds_180x_speedup_with_100pct_recovery(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from benchmarks.unknown_phase_discovery_bench import run_unknown_phase_benchmark

    summary = run_unknown_phase_benchmark(catalog_size=50_000)
    assert summary["catalog_size"] == 50_000
    assert summary["median_stage1_hull_filter_us"] < 50.0
    assert summary["formal_bravais_recovery_pct"] == 100.0
    assert summary["formal_lattice_recovery_pct"] == 100.0
    assert summary["fault_quarantine_controls_passed"] is True
    assert summary["wall_clock_speedup_x"] >= 180.0

    rc = cli_main(["--catalog-size", "10000", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "NOVEL_PHASE_CERTIFIED"
    assert payload["indexed_bravais_class"] == "cubic_Fd-3m"
