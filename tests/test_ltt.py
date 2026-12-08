from __future__ import annotations

import math

import pytest

from lab_attrib.ltt import calibrate_gate_ltt, hoeffding_bentkus_pvalue, min_certifiable_alpha


def test_hb_pvalue_basic_properties():
    assert hoeffding_bentkus_pvalue(0, 0, 0.1) == 1.0
    # zero errors: Hoeffding term is (1 - alpha)^n
    assert hoeffding_bentkus_pvalue(0, 17, 0.05) == pytest.approx(min(0.95**17, math.e * 0.95**17))
    assert hoeffding_bentkus_pvalue(5, 100, 0.2) < hoeffding_bentkus_pvalue(15, 100, 0.2)
    assert hoeffding_bentkus_pvalue(30, 100, 0.2) == 1.0 or hoeffding_bentkus_pvalue(30, 100, 0.2) > 0.5
    with pytest.raises(ValueError):
        hoeffding_bentkus_pvalue(1, 10, 0.0)
    with pytest.raises(ValueError):
        hoeffding_bentkus_pvalue(11, 10, 0.1)


def test_min_certifiable_alpha_zero_errors():
    a = min_certifiable_alpha(17, 0.1)
    assert hoeffding_bentkus_pvalue(0, 17, a) <= 0.1 + 1e-9
    assert hoeffding_bentkus_pvalue(0, 17, a - 0.01) > 0.1
    assert min_certifiable_alpha(0, 0.1) == 1.0
    assert min_certifiable_alpha(200, 0.1) < min_certifiable_alpha(20, 0.1)


def _cases():
    # score in [0, 1]; errors concentrated at low scores
    out = []
    for i in range(4000):
        s = i / 4000
        out.append({"score": s, "wrong": (i % 10 == 0) if s > 0.5 else (i % 2 == 0)})
    return out


def test_ltt_fixed_sequence_certifies_strict_prefix():
    cases = _cases()
    configs = [{"t": t} for t in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)]
    res = calibrate_gate_ltt(configs, lambda c, x: x["score"] >= c["t"], lambda x: x["wrong"], cases,
                             alpha=0.2, delta=0.1, risk_type="fdr_certified_positive", label_source="test")
    assert res.certified == list(range(len(res.certified)))
    assert res.chosen == res.certified[-1]
    assert configs[res.chosen]["t"] == 0.4  # FDR 0.167 at 0.4, 0.214 at 0.3
    cert = res.certificate
    assert cert is not None and cert.p_value <= 0.1 and cert.n_errors <= cert.n_decisions
    assert len(cert.sha256()) == 64 and cert.to_dict()["risk_type"] == "fdr_certified_positive"


def test_ltt_skips_configs_without_decisions_and_stops_on_failure():
    cases = _cases()
    configs = [{"t": 2.0}, {"t": 0.6}, {"t": 0.0}]
    res = calibrate_gate_ltt(configs, lambda c, x: x["score"] >= c["t"], lambda x: x["wrong"], cases,
                             alpha=0.2, delta=0.1, risk_type="fdr_certified_positive", label_source="test")
    assert math.isnan(res.p_values[0])
    assert 1 in res.certified and 2 not in res.certified


def test_ltt_none_certified():
    cases = [{"score": 1.0, "wrong": True}] * 10
    res = calibrate_gate_ltt([{"t": 0.5}], lambda c, x: True, lambda x: x["wrong"], cases,
                             alpha=0.1, delta=0.1, risk_type="fdr_certified_positive", label_source="test")
    assert res.chosen is None and res.certificate is None
