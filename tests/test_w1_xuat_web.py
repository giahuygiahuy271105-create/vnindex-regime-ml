"""Kiểm tra W1: đối chiếu với Bảng 7, drawdown tuần giữ điểm đáy, khoảng tín hiệu, script dừng khi lệch."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import w1_xuat_web as w  # noqa: E402


def _du_lieu_gia(n=60, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2016-01-04", periods=n)
    RET = pd.DataFrame({c: rng.normal(0, 0.01, n) for c in w.CHIEN_LUOC}, index=idx)
    W = (1 + RET).cumprod()
    B7 = pd.DataFrame({"tai_san_cuoi": W.iloc[-1], "max_drawdown": (W / W.cummax() - 1).min()})
    vni = pd.Series(600 * W["buy_hold"].to_numpy(), index=idx)
    nhan = pd.Series(0, index=idx)
    nhan.iloc[20:31] = 1
    S = pd.DataFrame({c: 0 for c in w.TIN_HIEU}, index=idx)
    S.iloc[22:26, 0] = 1
    S.iloc[40:42, 0] = 1
    return RET, B7, vni, nhan, S


def test_khop_bang7_va_day_tuan():
    RET, B7, vni, nhan, S = _du_lieu_gia()
    du, dong = w.xay_du_lieu(RET, B7, vni, nhan, S)
    assert all("khớp" in d for d in dong[:len(w.CHIEN_LUOC)])
    for c in w.CHIEN_LUOC:
        assert abs(min(du["sut_giam"][c]) - round(float(B7.loc[c, "max_drawdown"]), 4)) < 1e-12
        assert abs(du["tai_san"][c][-1] - round(float(B7.loc[c, "tai_san_cuoi"]), 4)) < 1e-12


def test_khoang_tin_hieu_va_nhan():
    RET, B7, vni, nhan, S = _du_lieu_gia()
    du, _ = w.xay_du_lieu(RET, B7, vni, nhan, S)
    idx = vni.index
    assert du["bear_lt"] == [[idx[20].strftime("%Y-%m-%d"), idx[30].strftime("%Y-%m-%d")]]
    assert len(du["tin_hieu_bear"]["A_logistic"]) == 2
    assert du["tin_hieu_bear"]["jump"] == []
    assert du["bear_lt_vat_moc"] is False
    du2, dong2 = w.xay_du_lieu(RET, B7, vni, nhan, S, vat_moc=True)
    assert du2["bear_lt_vat_moc"] is True and "vắt mốc" in dong2[-1]


def test_dung_khi_lech_bang7():
    RET, B7, vni, nhan, S = _du_lieu_gia()
    B7.loc["A_logistic", "tai_san_cuoi"] += 1e-6
    with pytest.raises(ValueError):
        w.xay_du_lieu(RET, B7, vni, nhan, S)


def test_ghi_js_doc_lai_duoc(tmp_path):
    RET, B7, vni, nhan, S = _du_lieu_gia()
    du, _ = w.xay_du_lieu(RET, B7, vni, nhan, S)
    p = tmp_path / "du_lieu_web.js"
    w.ghi_js(du, p)
    txt = p.read_text(encoding="utf-8")
    js = txt.split("window.DU_LIEU_WEB = ", 1)[1].rstrip().rstrip(";")
    assert json.loads(js)["nguon"] == "scripts/w1_xuat_web.py"
