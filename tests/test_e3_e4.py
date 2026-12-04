"""Kiểm tra E3–E4: chấm một cặp ở biến thể, bảng giữ biến vĩ mô."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import e3_e4_do_nhay as x  # noqa: E402


def test_cham_cap_nhanh_hon_ca_5_dot_va_fa_thap_hon():
    idx = pd.bdate_range("2016-01-04", periods=400)
    lab = np.zeros(400, int)
    for s in (40, 110, 180, 250, 320):
        lab[s:s + 30] = 1
    lab_full = pd.Series(lab, index=idx)
    a = np.zeros(400, int)
    b = np.zeros(400, int)
    for s in (40, 110, 180, 250, 320):
        a[s + 2:s + 30] = 1
        b[s + 5:s + 30] = 1
    b[370:375] = 1                                                    # một báo động giả của mốc
    r = x.cham_cap(a, b, lab_full, idx, 20, 250.0)
    assert (r["k_nhanh_hon"], r["n"]) == (5, 5) and abs(r["p_sign"] - 1 / 32) < 1e-12
    assert r["dieu_kien_fa"] and r["dat"]


def test_bang_vi_mo_ty_le_theo_giai_doan():
    moc = pd.DataFrame({"phien_ban": "A", "ho": "logistic",
                        "tau": ["2016-06-30", "2020-06-30", "2023-06-30", "2024-06-28"],
                        "vi_mo_T": ["vm4_vix_dl;vm1_dgs2_d", "vm4_vix_dl;vm1_dgs2_d", "vm4_vix_dl", "vm4_vix_dl"],
                        "t_hac_T": ['{"vm1_dgs2_d": -2.5, "vm4_vix_dl": 3.0}'] * 4})
    B = x.bang_vi_mo(moc).set_index("bien")
    assert B.loc["vm4_vix_dl", "ty_le_giu_toan_mau"] == 1.0
    assert B.loc["vm1_dgs2_d", "ty_le_giu_2016_2022"] == 1.0 and B.loc["vm1_dgs2_d", "ty_le_giu_2023_2025"] == 0.0
    assert B.loc["vm1_dgs2_d", "t_hac_trung_vi"] == -2.5
