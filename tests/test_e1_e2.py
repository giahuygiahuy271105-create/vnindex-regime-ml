"""Kiểm tra bộ chấm OOS (scripts/e1_e2_cham_oos.py): sign test, quy tắc bỏ lỡ và hòa, Q007, cờ bật sẵn, HAC, loss cân bằng."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import e1_e2_cham_oos as e  # noqa: E402
import metric as mt  # noqa: E402


def test_sign_test_p():
    assert e.sign_test_tre([1, 2, 3, 4, 5], [9, 9, 9, 9, 9])[2] == 1 / 32
    k, n, p = e.sign_test_tre([1, 2, 3, 4, 9], [9, 9, 9, 9, 9])          # 4 nhanh hơn, 1 hòa
    assert (k, n) == (4, 5) and abs(p - 6 / 32) < 1e-12


def test_bo_lo_cham_nhat_va_hoa():
    k, n, _ = e.sign_test_tre([30, None, None], [None, 5, None])
    assert (k, n) == (1, 3)                                              # bỏ lỡ = chậm nhất; cùng bỏ lỡ = hòa, vẫn trong n


def test_dot_vat_moc_q007():
    idx = pd.bdate_range("2015-12-28", periods=12)
    nhan = pd.Series([0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0], index=idx)
    oos = idx[idx >= pd.Timestamp("2016-01-01")]
    dots = e.dot_bear_oos(nhan, oos)
    assert dots[0]["vat_moc"] is True and dots[0]["bat_dau"] == 0
    assert dots[1]["vat_moc"] is False


def test_bat_san_tai_dinh():
    sig = np.array([0, 1, 1, 1, 0])
    assert e.tre_mot_dot(sig, 2, 3) == (0, True)                         # đã bật tại đỉnh (phiên 1)
    assert e.tre_mot_dot(np.array([0, 0, 0, 1, 0]), 2, 3) == (1, False)
    assert e.tre_mot_dot(np.array([0, 0, 0, 0, 0]), 2, 3) == (None, False)


def test_hac_gan_iid():
    rng = np.random.default_rng(1)
    d = rng.normal(size=4000)
    se = e.hac_se_trung_binh(d)
    assert abs(se / (d.std() / np.sqrt(len(d))) - 1) < 0.2


def test_loss_can_bang_bang_1_tru_bac():
    rng = np.random.default_rng(2)
    lab = (rng.random(500) < 0.3).astype(int)
    sig = (rng.random(500) < 0.4).astype(int)
    assert abs(e.loss_can_bang(sig, lab).mean() - (1 - mt.balanced_accuracy(sig, lab))) < 1e-12


def test_bao_dong_gia_trong_dot_vat_moc_khong_tinh():
    idx = pd.bdate_range("2016-01-04", periods=60)
    lab = pd.Series([1] * 10 + [0] * 50, index=idx)
    sig = pd.Series([0] * 3 + [1] * 4 + [0] * 53, index=idx)            # bật trong lúc nhãn Bear (đợt vắt mốc)
    dots = [{"bat_dau": 0, "ket_thuc": 9, "vat_moc": True}]
    out = e.cham_mot_mo_hinh(sig, lab, dots, np.zeros(60, bool), 250.0, idx)["toan_mau"]
    assert out["false_alarm"] == 0 and out["so_dot"] == 0


def test_muc_tra_loi_q016():
    assert e.tra_loi({"dat": True, "dieu_kien_fa": True}) == "CÓ"
    assert e.tra_loi({"dat": False, "dieu_kien_fa": False}) == "KHÔNG"                # báo động giả cao hơn
    assert e.tra_loi({"dat": False, "dieu_kien_fa": True}) == "CHƯA ĐỦ BẰNG CHỨNG"    # chỉ sign test không bác bỏ H0
    assert set(e.CAP) == {"RQ2.1", "RQ2.2"}
