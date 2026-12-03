"""Kiểm tra M1 (scripts/m1_tang2.py). Chạy: python -m pytest tests/test_m1.py -q

Năm test của kế hoạch M1 và test thêm cho HAC:
1. Nhãn tại τ không đổi khi thêm dữ liệu sau τ (Jump Model fit chỉ trên dữ liệu <= τ; t* chỉ dùng giá <= τ).
2. Bước lọc vĩ mô chỉ nhận dữ liệu huấn luyện của lần fit đó.
3. Z-score chỉ trên dữ liệu huấn luyện; breadth theo giai đoạn biên độ; thiếu giai đoạn thì báo lỗi nếu chưa có quy tắc.
4. Quy tắc ngưỡng: tín hiệu luôn bật bị loại; hòa -> gần 0,5; nhãn C một lớp -> 0,5; không ngưỡng nào đạt -> 0,95.
5. Cắt chuỗi: xác suất OOS của một mốc không đổi khi dữ liệu bị cắt ngay sau đoạn dự báo của mốc đó.
6. HAC (Newey & West 1994): số trễ n đúng công thức; với nhiễu độc lập gần sai số chuẩn OLS; với nhiễu tự tương quan
   dương thì lớn hơn OLS.
7. Làm mượt (Q011): EWM chỉ dùng dữ liệu đến t; h = 0 không đổi; nối liền qua các mốc bằng EWM trên chuỗi ghép;
   quy tắc chọn h (đạt điều kiện báo động giả, BAC cao nhất, hòa -> h nhỏ hơn).
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import m1_tang2 as m1  # noqa: E402

CO_DU_LIEU = (m1.PROC / "f1_feature.csv").exists() and (m1.PROC / "d1_vnindex.csv").exists()


def _ols_t(x, z):
    Z = np.column_stack([np.ones(len(x)), z])
    b = np.linalg.lstsq(Z, x, rcond=None)[0]
    u = x - Z @ b
    s2 = u @ u / (len(x) - 2)
    V = s2 * np.linalg.inv(Z.T @ Z)
    return b[1] / math.sqrt(V[1, 1])


def _bear(T, rng, p=0.98):
    s = np.zeros(T, int)
    for t in range(1, T):
        s[t] = s[t - 1] if rng.random() < p else 1 - s[t - 1]
    return s


def test_hac_iid_gan_ols_va_tu_tuong_quan_lon_hon():
    rng = np.random.default_rng(0)
    T = 3000
    z = _bear(T, rng)
    x = 0.1 * z + rng.standard_normal(T)
    t_hac, _, _ = m1.hac_t(x, z)
    assert abs(t_hac / _ols_t(x, z) - 1) < 0.25
    e = np.zeros(T)
    for t in range(1, T):
        e[t] = 0.9 * e[t - 1] + rng.standard_normal()
    x2 = 0.1 * z + e
    t2, _, _ = m1.hac_t(x2, z)
    assert abs(t2) < abs(_ols_t(x2, z))
    assert np.isnan(m1.hac_t(x, np.zeros(T))[0])


def test_hac_so_tre():
    assert int(math.floor(4 * (100 / 100) ** (2 / 9))) == 4


def _F():
    idx = pd.bdate_range("2011-01-03", "2014-12-31")
    rng = np.random.default_rng(1)
    F = pd.DataFrame({c: rng.standard_normal(len(idx)) for c in m1.GIA + m1.VI_MO + m1.BREADTH}, index=idx)
    F.loc[idx >= m1.BIEN_7, "br_F1"] += 5.0
    return F, idx


def test_zscore_chi_tren_huan_luyen_va_theo_bien_do():
    F, idx = _F()
    tr = idx[idx <= "2014-06-30"]
    st, co = m1.zscore_fit(F, tr, ["dd10", "br_F1"])
    assert st["dd10"][0] == pytest.approx(F.loc[tr, "dd10"].mean())
    assert st[("br_F1", "7")][0] == pytest.approx(F.loc[tr[tr >= m1.BIEN_7], "br_F1"].mean())
    assert st[("br_F1", "5")][0] == pytest.approx(F.loc[tr[tr < m1.BIEN_7], "br_F1"].mean())
    F2 = F.copy()
    F2.loc[idx > "2014-06-30", ["dd10", "br_F1"]] = 1e6                # dữ liệu sau huấn luyện không ảnh hưởng
    st2, _ = m1.zscore_fit(F2, tr, ["dd10", "br_F1"])
    assert st2 == st and co == []
    tr_ngan = idx[idx <= "2013-03-01"]                                     # chỉ khoảng 35 phiên biên ±7%
    with pytest.raises(ValueError):
        m1.zscore_fit(F, tr_ngan, ["br_F1"])
    st3, co3 = m1.zscore_fit(F, tr_ngan, ["br_F1"], tau_idx=idx[idx <= "2014-06-30"], breadth_rule="tau")
    assert co3 and st3[("br_F1", "7")][0] == pytest.approx(F.loc[idx[(idx >= m1.BIEN_7) & (idx <= "2014-06-30")],
                                                                    "br_F1"].mean())


def test_loc_vi_mo_chi_nhan_du_lieu_huan_luyen(monkeypatch):
    F, idx = _F()
    tr = idx[:500]
    seen = []
    orig = m1.hac_t

    def spy(x, b):
        seen.append(len(x))
        return orig(x, b)

    monkeypatch.setattr(m1, "hac_t", spy)
    keep, _ = m1.loc_vi_mo(F, tr, _bear(500, np.random.default_rng(2)))
    assert seen == [500] * len(m1.VI_MO)


def test_quy_tac_nguong():
    lab = np.array([0] * 60 + [1] * 40 + [0] * 60)
    prob = np.r_[np.full(60, 0.2), np.full(40, 0.7), np.full(60, 0.2)]
    thr, co = m1.chon_nguong(prob, lab, fa_moc=10.0, phien_nam=252)
    assert co == "" and thr == 0.5                                   # BAC = 1 cho 0,2 <= thr < 0,7; gần 0,5 nhất
    thr1, co1 = m1.chon_nguong(np.full(160, 0.99), lab, 10.0, 252)
    assert (thr1, co1) == (0.95, "khong_nguong_dat")               # mọi ngưỡng cho tín hiệu luôn bật -> bị loại
    assert m1.chon_nguong(prob, lab, 10.0, 252, mot_lop=True) == (0.5, "nhan_C_mot_lop")
    noisy = np.r_[np.tile([0.2, 0.8], 30), np.full(40, 0.9), np.full(60, 0.1)]
    thr2, co2 = m1.chon_nguong(noisy, lab, fa_moc=0.0, phien_nam=252)
    assert thr2 >= 0.8 and co2 == ""                                 # báo động giả phải <= 0 -> chỉ ngưỡng cao đạt


@pytest.mark.skipif(not CO_DU_LIEU, reason="cần data/processed")
@pytest.mark.parametrize("pb,rule", [("A", None), ("B", "tau")])
def test_cat_chuoi_va_nhan_tai_tau(monkeypatch, pb, rule):
    """Cắt dữ liệu ngay tại τ+1: xác suất của phiên τ+1, xác suất trên V, nhãn LT trên V và báo động giả của Jump Model
    trên V không đổi. Chỉ dùng dữ liệu đến 31/12/2015 (mốc thử 2013); V = 252 phiên để phiên bản B (từ 2009) đủ đoạn C
    và quy tắc breadth dự phòng (Q010 mục 6) được kích hoạt."""
    monkeypatch.setattr(m1, "V_LEN", 252)
    r, close, F, X = m1.load_all(den="2015-12-31")
    assert r.index.max() <= pd.Timestamp("2015-12-31") and F.index.max() <= pd.Timestamp("2015-12-31")
    ctx = dict(r=r, close=close, F=F, X=X, phien_nam=m1.phien_moi_nam(r.index))
    taus = m1.t1.refit_points(r.index, "2012-12-31")
    k = 6
    tau, end = taus[k], taus[k + 1]
    rows, probs, idxO = m1.mot_moc(ctx, k, tau, end, pb, ("logistic",), 5 / 3, {pb: 0.1}, rule)
    cut = r.index[tau + 1]
    r2, close2, F2 = r.loc[:cut], close.loc[:cut], F.loc[:cut]
    ctx2 = dict(r=r2, close=close2, F=F2, X=m1.m.jump_features(r2.to_numpy(float) / 100.0), phien_nam=ctx["phien_nam"])
    rows2, probs2, idxO2 = m1.mot_moc(ctx2, k, tau, tau + 1, pb, ("logistic",), 5 / 3, {pb: 0.1}, rule)
    a, b = probs["logistic"], probs2["logistic"]
    assert len(idxO2) == 1 and idxO2[0] == idxO[0]
    assert a["pO"][0] == pytest.approx(b["pO"][0], abs=1e-12)
    assert np.allclose(a["pV"], b["pV"]) and np.array_equal(a["lab_V"], b["lab_V"]) and a["fa_jm"] == b["fa_jm"]
    assert rows[0]["t_sao"] == rows2[0]["t_sao"] and rows[0]["vi_mo_T"] == rows2[0]["vi_mo_T"]
    assert pd.Timestamp(rows[0]["V_den"]) == pd.Timestamp(rows[0]["t_sao"]) <= r.index[tau]
    if pb == "B":
        assert rows[0]["co_zscore"] != ""                  # quy tắc dự phòng đã được kích hoạt



def test_ewm_nhan_qua_va_noi_lien():
    p = np.random.default_rng(5).random(300)
    full = m1.ewm_prob(p, 4)
    for t in (0, 1, 57, 299):
        assert full[t] == pytest.approx(m1.ewm_prob(p[:t + 1], 4)[-1])
    assert np.array_equal(m1.ewm_prob(p, 0), p)
    a = 1 - 0.5 ** (1 / 2)
    assert m1.ewm_prob(p, 2)[1] == pytest.approx((1 - a) * p[0] + a * p[1])
    part1 = m1.ewm_prob(p[:100], 2)
    part2 = m1.ewm_prob(p[100:], 2, init=part1[-1])
    assert np.allclose(np.r_[part1, part2], m1.ewm_prob(p, 2))


def test_gan_tin_hieu_noi_lien_qua_moc():
    rng = np.random.default_rng(6)
    lab = np.r_[np.zeros(100, int), np.ones(50, int), np.zeros(100, int)]
    recs = []
    pO_all = []
    for k in range(3):
        pO = rng.random(21)
        pO_all.append(pO)
        rec = {"pV": rng.random(250), "pO": pO, "mot_lop": False, "lab_V": lab, "fa_jm": 50.0}
        recs.append((k, rec, [f"d{k}_{i}" for i in range(21)]))
    rows, info = m1.gan_tin_hieu(recs[::-1], 4, 252)                   # thứ tự đưa vào không quan trọng
    ps = np.array([r[3] for r in rows])
    assert np.allclose(ps, m1.ewm_prob(np.concatenate(pO_all), 4))
    assert [r[1] for r in rows][:21] == [0] * 21 and len(info) == 3


def test_chon_h():
    lab = np.array([0] * 100 + [1] * 60 + [0] * 100)
    noise = np.random.default_rng(7).random(260) * 0.6
    p = np.clip(np.where(lab == 1, 0.5, 0.1) + noise * np.r_[np.tile([1, 0], 50), np.ones(60) * 0.5, np.tile([1, 0], 50)], 0, 1)
    rec = {"pV": p, "pO": p, "mot_lop": False, "lab_V": lab, "fa_jm": 0.4}
    h, bang = m1.chon_h(rec, 252)
    dat = [int(k) for k, v in bang.items() if v["co"] == ""]
    if dat:
        best = max(bang[str(x)]["bac_V"] for x in dat)
        assert h == min(x for x in dat if abs(bang[str(x)]["bac_V"] - best) < 1e-12)
    else:
        assert h == min(m1.H_GRID, key=lambda x: (bang[str(x)]["fa_V"], x))


def test_bo_doan_2008():
    d = pd.bdate_range("2007-01-01", "2009-12-31")
    a, b = 0, len(d)
    full = m1.chi_so_huan_luyen(d, a, b, "A")
    bo = m1.chi_so_huan_luyen(d, a, b, "A_bo08")
    bi_bo = d[np.setdiff1d(full, bo)]
    assert bi_bo.min() == pd.Timestamp("2008-03-27") and bi_bo.max() == pd.Timestamp("2008-08-15")
    assert len(full) - len(bo) == len(pd.bdate_range("2008-03-27", "2008-08-15"))


def test_fit_predict_khong_co_phien_oos():
    rng = np.random.default_rng(0)
    Xtr, ytr = rng.normal(size=(50, 3)), np.r_[np.zeros(25, int), np.ones(25, int)]
    p, mot_lop = m1.fit_predict("logistic", Xtr, ytr, np.empty((0, 3)), 0.1)
    assert p.shape == (0,) and mot_lop is False


def test_chia_fold_e0_nhu_cu_va_khoang_loai():
    n = 1003
    for (tr, te), te_cu in zip(m1.chia_fold(n, 5, 0), np.array_split(np.arange(n), 5)):
        assert np.array_equal(te, te_cu) and np.array_equal(tr, np.setdiff1d(np.arange(n), te_cu))
    for tr, te in m1.chia_fold(n, 5, 63):
        d = np.minimum(np.abs(tr[:, None] - te[None, :]).min(axis=1), 10 ** 9)
        assert (d > 63).all()                             # không phiên train nào cách khối test <= 63 phiên
        assert len(tr) >= n - len(te) - 2 * 63
