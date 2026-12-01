"""Kiểm tra lõi tầng 1 (scripts/mo_hinh.py) và metric (scripts/metric.py). Chạy: python -m pytest tests/test_mo_hinh.py -q

1. Log-likelihood nhanh cho K = 2 khớp bộ lọc Hamilton của dgp.py.
2. Ước lượng HMM: likelihood tại nghiệm không thấp hơn tại tham số thật; phục hồi tham số trên chuỗi dài (chậm, MO_HINH_CHAM=1).
3. Quy hoạch động của Jump Model cho mục tiêu bằng cực tiểu duyệt mọi đường khi T nhỏ.
4. Tín hiệu Jump Model theo cửa sổ (tính đồng thời) khớp quy hoạch động chạy riêng trên từng cửa sổ.
5. Test cắt chuỗi: tín hiệu tại t tính với dữ liệu đến t bằng tín hiệu tại t tính với cả chuỗi (HMM, feature, Jump Model).
6. Metric Proposal 5.2 khớp ví dụ tính tay.
"""
import itertools
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import metric as mt  # noqa: E402
import mo_hinh as m  # noqa: E402
import dgp as g  # noqa: E402


def _params(dist):
    d = {"c": np.array([0.1, -0.3]), "sigma": np.array([0.8, 1.6]), "p": np.array([0.97, 0.9]),
         "nu": 6.0 if dist == "t" else None}
    d["P"] = g.trans_matrix(d["p"])
    return d


@pytest.mark.parametrize("dist", ["norm", "t"])
@pytest.mark.parametrize("T", [1, 2, 7, 740, 3001])
def test_loglik_k2_matches_hamilton(dist, T):
    model = m.HMM(dist)
    d = _params(dist)
    y = np.random.default_rng(T).standard_normal(T) * 1.3
    lf = model.logf(y, d)
    ref, _ = g.hamilton_filter(lf, d["P"], g.stationary(d["P"]))
    assert abs(m.loglik_k2(lf, d["P"], g.stationary(d["P"])) - ref) < 1e-8 * max(1.0, abs(ref))


def test_student_t_equals_carry_with_phi_zero():
    """Student-t HMM = mô hình carry (MS-AR(1)-t) của dgp.py với phi = 0 (khi nu < 40)."""
    model = m.HMM("t")
    d = _params("t")
    y = np.random.default_rng(5).standard_normal(300)
    spec = g.Spec("carry", dist="t")
    dc = dict(d, phi=np.zeros(2))
    lf_carry = spec.logf(np.concatenate([[0.0], y]), dc)
    assert np.allclose(lf_carry, model.logf(y, d))


@pytest.mark.parametrize("dist", ["norm", "t"])
def test_fit_not_worse_than_truth(dist):
    model = m.HMM(dist)
    d = _params(dist)
    spec = g.Spec("ms_gauss") if dist == "norm" else g.Spec("carry", dist="t")
    dd = dict(d, phi=np.zeros(2))
    y, _ = spec.simulate(dd, 740, np.random.default_rng(11))
    res = m.fit_hmm(model, y, n_random=4, seed=1)
    assert res.loglik >= model.loglik(y, d) - 1e-6
    assert res.params["sigma"][1] > res.params["sigma"][0]             # Bear (sigma cao hơn) ở chỉ số 1
    assert res.best_start in ("du_lieu", "ngau_nhien")


def test_fit_walk_forward_uses_previous_start():
    model = m.HMM("norm")
    d = _params("norm")
    y, _ = g.Spec("ms_gauss").simulate(dict(d, phi=np.zeros(2)), 740, np.random.default_rng(3))
    first = m.fit_hmm(model, y, n_random=4, seed=1)
    again = m.fit_hmm(model, y, n_random=3, seed=2, prev=first.params)
    assert again.loglik >= first.loglik - 1e-6


@pytest.mark.skipif(os.environ.get("MO_HINH_CHAM") != "1", reason="chậm; đặt MO_HINH_CHAM=1 để chạy")
@pytest.mark.parametrize("dist", ["norm", "t"])
def test_recovery_long(dist):
    model = m.HMM(dist)
    d = _params(dist)
    spec = g.Spec("ms_gauss") if dist == "norm" else g.Spec("carry", dist="t")
    y, _ = spec.simulate(dict(d, phi=np.zeros(2)), 20_000, np.random.default_rng(7))
    est = m.fit_hmm(model, y, n_random=2, seed=1).params
    assert np.allclose(est["c"], d["c"], atol=0.06)
    assert np.allclose(est["sigma"], d["sigma"], rtol=0.06)
    assert np.allclose(est["p"], d["p"], atol=0.02)
    if dist == "t":
        assert abs(est["nu"] - d["nu"]) < 1.5


# ---------------------------------------------------------------------------------------------------- Jump Model
def _brute_dp(L, lam):
    T = L.shape[0]
    best = np.inf
    for path in itertools.product(range(2), repeat=T):
        v = sum(L[t, path[t]] for t in range(T)) + lam * sum(path[t] != path[t - 1] for t in range(1, T))
        best = min(best, v)
    return best


@pytest.mark.parametrize("lam", [0.0, 0.3, 2.0, 50.0])
def test_dp_path_matches_brute_force(lam):
    L = np.random.default_rng(int(lam * 10)).random((10, 2)) * 2
    s, obj = m.dp_path(L, lam)
    assert abs(obj - _brute_dp(L, lam)) < 1e-12
    assert abs(obj - (L[np.arange(10), s].sum() + lam * np.count_nonzero(np.diff(s)))) < 1e-12


def _last_state_explicit(L, lam):
    """Trạng thái cuối của quy hoạch động đầy đủ (dạng V, không dạng chênh lệch)."""
    V = L[0].copy()
    for t in range(1, len(L)):
        V = np.array([L[t, 0] + min(V[0], V[1] + lam), L[t, 1] + min(V[1], V[0] + lam)])
    return int(V[1] < V[0])


@pytest.mark.parametrize("lam", [0.5, 5.0, 50.0])
def test_jump_online_matches_explicit_windows(lam):
    rng = np.random.default_rng(1)
    r = rng.standard_normal(400) * 1.2
    X = m.jump_features(r / 100)
    fit = m.fit_jump(X[:200], r[:200], lam, seed=1)
    W = 60
    sig = m.jump_online(X, fit, W, start=0)
    Z = (X - fit.mu) / fit.sd
    L = m._losses(Z, fit.theta)
    for t in [0, 1, 30, 59, 60, 61, 200, 399]:
        b = max(0, t - W + 1)
        assert sig[t] == _last_state_explicit(L[b:t + 1], lam), t
    full = m.jump_full_history(X, fit)
    assert full[-1] == _last_state_explicit(L, lam)


def test_jump_fit_objective_and_labels():
    rng = np.random.default_rng(4)
    d = _params("norm")
    y, s_true = g.Spec("ms_gauss").simulate(dict(d, phi=np.zeros(2)), 740, rng)
    X = m.jump_features(y / 100)
    fit = m.fit_jump(X, y, lam=50.0, seed=2)
    Z = (X - fit.mu) / fit.sd
    L = m._losses(Z, fit.theta)
    s = fit.states_train
    assert abs(L[np.arange(len(s)), s].sum() + 50.0 * np.count_nonzero(np.diff(s)) - fit.objective) < 1e-8
    if not fit.one_state:
        assert y[s == 1].std() >= y[s == 0].std()                     # Bear = độ lệch chuẩn cao hơn
    assert all(1 <= n <= 10 for n in fit.n_iter)


# ---------------------------------------------------------------------------------------------------- cắt chuỗi
def test_cut_series_hmm_features_jump():
    rng = np.random.default_rng(9)
    r = rng.standard_normal(500)
    model = m.HMM("t")
    d = _params("t")
    full_p = model.filtered_bear(r, d)
    X_full = m.jump_features(r / 100)
    fit = m.fit_jump(X_full[:250], r[:250], 15.0, seed=0)
    full_j = m.jump_online(X_full, fit, 120, start=0)
    for t in [0, 10, 249, 250, 377, 499]:
        cut = r[:t + 1]
        assert abs(model.filtered_bear(cut, d)[-1] - full_p[t]) < 1e-12
        Xc = m.jump_features(cut / 100)
        assert np.allclose(Xc[-1], X_full[t])
        assert m.jump_online(Xc, fit, 120, start=t)[-1] == full_j[t]


# ---------------------------------------------------------------------------------------------------- metric
def test_metric_hand_example():
    lab = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0])
    sig = np.array([0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0])
    tab = mt.episode_table(sig, lab)
    assert [(r["bat_dau"], r["do_tre"], r["bo_lo"]) for r in tab] == [(3, 1, False), (10, None, True)]
    # t=1: chuyển 0->1, nhãn Bull, đợt bắt đầu ở 3 (trong 2 phiên) -> không phải false alarm với window >= 2
    # t=13: còn 2 phiên sau t, không có đợt Bear -> chưa xác định khi window = 20 hoặc 3; là false alarm khi window = 2
    assert mt.false_alarms(sig, lab, window=20) == ([], [13])
    assert mt.false_alarms(sig, lab, window=2) == ([13], [])
    assert mt.false_alarms(sig, lab, window=1) == ([1, 13], [])
    out = mt.summarize(sig, lab, window=20, phien_moi_nam=16)
    assert out["false_alarm"] == 0 and out["false_alarm_chua_xac_dinh"] == 1
    assert out["false_alarm_ke_ca_chua_xac_dinh"] == 1 and out["false_alarm_nam_ke_ca_chua_xac_dinh"] == 1.0
    o2 = mt.summarize(sig, lab, window=2, phien_moi_nam=14)
    assert o2["false_alarm"] == 1 and o2["false_alarm_nam"] == 1.0          # mẫu số = (16 - 2) / 14 năm
    assert out["so_dot"] == 2 and out["so_bo_lo"] == 1 and out["do_tre_trung_vi"] == 1.0
    assert out["flicker_nam"] == 6.0
    tpr, tnr = 2 / 5, 7 / 11
    assert abs(out["bac"] - (tpr + tnr) / 2) < 1e-12


def test_features_reject_percent_units():
    with pytest.raises(ValueError):
        m.jump_features(np.array([0.5, -2.3, 1.1]))


def test_jump_one_state_is_all_bull():
    r = np.random.default_rng(2).standard_normal(300) * 0.5
    X = m.jump_features(r / 100)
    fit = m.fit_jump(X, r, lam=1e6, seed=0)
    if fit.one_state:
        assert np.all(fit.states_train == 0)
        assert np.all(m.jump_online(X, fit, 100) == 0)


@pytest.mark.parametrize("lam", [0.0, 0.25, 5.0, 50.0, 1500.0])
def test_dp_path_k2_matches_generic_bitwise(lam):
    """Bản K = 2 nhanh cho cùng chuỗi trạng thái và cùng mục tiêu (từng bit) với bản tổng quát, kể cả khi có hòa."""
    rng = np.random.default_rng(int(lam * 4) + 1)
    for k in range(10):
        L = rng.random((2490, 2)) * rng.choice([0.1, 1.0, 10.0])
        if k % 3 == 0:
            L = np.round(L, 1)
        s1, o1 = m._dp_path_generic(L, lam)
        s2, o2 = m._dp_path_k2(L, lam)
        assert np.array_equal(s1, s2) and o1 == o2
