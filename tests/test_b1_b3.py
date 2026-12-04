"""Kiểm tra B1–B3: trễ thực thi, phí, Sharpe chênh lệch, bootstrap Ledoit–Wolf, độ dài khối Politis–White, DSR."""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import b1_b3_backtest as b  # noqa: E402


def test_tre_thuc_thi_t_cong_2():
    s = np.array([0, 1, 0, 0, 0, 0])
    P = b.vi_the(s).to_numpy()
    assert np.isnan(P[0]) and np.isnan(P[1])
    assert P[2] == 1 and P[3] == 0 and P[4] == 1          # Bear tại t = 1 → ra khỏi thị trường trong phiên 3


def test_phi_vong_tron():
    idx = pd.bdate_range("2016-01-04", periods=8)
    R = pd.Series(0.0, index=idx)
    rf = pd.Series(0.0, index=idx)
    P = pd.Series([np.nan, np.nan, 1, 1, 0, 0, 1, 1], index=idx)
    ret, k = b.loi_suat_chien_luoc(P, R, rf)
    w = float((1 + ret).prod())
    assert k == 3
    assert abs(w - (1 - 0.0015) * (1 - 0.0025) * (1 - 0.0015)) < 1e-12


def test_delta_bang_hieu_sharpe():
    rng = np.random.default_rng(0)
    ri, rn = rng.normal(0.001, 0.01, 2000), rng.normal(0.0005, 0.012, 2000)
    se, D = b.se_delta(ri, rn)
    assert abs(D - (ri.mean() / ri.std() - rn.mean() / rn.std())) < 1e-12
    assert se > 0
    se0, D0 = b.se_delta(ri, ri)
    assert abs(D0) < 1e-12 and se0 < 1e-8


def test_bootstrap_p_value():
    rng = np.random.default_rng(1)
    ri, rn = rng.normal(0.0005, 0.01, 1500), rng.normal(0.0005, 0.01, 1500)
    p, D, se = b.lw_bootstrap(ri, rn, 1, M=199, seed=3)
    p_tiem_can = 2 * (1 - __import__("scipy").stats.norm.cdf(abs(D) / se))
    assert 0 < p <= 1 and abs(p - p_tiem_can) < 0.03        # gần p tiệm cận khi dữ liệu iid
    p1, D1, _ = b.lw_bootstrap(ri, 1.5 * ri, 5, M=99, seed=3)   # cùng Sharpe → Δ = 0 → p = 1
    assert abs(D1) < 1e-12 and p1 == 1.0


def test_do_dai_khoi_tang_theo_tuong_quan():
    rng = np.random.default_rng(2)
    e = rng.normal(size=3000)
    x = np.zeros(3000)
    for t in range(1, 3000):
        x[t] = 0.9 * x[t - 1] + e[t]
    assert b._bopt_cb(e) <= 3 < b._bopt_cb(x)


def test_dsr_vi_du_bai_bao():
    # Bailey & López de Prado (2014, tr. 99): SR năm 2,5; T = 1250; γ3 = −3; γ4 = 10; N = 100; V[SR] năm = 1/2
    d, sr0 = b.dsr(2.5 / math.sqrt(250), 1250, -3, 10, 0.5 / 250, 100)
    assert abs(sr0 - 0.1132) < 5e-4 and abs(d - 0.9004) < 2e-3


def test_calmar_tinh_tay():
    idx = pd.bdate_range("2020-01-01", periods=4)
    ret = pd.Series([0.10, -0.20, 0.05, 0.0], index=idx)
    rf = pd.Series(0.0, index=idx)
    c = b.chi_so(ret, rf, 250.0)
    # tài sản 1.1 → 0.88 → 0.924 → 0.924; MDD = 0.88/1.1 − 1 = −0.2; lợi suất vượt TB năm hóa = −0.0125 × 250
    assert abs(c["max_drawdown"] + 0.2) < 1e-12
    assert abs(c["calmar"] - (-0.0125 * 250 / 0.2)) < 1e-9
