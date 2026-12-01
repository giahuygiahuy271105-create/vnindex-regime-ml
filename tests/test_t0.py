"""Kiểm tra T0 (scripts/t0_bic_k.py) trên dữ liệu giả lập. Chạy: python -m pytest tests/test_t0.py -q

1. BIC chọn đúng K khi dữ liệu sinh từ HMM 2 và 3 trạng thái.
2. EM K = 2 cho log-likelihood khớp ML trực tiếp (BFGS) của mo_hinh.
3. Số tham số; trạng thái xếp theo độ lệch chuẩn tăng dần.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import mo_hinh as m  # noqa: E402
import t0_bic_k as b  # noqa: E402


def _sim(K, T, seed):
    rng = np.random.default_rng(seed)
    c = np.array([0.15, -0.3, 0.0][:K])
    s = np.array([0.7, 1.6, 3.0][:K])
    P = np.full((K, K), 0.03 / max(K - 1, 1))
    np.fill_diagonal(P, 0.97 if K > 1 else 1.0)
    st = np.zeros(T, int)
    for t in range(1, T):
        st[t] = rng.choice(K, p=P[st[t - 1]])
    return c[st] + s[st] * rng.standard_normal(T)


def _best_k(y):
    T = len(y)
    return int(np.argmin([-2 * b.fit_em(y, K, 1)[1] + b.n_params(K) * math.log(T) for K in (1, 2, 3)]) + 1)


def test_bic_chon_dung_k():
    assert _best_k(_sim(2, 1500, 3)) == 2
    assert _best_k(_sim(3, 2000, 4)) == 3


def test_em_k2_khop_ml():
    y = _sim(2, 1500, 5)
    _, ll_em, _ = b.fit_em(y, 2, 1)
    fit = m.fit_hmm(m.HMM("norm"), y, n_random=4, seed=1)
    assert abs(ll_em - fit.loglik) < 0.5


def test_so_tham_so_va_thu_tu():
    assert [b.n_params(K) for K in (1, 2, 3)] == [2, 6, 12]
    d, _, _ = b.fit_em(_sim(3, 2000, 4), 3, 1)
    assert np.all(np.diff(d["sigma"]) > 0)
