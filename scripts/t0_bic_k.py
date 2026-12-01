"""T0 - Kiểm tra tiền đề (Proposal mục 4, bảng thiết kế): BIC của Gaussian HMM K = 1, 2, 3 và thống kê LR K = 2 so với
một regime trên lợi suất log vượt rf 2006–2015. Chỉ mô tả: không có giả thuyết, không có ngưỡng đạt; K = 2 giữ nguyên
dù BIC chọn K nào.

Chạy từ thư mục gốc repo:  python scripts/t0_bic_k.py
Đầu vào (chỉ đọc):         data/processed/d1_vnindex.csv, data/processed/d2_rf.csv (cắt tại 31/12/2015)
Đầu ra:                    data/processed/t0_bic_k.csv, data/processed/t0_kiem_dinh.txt

Ước lượng:
  - K = 1: trung bình và độ lệch chuẩn mẫu (nghiệm hợp lý cực đại đóng).
  - K = 2: ML trực tiếp bằng BFGS như mô hình chính (Q005 mục 1; mo_hinh.fit_hmm), 1 điểm từ dữ liệu + 4 ngẫu nhiên.
  - K = 3: EM (Baum–Welch), 1 điểm từ dữ liệu + 4 ngẫu nhiên; mo_hinh chỉ hỗ trợ K = 2. Để đối chiếu, EM cũng chạy cho K = 2.
  Log-likelihood cuối của mọi K tính bằng bộ lọc Hamilton khởi động bằng phân phối dừng (dgp.hamilton_filter).
BIC = -2 logL + p ln T, p = 2K + K(K - 1). AIC báo cáo kèm.
LR = 2 (logL_K2 - logL_K1), đặt cạnh critical value 5% là 13,68 (Garcia 1998, Table 6A, tr. 779); không tra χ² vì tham
số chuyển trạng thái không xác định dưới H0 (Hansen 1992, tr. S61–S62).
Trạng thái xếp theo độ lệch chuẩn tăng dần (Q005 mục 3).
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import scipy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgp as g  # noqa: E402
import mo_hinh as m  # noqa: E402
import s1_uoc_luong_dgp as s1  # noqa: E402

SEED = 20151230
N_RANDOM = 4
LR_CRIT_GARCIA = 13.68


def logf_norm(y, c, s):
    z = (y[:, None] - c[None, :]) / s[None, :]
    return g.norm_logpdf(z) - np.log(s)[None, :]


def loglik(y, d):
    if len(d["c"]) == 1:
        return float(np.sum(logf_norm(y, d["c"], d["sigma"])))
    ll, _ = g.hamilton_filter(logf_norm(y, d["c"], d["sigma"]), d["P"], g.stationary(d["P"]))
    return float(ll)


def start_data(y, K):
    """Nhóm theo phân vị của |y - trung bình|: nhóm biến động thấp đến cao."""
    a = np.abs(y - y.mean())
    edges = np.quantile(a, np.linspace(0, 1, K + 1))
    grp = np.clip(np.searchsorted(edges, a, side="right") - 1, 0, K - 1)
    c = np.array([y[grp == k].mean() for k in range(K)])
    s = np.array([y[grp == k].std() for k in range(K)])
    P = np.full((K, K), 0.05 / (K - 1))
    np.fill_diagonal(P, 0.95)
    return {"c": c, "sigma": s, "P": P}


def start_random(y, K, rng):
    d = start_data(y, K)
    c = d["c"] + rng.normal(0, 0.5 * y.std(), K)
    s = d["sigma"] * np.exp(rng.normal(0, 0.3, K))
    P = np.array([rng.dirichlet(np.where(np.arange(K) == i, 20.0, 1.0)) for i in range(K)])
    return {"c": c, "sigma": s, "P": P}


def em(y, d, n_iter=1000, tol=1e-8):
    c, s, P = d["c"].copy(), d["sigma"].copy(), d["P"].copy()
    prev = -np.inf
    floor = 1e-3 * y.std()
    for _ in range(n_iter):
        ll, sm, xij = g.forward_backward(logf_norm(y, c, s), P, g.stationary(P))
        w = sm.sum(axis=0)
        if np.any(w < 1e-8):
            break
        c = (sm * y[:, None]).sum(axis=0) / w
        s = np.maximum(np.sqrt((sm * (y[:, None] - c[None, :]) ** 2).sum(axis=0) / w), floor)
        P = xij / xij.sum(axis=1, keepdims=True)
        if abs(ll - prev) < tol:
            break
        prev = ll
    o = np.argsort(s)                                   # xếp theo độ lệch chuẩn tăng dần
    return {"c": c[o], "sigma": s[o], "P": P[np.ix_(o, o)]}


def fit_em(y, K, seed):
    if K == 1:
        d = {"c": np.array([y.mean()]), "sigma": np.array([y.std()]), "P": np.ones((1, 1))}
        return d, loglik(y, d), "dong"
    rng = np.random.default_rng(seed)
    best = None
    for tag, st in [("du_lieu", start_data(y, K))] + [("ngau_nhien", start_random(y, K, rng)) for _ in range(N_RANDOM)]:
        with np.errstate(all="ignore"):
            d = em(y, st)
            ll = loglik(y, d)
        if np.isfinite(ll) and (best is None or ll > best[1] + 1e-9):
            best = (d, ll, tag)
    return best


def n_params(K):
    return 2 * K + K * (K - 1)


def row(K, method, d, ll, tag, T):
    p = n_params(K)
    return {"K": K, "uoc_luong": method, "logL": ll, "so_tham_so": p, "BIC": -2 * ll + p * math.log(T),
            "AIC": -2 * ll + 2 * p, "diem_tot_nhat": tag, "tb": json.dumps(np.round(d["c"], 4).tolist()),
            "do_lech_chuan": json.dumps(np.round(d["sigma"], 4).tolist()),
            "p_giu": json.dumps(np.round(np.diag(d["P"]), 4).tolist()),
            "xac_suat_dung": json.dumps(np.round(g.stationary(d["P"]), 3).tolist()) if K > 1 else "[1.0]"}


def main():
    t0 = time.time()
    x = s1.load_excess_returns(s1.GOC / "data" / "processed")
    y = x.to_numpy(float)
    T = len(y)
    rows = []
    d1, ll1, tag1 = fit_em(y, 1, SEED)
    rows.append(row(1, "dong", d1, ll1, tag1, T))
    fit2 = m.fit_hmm(m.HMM("norm"), y, n_random=N_RANDOM, seed=SEED + 2)
    d2 = {"c": fit2.params["c"], "sigma": fit2.params["sigma"], "P": fit2.params["P"]}
    ll2 = loglik(y, d2)
    rows.append(row(2, "BFGS", d2, ll2, fit2.best_start, T))
    d2e, ll2e, tag2e = fit_em(y, 2, SEED + 2)
    rows.append(row(2, "EM", d2e, ll2e, tag2e, T))
    d3, ll3, tag3 = fit_em(y, 3, SEED + 3)
    rows.append(row(3, "EM", d3, ll3, tag3, T))
    t = pd.DataFrame(rows)
    t["dBIC"] = t["BIC"] - t["BIC"].min()
    t.to_csv(s1.GOC / "data" / "processed" / "t0_bic_k.csv", index=False)
    ll2_best = max(ll2, ll2e)
    lr = 2 * (ll2_best - ll1)
    best_k = int(t.loc[t["BIC"].idxmin(), "K"])
    L = [f"T0 - kiểm tra tiền đề | {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | pandas {pd.__version__}",
         f"Dữ liệu: lợi suất log vượt rf x 100, {x.index.min().date()} -> {x.index.max().date()}, T = {T} | seed {SEED}"
         f" | 1 + {N_RANDOM} điểm khởi đầu",
         "Chỉ mô tả (Proposal): K = 2 giữ nguyên dù BIC chọn K nào. Trạng thái xếp theo độ lệch chuẩn tăng dần.", "",
         t[["K", "uoc_luong", "logL", "so_tham_so", "BIC", "dBIC", "AIC", "diem_tot_nhat", "tb", "do_lech_chuan",
            "p_giu", "xac_suat_dung"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"), "",
         f"K = 2: log-likelihood BFGS {ll2:.3f} | EM {ll2e:.3f} | chênh lệch {ll2 - ll2e:+.3f}",
         f"K có BIC nhỏ nhất: {best_k}",
         f"LR (K = 2 so với K = 1) = 2 x ({ll2_best:.3f} - ({ll1:.3f})) = {lr:.2f} | critical value 5% "
         f"(Garcia 1998, Table 6A, tr. 779) = {LR_CRIT_GARCIA} | LR {'>' if lr > LR_CRIT_GARCIA else '<='} critical value",
         f"Thời gian chạy: {time.time() - t0:.1f} giây"]
    (s1.GOC / "data" / "processed" / "t0_kiem_dinh.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return t


if __name__ == "__main__":
    main()
