"""Hai heuristic của Proposal 5.3 và tín hiệu "luôn Bull". Mọi tín hiệu tại t chỉ dùng dữ liệu <= t.

  MA:          Bear tại t khi P_t < MA_L(t), MA_L(t) = trung bình P trên L phiên gần nhất tính cả t
               (Brock, Lakonishok & LeBaron 1992, tr. 1735-1736, quy tắc VMA 1-L, dải 0).
               P là chỉ số tích lũy từ lợi suất log vượt rf. Ngày chưa đủ L phiên: Bull (chỉ trong đoạn khởi động).
  Volatility:  Bear tại t khi sigma_t > q_p, sigma_t = độ lệch chuẩn (ddof = 1) của 20 lợi suất vượt rf gần nhất tính cả t;
               q_p = phân vị p của sigma trên cửa sổ huấn luyện (Moreira & Muir 2017, tr. 1612-1613). Chưa đủ 20 phiên: Bull.
"""
from __future__ import annotations

import numpy as np

VOL_WINDOW = 20                 # Proposal 5.3


def price_index(r_dec):
    """Chỉ số tích lũy (bắt đầu từ 1) từ lợi suất log vượt rf đơn vị thập phân."""
    return np.exp(np.cumsum(np.asarray(r_dec, float)))


def ma_signal(P, L):
    P = np.asarray(P, float)
    c = np.concatenate([[0.0], np.cumsum(P)])
    out = np.zeros(len(P), dtype=int)
    t = np.arange(L - 1, len(P))
    ma = (c[t + 1] - c[t + 1 - L]) / L
    out[t] = (P[t] < ma).astype(int)
    return out


def rolling_sd(r, window=VOL_WINDOW):
    r = np.asarray(r, float)
    out = np.full(len(r), np.nan)
    if len(r) < window:
        return out
    w = np.lib.stride_tricks.sliding_window_view(r, window)
    out[window - 1:] = w.std(axis=1, ddof=1)
    return out


def vol_threshold(sd, train_slice, p):
    """Phân vị p (phần trăm) của sigma trên cửa sổ huấn luyện; bỏ các ngày chưa đủ 20 phiên."""
    x = sd[train_slice]
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p))


def vol_signal(sd, q):
    s = np.asarray(sd, float)
    return np.where(np.isfinite(s) & (s > q), 1, 0).astype(int)


def always_bull(n):
    return np.zeros(n, dtype=int)
