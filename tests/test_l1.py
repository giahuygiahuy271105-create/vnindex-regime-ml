"""Kiểm tra L1 (scripts/l1_nhan_lt.py). Chạy: python -m pytest tests/test_l1.py -q

1. Ví dụ tính tay: đỉnh, đáy, nhãn Bear trên (đỉnh, đáy], pha cuối censored.
2. Pha Bull ngắn hơn 20 phiên kẹp giữa hai pha Bear được gộp vào Bear; pha Bull dài thì giữ.
3. Nhãn tại mốc τ (Proposal 5.1): nhãn đến t* tính từ giá <= τ không đổi khi thêm giá sau τ (chuỗi ngẫu nhiên, mọi τ).
4. Nhãn tại τ trùng nhãn tính trên cả chuỗi ở mọi ngày <= t*(τ).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import l1_nhan_lt as l1  # noqa: E402


def test_hand_example():
    p = np.array([100, 105, 110, 100, 90, 85, 92, 100, 110, 120, 125, 118])
    tps = l1.turning_points(p, 0.15, 0.15)
    # giảm 15% từ đỉnh 110 (vị trí 2) chạm tại 90 (vị trí 4) -> đỉnh 2; tăng 15% từ đáy 85 (vị trí 5) chạm tại 100 (7)
    assert tps == [(2, "P"), (5, "T")]
    bear, cens, _, _ = l1.nhan_lt(p, 0.15, 0.15, min_bull=1)
    assert bear.tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    assert cens.tolist() == [0] * 6 + [1] * 6


def test_short_bull_merged():
    up = np.linspace(100, 130, 30)
    down1 = np.linspace(130, 100, 15)[1:]
    reb = np.linspace(100, 120, 6)[1:]           # nhịp hồi +20% trong 5 phiên, đỉnh 120
    down2 = np.linspace(120, 90, 15)[1:]
    up2 = np.linspace(90, 120, 20)[1:]
    p = np.concatenate([up, down1, reb, down2, up2])
    bear_raw, _, tps_raw, _ = l1.nhan_lt(p, 0.15, 0.15, min_bull=1)
    bear, _, tps, removed = l1.nhan_lt(p, 0.15, 0.15, min_bull=20)
    assert len(tps_raw) == 5 and removed == 1 and len(tps) == 3        # điểm đầu là đáy tại vị trí 0
    i_peak, i_trough = tps[1][0], tps[2][0]
    assert p[i_peak] == 130 and p[i_trough] == 90
    assert bear[i_peak + 1:i_trough + 1].all()
    assert bear_raw.sum() < bear.sum()
    bear_long, _, tps_long, removed_long = l1.nhan_lt(p, 0.15, 0.15, min_bull=3)
    assert removed_long == 0 and len(tps_long) == 5


def _random_price(n, seed):
    r = np.random.default_rng(seed).standard_normal(n) * 0.02
    return 100 * np.exp(np.cumsum(r))


def test_label_at_tau_stable():
    """Nhãn đến t*(τ) không đổi khi thêm giá sau τ. t* không nhất thiết tăng dần: khi t*(τ) là một đáy mà pha Bull sau
    nó về sau bị gộp (ngắn hơn 20 phiên), điểm đổi chiều cuối cùng lùi về đỉnh trước; các ngày <= t*(τ) vẫn là Bear."""
    for seed in range(5):
        p = _random_price(900, seed)
        full_bear, _, _, _ = l1.nhan_lt(p, 0.15, 0.15)
        for tau in range(30, len(p), 7):
            lab, t_star = l1.nhan_tai_moc(p, tau, 0.15, 0.15)
            if t_star < 0:
                continue
            assert t_star <= tau
            for extra in (1, 50, len(p) - tau - 1):
                later = min(tau + extra, len(p) - 1)
                bear_later, _, _, _ = l1.nhan_lt(p[:later + 1], 0.15, 0.15)
                assert np.array_equal(bear_later[:t_star + 1], lab), (seed, tau, extra)
            assert np.array_equal(full_bear[:t_star + 1], lab), (seed, tau)


def test_label_at_tau_other_filters():
    p = _random_price(700, 11)
    for _, lt, lg, _ in l1.BO_LOC:
        full_bear, _, _, _ = l1.nhan_lt(p, lt, lg)
        for tau in range(40, len(p), 13):
            lab, t_star = l1.nhan_tai_moc(p, tau, lt, lg)
            if t_star >= 0:
                assert np.array_equal(full_bear[:t_star + 1], lab)
