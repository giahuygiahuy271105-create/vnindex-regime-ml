"""Kiểm tra heuristic (scripts/heuristic.py) và đường ống Monte Carlo (scripts/mo_phong.py).
Chạy: python -m pytest tests/test_mo_phong.py -q

1. Heuristic MA, volatility khớp cách tính trực tiếp.
2. Test cắt chuỗi: tín hiệu tại t tính với dữ liệu đến t bằng tín hiệu tại t tính với cả chuỗi; ngưỡng volatility chỉ
   lấy từ đoạn huấn luyện.
3. Đường ống chạy trọn trên chuỗi ngắn với bộ tham số DGP giả: đủ số cấu hình, cùng seed cho cùng kết quả, chạy lại thì
   tiếp tục chứ không chạy lại chuỗi đã xong, file kiểm định không chứa metric nhận diện.
4. Đoạn huấn luyện của chuỗi mô phỏng luôn có đủ hai trạng thái.
5. Đếm phiên OOS chỉ đọc cột ngày.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import dgp as g  # noqa: E402
import heuristic as h  # noqa: E402
import mo_phong as mc  # noqa: E402


def _r(n=400, seed=0):
    return np.random.default_rng(seed).standard_normal(n) * 1.2


def test_ma_matches_direct():
    r = _r()
    P = h.price_index(r / 100)
    for L in (10, 20, 50):
        s = h.ma_signal(P, L)
        for t in range(len(P)):
            exp = 0 if t < L - 1 else int(P[t] < P[t - L + 1:t + 1].mean())
            assert s[t] == exp


def test_vol_matches_pandas():
    r = _r()
    sd = h.rolling_sd(r)
    ref = pd.Series(r).rolling(20).std(ddof=1).to_numpy()
    assert np.allclose(sd[19:], ref[19:]) and np.isnan(sd[:19]).all()


def test_cut_chain_heuristics():
    r = _r(500, 3)
    P = h.price_index(r / 100)
    sd_full = h.rolling_sd(r)
    q = h.vol_threshold(sd_full, slice(0, 200), 70)
    full_ma = h.ma_signal(P, 50)
    full_vol = h.vol_signal(sd_full, q)
    for t in (200, 260, 377, 499):
        assert h.ma_signal(P[:t + 1], 50)[t] == full_ma[t]
        sd_cut = h.rolling_sd(r[:t + 1])
        assert h.vol_threshold(sd_cut, slice(0, 200), 70) == q
        assert h.vol_signal(sd_cut, q)[t] == full_vol[t]


def _fake_proc(tmp_path):
    """Thư mục processed giả: JSON tham số DGP dạng của S1 và file ngày giao dịch."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    P = [[0.97, 0.03], [0.1, 0.9]]
    base = {"P": P, "p": [0.97, 0.9], "c": [0.08, -0.25], "sigma": [0.9, 2.0]}
    dgp = {
        "ms_gauss": {"spec": {"kind": "ms_gauss", "K": 2, "dist": "norm", "shared_ab": False},
                     "params": dict(base, nu=None, phi=[0.0, 0.0])},
        "carry": {"spec": {"kind": "carry", "K": 2, "dist": "t", "shared_ab": False},
                  "params": dict(base, nu=6.0, phi=[0.1, 0.1])},
        "garch_t": {"spec": {"kind": "msgarch", "K": 1, "dist": "t", "shared_ab": False},
                    "params": {"P": [[1.0]], "p": [1.0], "mu": [0.05], "a0": [0.05], "a1": [0.08], "b": [0.9],
                               "nu": 6.0}},
    }
    (tmp_path / "s1_tham_so_dgp.json").write_text(json.dumps({"n_obs": 160, "dgp": dgp}), encoding="utf-8")
    dates = pd.bdate_range("2015-12-01", "2016-04-30")
    pd.DataFrame({"date": dates, "close": np.nan}).to_csv(tmp_path / "d1_vnindex.csv", index=False)
    return tmp_path


def test_count_oos_sessions(tmp_path):
    proc = _fake_proc(tmp_path)
    assert mc.count_oos_sessions(proc) == len(pd.bdate_range("2016-01-01", "2016-04-30"))


def test_train_segment_has_both_states(tmp_path):
    dgps, _ = mc.load_dgps(_fake_proc(tmp_path))
    spec, d = dgps["ms_gauss"]
    rng = np.random.default_rng(0)
    for _ in range(20):
        y, truth, _ = mc.simulate_chain(spec, d, 60, 40, rng)
        tr = truth[mc.N_FEATURE_BURN:mc.N_FEATURE_BURN + 60]
        assert set(np.unique(tr)) == {0, 1}
        assert len(y) == mc.N_FEATURE_BURN + 100


def test_pipeline(tmp_path):
    proc = _fake_proc(tmp_path / "p")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    args = ["--proc-dir", str(proc), "--n-chuoi", "1", "--n-eval", "80", "--jobs", "1"]
    mc.main(args + ["--out-dir", str(a)])
    mc.main(args + ["--out-dir", str(b)])
    n_cfg = 2 * len(mc.THR_GRID) + len(mc.LAM_GRID) + len(mc.MA_GRID) + len(mc.VOL_GRID)
    for bo in ("hc", "kd"):
        da = pd.read_csv(a / f"s3_metric_{bo}.csv.gz")
        db = pd.read_csv(b / f"s3_metric_{bo}.csv.gz")
        assert da.astype(str).equals(db.astype(str))
        assert len(da) == 3 * n_cfg
        assert set(da["mo_hinh"]) == {"gauss_hmm", "t_hmm", "jump", "ma", "vol"}
        assert {round(x, 6) for x in (0.0, 0.25, 5.0 / 3.0, 5.0, 500.0, 1500.0)} <= set(da.loc[da["mo_hinh"] == "jump", "tham_so"].round(6))
        assert {"false_alarm_nam_w10", "false_alarm_nam_w40"} <= set(da.columns)
        assert (da.loc[da["dgp"] == "garch_t", "so_dot"] == 0).all()        # null: không có đợt Bear
    txt = (a / "s3_kiem_dinh.txt").read_text(encoding="utf-8").lower()
    assert "bac" not in txt and "độ trễ" not in txt and "báo động giả" not in txt.replace("báo động giả cửa sổ", "")
    before = sorted(p.stat().st_mtime for p in (a / "s3_tam").glob("*"))
    mc.main(args + ["--out-dir", str(a)])
    after = sorted(p.stat().st_mtime for p in (a / "s3_tam").glob("*"))
    assert before == after


def test_lambda_grid():
    assert set(mc.LAM_CHON) <= set(mc.LAM_GRID) and set(mc.LAM_MEP) <= set(mc.LAM_GRID)
    assert set(mc.LAM_MIN) == {round(0.25 * k, 2) for k in range(21)}
    assert len(mc.LAM_GRID) == 27
