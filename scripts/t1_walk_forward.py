"""T1 - Walk-forward tầng 1 và các baseline trên dữ liệu thật (Proposal 5.3, 5.5; Q005; Q009).

Chạy từ thư mục gốc repo:  python scripts/t1_walk_forward.py --jobs 8
Đầu vào (chỉ đọc):         data/processed/d1_vnindex.csv, data/processed/d2_rf.csv, data/processed/s4_chon_cau_hinh.json
Đầu ra:                    data/processed/t1_tin_hieu.csv   tín hiệu và xác suất theo ngày 2016–2025, kèm mốc tham số dùng
                           data/processed/t1_tham_so.csv    tham số, cờ hội tụ theo từng mốc refit
                           data/processed/t1_kiem_dinh.txt  log (không có metric OOS: chấm ở bước E)

Thiết kế:
  - r(t) = 100 x (Δ ln giá đóng cửa - rf(t)); rf(t) dùng lợi suất ngày t-1 (D2). Năm 2005 chỉ để khởi động feature.
  - Mốc refit τ: phiên cuối 2015, sau đó mỗi 21 phiên; cửa sổ huấn luyện mở rộng từ phiên đầu 2006 đến τ.
    Tham số ước lượng tại τ dùng cho các phiên τ+1 ... τ kế tiếp.
  - Gaussian HMM, Student-t HMM: ML trực tiếp (BFGS), 1 điểm từ dữ liệu + 4 ngẫu nhiên ở mọi mốc (Q009 mục 2).
    Hội tụ theo tiêu chí Q006 (Q009 mục 1); mốc không hội tụ giữ tham số mốc hội tụ gần nhất trước đó và được đếm.
    Xác suất filtered P(Bear tại t | r đến t) với tham số cố định của mốc, bộ lọc chạy tiến từ phiên đầu 2006.
  - Jump Model: λ chọn ở S4; feature từ r thập phân, z-score theo cửa sổ huấn luyện; online: quy hoạch động trên cửa sổ
    nhìn lại dài bằng cửa sổ huấn luyện tại mốc, lấy trạng thái cuối.
  - MA (L chọn ở S5) trên chỉ số tích lũy từ r; volatility (p chọn ở S5): ngưỡng là phân vị p của độ lệch chuẩn 20 phiên
    trên cửa sổ huấn luyện đến τ.
  - LT online (15%, 15%): trạng thái đã xác nhận tại t, đổi vào ngày đầu tiên giá vượt ngưỡng; không gộp pha ngắn
    (cần dữ liệu tương lai); trước lần xác nhận đầu tiên là Bull.
  - Luôn Bull.
  - Bear = trạng thái có độ lệch chuẩn cao hơn (Q005 mục 3).
Mọi đại lượng tại t chỉ dùng dữ liệu <= t (test cắt chuỗi trong tests/test_t1.py).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgp as g  # noqa: E402
import heuristic as h  # noqa: E402
import mo_hinh as m  # noqa: E402
from mo_phong import PROC  # noqa: E402

TRAIN_START, FIRST_TAU, OOS_START, OOS_END = "2006-01-01", "2015-12-31", "2016-01-01", "2025-12-31"
STEP = 21
SEED = 20160104
N_RANDOM = 4
LT_THRESHOLD = 0.15


def load_returns(proc=PROC, den=None):
    """r(t) phần trăm, 2005–2025 (hoặc đến `den`), index là ngày; bỏ phiên đầu (không có lợi suất).
    Với `den`, các dòng sau `den` bị bỏ ngay khi đọc, trước mọi phép tính (R0)."""
    v = pd.read_csv(proc / "d1_vnindex.csv", parse_dates=["date"]).set_index("date").sort_index()
    rf = pd.read_csv(proc / "d2_rf.csv", parse_dates=["date"]).set_index("date")
    if den is not None:
        v, rf = v.loc[:den], rf.loc[:den]
    if v.index.max() > pd.Timestamp(OOS_END):
        raise ValueError("Có dữ liệu sau 31/12/2025")
    r = 100.0 * (np.log(v["close"]).diff() - rf["rf"].reindex(v.index))
    r = r.iloc[1:]
    if r.isna().any():
        raise ValueError(f"Thiếu {int(r.isna().sum())} lợi suất")
    return r, v["close"]


def refit_points(dates, first_tau=FIRST_TAU, step=STEP):
    """Vị trí các mốc τ: phiên cuối <= first_tau, rồi mỗi step phiên, bỏ mốc trùng phiên cuối mẫu."""
    i0 = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(first_tau)), side="right")) - 1
    return list(range(i0, len(dates) - 1, step))


# ------------------------------------------------------------------------------------------------------ HMM
def q006_hmm(model, y, fit):
    """Áp tiêu chí Q006 cho một nghiệm HMM; trả (hội tụ, |gradient| lớn nhất, Hessian xác định dương)."""
    if fit.converged:
        return True, np.nan, None
    T = len(y)

    def nll(th):
        try:
            ll = model.loglik(y, model.unpack(th))
        except (FloatingPointError, ValueError, np.linalg.LinAlgError):
            return np.inf
        return -ll if np.isfinite(ll) else np.inf

    with np.errstate(all="ignore"):
        grad = g._central_grad(nll, fit.theta)
        H = g._numeric_hessian(lambda th: nll(th) / T, fit.theta)
    gmax = float(np.max(np.abs(grad)))
    try:
        pd_ok = bool(np.all(np.linalg.eigvalsh((H + H.T) / 2) > 0))
    except np.linalg.LinAlgError:
        pd_ok = False
    return g.converged_rule(fit.converged, fit.bfgs_status, gmax, pd_ok), gmax, pd_ok


def _fit_hmm_at(args):
    dist, y_train, seed, k = args
    model = m.HMM(dist)
    fit = m.fit_hmm(model, y_train, n_random=N_RANDOM, seed=seed)
    ok, gmax, pd_ok = q006_hmm(model, y_train, fit)
    return k, dist, fit.params, fit.loglik, ok, fit.converged, gmax, pd_ok, fit.best_start


def apply_fallback(params_by_tau, ok_by_tau):
    """Mốc không hội tụ dùng tham số của mốc hội tụ gần nhất trước đó; mốc đầu không hội tụ thì dùng chính nó."""
    used, src = [], []
    last = None
    for k, (p, ok) in enumerate(zip(params_by_tau, ok_by_tau)):
        if ok or last is None:
            used.append(p)
            src.append(k)
            if ok:
                last = (p, k)
        else:
            used.append(last[0])
            src.append(last[1])
    return used, src


# ------------------------------------------------------------------------------------------------------ LT online
def lt_online(p, lam_tang=LT_THRESHOLD, lam_giam=LT_THRESHOLD):
    """Trạng thái LT đã xác nhận tại mỗi t (chỉ dùng giá <= t); đổi vào ngày đầu tiên giá vượt ngưỡng."""
    p = np.asarray(p, float)
    n = len(p)
    out = np.zeros(n, dtype=int)
    hi = lo = p[0]
    state = None
    t = 1
    while t < n and state is None:
        hi, lo = max(hi, p[t]), min(lo, p[t])
        if p[t] < (1 - lam_giam) * hi:
            state, ext = 1, None
        elif p[t] > (1 + lam_tang) * lo:
            state, ext = 0, None
        out[t] = state if state is not None else 0
        t += 1
    if state is None:
        return out
    t0 = t - 1
    seg = p[:t0 + 1]
    ext = float(seg[int(np.argmax(seg)):].min()) if state == 1 else float(seg[int(np.argmin(seg)):].max())
    for t in range(t0 + 1, n):
        if state == 0:
            if p[t] > ext:
                ext = p[t]
            elif p[t] < (1 - lam_giam) * ext:
                state = 1
                ext = p[t]
        else:
            if p[t] < ext:
                ext = p[t]
            elif p[t] > (1 + lam_tang) * ext:
                state = 0
                ext = p[t]
        out[t] = state
    return out


# ------------------------------------------------------------------------------------------------------ chạy
def run(r, close, lam, ma_L, vol_p, jobs=1, first_tau=FIRST_TAU, train_start=TRAIN_START, step=STEP, seed=SEED):
    """Trả (bảng tín hiệu cho mọi phiên sau mốc đầu, bảng tham số theo mốc, thống kê nhãn huấn luyện)."""
    dates = r.index
    y = r.to_numpy(float)
    a = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(train_start))))
    taus = refit_points(dates, first_tau, step)
    ends = taus[1:] + [len(y) - 1]

    jobs_list = [(dist, y[a:tau + 1], seed + 1000 * k + (0 if dist == "norm" else 1), k)
                 for k, tau in enumerate(taus) for dist in ("norm", "t")]
    if jobs > 1:
        with Pool(jobs) as pool:
            fits = pool.map(_fit_hmm_at, jobs_list)
    else:
        fits = [_fit_hmm_at(j) for j in jobs_list]
    par_rows = []
    out = pd.DataFrame(index=dates[taus[0] + 1:])
    for dist, name in (("norm", "gauss_hmm"), ("t", "t_hmm")):
        fl = sorted([f for f in fits if f[1] == dist], key=lambda f: f[0])
        used, src = apply_fallback([f[2] for f in fl], [f[4] for f in fl])
        model = m.HMM(dist)
        prob = np.full(len(y), np.nan)
        moc = np.full(len(y), -1)
        for k, (tau, end) in enumerate(zip(taus, ends)):
            pf = model.filtered_bear(y[a:end + 1], used[k])
            prob[tau + 1:end + 1] = pf[tau + 1 - a:]
            moc[tau + 1:end + 1] = src[k]
        for f, s in zip(fl, src):
            k = f[0]
            par = {kk: (np.round(np.asarray(v, float), 6).tolist() if v is not None else None)
                   for kk, v in f[2].items() if kk != "P"}
            par_rows.append({"mo_hinh": name, "moc": k, "tau": dates[taus[k]].date(), "n_train": taus[k] - a + 1,
                             "loglik": f[3], "hoi_tu_q006": f[4], "bfgs_thanh_cong": f[5], "grad_max": f[6],
                             "hessian_xd_duong": f[7], "diem_tot_nhat": f[8], "dung_tham_so_moc": s,
                             "tham_so": json.dumps(par)})
        out[f"{name}_prob"] = prob[taus[0] + 1:]
        out[f"{name}_moc"] = moc[taus[0] + 1:]

    X = m.jump_features(y / 100.0)
    sig = np.full(len(y), -1)
    jmoc = np.full(len(y), -1)
    nhan_huan_luyen = None
    for k, (tau, end) in enumerate(zip(taus, ends)):
        jf = m.fit_jump(X[a:tau + 1], y[a:tau + 1], lam, n_init=10, seed=seed + 7 * k)
        sig[tau + 1:end + 1] = m.jump_online(X[:end + 1], jf, window=tau - a + 1, start=tau + 1)
        jmoc[tau + 1:end + 1] = k
        par_rows.append({"mo_hinh": "jump", "moc": k, "tau": dates[tau].date(), "n_train": tau - a + 1,
                         "loglik": -jf.objective, "hoi_tu_q006": not jf.one_state, "dung_tham_so_moc": k,
                         "tham_so": json.dumps({"theta": np.round(jf.theta, 4).tolist(), "lam": lam,
                                                "mot_trang_thai": jf.one_state})})
        if k == 0:
            s = jf.states_train
            nam = len(s) / 252.0
            nhan_huan_luyen = {"so_lan_doi_nam": float(np.count_nonzero(np.diff(s)) / nam),
                               "ty_le_bear": float(s.mean()), "n": int(len(s))}
    out["jump"] = sig[taus[0] + 1:]
    out["jump_moc"] = jmoc[taus[0] + 1:]

    rdec = y / 100.0
    out["ma"] = h.ma_signal(h.price_index(rdec), int(ma_L))[taus[0] + 1:]
    sd = h.rolling_sd(y)
    vol = np.full(len(y), -1)
    for tau, end in zip(taus, ends):
        q = h.vol_threshold(sd, slice(a, tau + 1), vol_p)
        vol[tau + 1:end + 1] = h.vol_signal(sd[:end + 1], q)[tau + 1:]
    out["vol"] = vol[taus[0] + 1:]
    lt = lt_online(close.loc[:dates[-1]].to_numpy(float))
    lt = pd.Series(lt, index=close.loc[:dates[-1]].index).reindex(dates).to_numpy()
    out["lt_online"] = lt[taus[0] + 1:]
    out["luon_bull"] = 0
    return out, pd.DataFrame(par_rows), nhan_huan_luyen, taus


THU = {"den": "2015-12-31", "first_tau": "2012-12-31", "tu": "2013-01-01"}   # R0: chạy thử 2013–2015


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--thu", action="store_true", help="R0: chỉ đọc dữ liệu đến 31/12/2015, tín hiệu 2013–2015")
    ap.add_argument("--chay-lai", default=None, help="lý do chạy lại OOS (ghi vào nhật ký)")
    args = ap.parse_args(argv)
    import r1_chay_oos as r1
    if not args.thu:
        r1.dung_neu_loi(r1.kiem_tra_truoc_oos("t1_walk_forward.py", chay_lai=args.chay_lai))
    t0 = time.time()
    cfg = json.loads((PROC / "s4_chon_cau_hinh.json").read_text(encoding="utf-8"))
    lam, ma_L, vol_p = cfg["lambda"]["chon"], cfg["ma"]["chon"], cfg["vol"]["chon"]
    r, close = load_returns(den=THU["den"] if args.thu else None)
    if args.thu:
        first_tau, tu, den, hau_to = THU["first_tau"], THU["tu"], THU["den"], "_thu"
    else:
        first_tau, tu, den, hau_to = FIRST_TAU, OOS_START, OOS_END, ""
    out, par, nhan, taus = run(r, close, lam, ma_L, vol_p, jobs=args.jobs, first_tau=first_tau)
    out = out.loc[tu:den]
    out.index.name = "date"
    f_tin_hieu, f_tham_so, f_log = (PROC / f"t1{hau_to}_tin_hieu.csv", PROC / f"t1{hau_to}_tham_so.csv",
                                    PROC / f"t1{hau_to}_kiem_dinh.txt")
    out.to_csv(f_tin_hieu, date_format="%Y-%m-%d")
    par.to_csv(f_tham_so, index=False)
    L = [f"T1 - walk-forward tầng 1{' (CHẠY THỬ R0)' if args.thu else ''} | {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | pandas {pd.__version__}"
         f" | {platform.platform()}",
         f"λ = {lam:g} (S4) | MA L = {ma_L:g} | vol p = {vol_p:g} (S5) | mốc refit: {len(taus)} (mỗi {STEP} phiên, "
         f"đầu {r.index[taus[0]].date()}, cuối {r.index[taus[-1]].date()}) | seed {SEED} | dữ liệu đến {r.index[-1].date()}",
         f"Tín hiệu: {out.index.min().date()} -> {out.index.max().date()}, {len(out)} phiên", ""]
    for name in ("gauss_hmm", "t_hmm"):
        p = par[par["mo_hinh"] == name]
        L.append(f"{name}: hội tụ (Q006) {p['hoi_tu_q006'].mean():.1%} số mốc ({int(p['hoi_tu_q006'].sum())}/{len(p)}) | "
                 f"BFGS thành công {p['bfgs_thanh_cong'].mean():.1%} | mốc dùng tham số mốc trước: "
                 f"{int((p['dung_tham_so_moc'] != p['moc']).sum())} | yêu cầu >= 95%: "
                 f"{'ĐẠT' if p['hoi_tu_q006'].mean() >= 0.95 else 'KHÔNG ĐẠT'}")
    pj = par[par["mo_hinh"] == "jump"]
    L.append(f"jump: mốc chỉ còn một trạng thái: {int((~pj['hoi_tu_q006']).sum())}/{len(pj)}")
    L.append(f"Nhãn Jump Model λ = {lam:g} trên cửa sổ huấn luyện đầu (2006 -> {r.index[taus[0]].date()}, mô tả): "
             f"{nhan['so_lan_doi_nam']:.2f} lần đổi/năm, tỷ lệ Bear {nhan['ty_le_bear']:.3f}")
    L.append("Tỷ lệ phiên Bear trong tín hiệu (mô tả, không phải metric): " + ", ".join(
        f"{c} {(out[c] > 0.5).mean():.3f}" if c.endswith("prob") else f"{c} {out[c].mean():.3f}"
        for c in ("gauss_hmm_prob", "t_hmm_prob", "jump", "ma", "vol", "lt_online")))
    L.append(f"Thời gian chạy: {(time.time() - t0) / 60:.1f} phút")
    f_log.write_text("\n".join(L) + "\n", encoding="utf-8")
    r1.ghi_nhat_ky("t1_walk_forward.py", "thu" if args.thu else "oos",
                   {"lam": lam, "ma_L": ma_L, "vol_p": vol_p, "jobs": args.jobs, "first_tau": first_tau,
                    "chay_lai": args.chay_lai}, SEED, [f_tin_hieu, f_tham_so],
                   dau_vao=[PROC / "d1_vnindex.csv", PROC / "d2_rf.csv", PROC / "s4_chon_cau_hinh.json"])
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
