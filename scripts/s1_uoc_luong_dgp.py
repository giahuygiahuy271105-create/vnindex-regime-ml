"""S1 - Ước lượng tham số 4 DGP mô phỏng trên lợi suất log vượt rf của VN-Index 2006–2015 (Proposal 5.4, Q005).

Q005: DGP MS-AR(1) dùng nhiễu Gaussian (mục 2); Bear = regime có độ lệch chuẩn cao hơn (mục 3, dgp.regime_sd).
Q006: hội tụ = BFGS thành công, hoặc dừng vì precision loss với gradient gần 0 và Hessian xác định dương (dgp.converged_rule).

Chạy từ thư mục gốc repo:  python scripts/s1_uoc_luong_dgp.py
Đầu vào (chỉ đọc):        data/processed/d1_vnindex.csv, data/processed/d2_rf.csv
Đầu ra:                   data/processed/s1_tham_so_dgp.json, data/processed/s1_kiem_dinh.txt

Chống leakage: chỉ dùng phiên 2006-01-01 -> 2015-12-31; không đọc dữ liệu sau 31/12/2015.
Kiểm tra phục hồi tham số (kế hoạch S1): sinh 10.000 phiên từ tham số đã ước lượng, ước lượng lại, báo cáo |z| = |ước lượng −
giá trị sinh| / SE của từng tham số; tiêu chí |z| < 2.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgp as g  # noqa: E402

GOC = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN_START, TRAIN_END = "2006-01-01", "2015-12-31"
SEED_FIT = 20061231
SEED_SIM = 20151231
SEED_PHUC_HOI = 20160101


def load_excess_returns(proc: Path) -> pd.Series:
    v = pd.read_csv(proc / "d1_vnindex.csv", parse_dates=["date"]).set_index("date")
    rf = pd.read_csv(proc / "d2_rf.csv", parse_dates=["date"]).set_index("date")
    v, rf = v.loc[:TRAIN_END], rf.loc[:TRAIN_END]
    r = np.log(v["close"]).diff()
    x = 100.0 * (r - rf["rf"].reindex(r.index))
    x = x.loc[TRAIN_START:TRAIN_END]
    if x.isna().any():
        raise ValueError(f"Thiếu {int(x.isna().sum())} phiên lợi suất vượt rf trong đoạn huấn luyện")
    if x.index.max() > pd.Timestamp(TRAIN_END):
        raise ValueError("Có dữ liệu sau đoạn huấn luyện")
    return x


def phuc_hoi(r, n=10_000, n_random=3, seed=SEED_PHUC_HOI):
    """Sinh n phiên từ tham số đã ước lượng, ước lượng lại; trả |z| từng tham số tự nhiên."""
    spec, d = r.spec, r.params
    y, _ = spec.simulate(d, n, np.random.default_rng(seed), burn=250)
    res = g.fit(spec, y, n_random=n_random, seed=seed)
    est = res.spec.natural_vector(res.params)
    true = spec.natural_vector(g.relabel_bear_last(spec, d))
    names = spec.natural_names()
    se = np.array([res.se.get(k, np.nan) for k in names])
    z = np.abs(est - true) / se
    return {k: {"sinh": float(t), "uoc_luong": float(e), "se": float(s), "abs_z": float(zz)}
            for k, t, e, s, zz in zip(names, true, est, se, z)}


def moments(y):
    y = np.asarray(y, float)
    s = pd.Series(y)
    return {"mean": float(y.mean()), "sd": float(y.std(ddof=1)), "skew": float(s.skew()), "exkurt": float(s.kurt()),
            "rho1": float(s.autocorr(1)), "rho1_sq": float(pd.Series(y * y).autocorr(1))}


def variance_check(spec, d, n_paths=20, n=200_000, seed=SEED_SIM):
    """Phương sai mẫu hữu hạn và ổn định theo độ dài chuỗi."""
    rng = np.random.default_rng(seed)
    lens = [1_000, 10_000, 100_000, n]
    tab = np.empty((n_paths, len(lens)))
    finite = True
    for i in range(n_paths):
        y, _ = spec.simulate(d, n, rng, burn=250)
        finite &= bool(np.all(np.isfinite(y)))
        for j, L in enumerate(lens):
            tab[i, j] = np.var(y[:L], ddof=1)
    return {"lengths": lens, "mean_var": tab.mean(axis=0).tolist(), "p5_var": np.percentile(tab, 5, axis=0).tolist(),
            "p95_var": np.percentile(tab, 95, axis=0).tolist(), "max_var": tab.max(axis=0).tolist(), "all_finite": finite,
            "n_paths": n_paths}


def sim_moments(spec, d, n_obs, n_paths=200, seed=SEED_SIM + 1):
    """Mô men của chuỗi mô phỏng cùng độ dài đoạn huấn luyện, để đối chiếu với dữ liệu."""
    rng = np.random.default_rng(seed)
    rows, bear = [], []
    for _ in range(n_paths):
        y, s = spec.simulate(d, n_obs, rng, burn=250)
        rows.append(moments(y))
        bear.append(float(np.mean(s == spec.K - 1)) if spec.K == 2 else 0.0)
    df = pd.DataFrame(rows)
    out = {c: {"median": float(df[c].median()), "p5": float(df[c].quantile(0.05)), "p95": float(df[c].quantile(0.95))}
           for c in df.columns}
    out["bear_share"] = {"median": float(np.median(bear))}
    return out


def fmt_fit(diag):
    lines = [f"  log-likelihood {diag['loglik']:.3f} | k = {diag['k']} | T = {diag['n_obs']} | BIC {diag['BIC']:.3f}"
             f" | AIC {diag['AIC']:.3f}",
             f"  hội tụ (Q006): {diag['converged']} | BFGS: {diag['message']} | max|gradient| {diag['grad_max']:.2e}"
             f" | Hessian xác định dương: {diag['hessian_pd']}"
             f" | số điểm khởi đầu cho nghiệm hữu hạn: {diag['n_starts_ok']}/21"]
    p = diag["params"]
    se = diag["se"]
    for name, val in p.items():
        if name in ("P",) or val is None:
            continue
        lines.append(f"  {name} = {np.round(np.asarray(val, float), 6).tolist()}")
    if se:
        lines.append("  sai số chuẩn: " + ", ".join(f"{k}={v:.4g}" for k, v in se.items()))
    for key in ("stationary_prob", "delta", "duration", "uncond_mean", "rho_M", "rho_Q", "a1_plus_b", "init_var",
                "uncond_var_mean0"):
        if key in diag:
            val = diag[key]
            lines.append(f"  {key} = {np.round(np.asarray(val, float), 6).tolist()}")
    lines.append(f"  chạm biên: {diag['flags'] if diag['flags'] else 'không'}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(GOC / "data" / "processed"))
    ap.add_argument("--out-dir", default=str(GOC / "data" / "processed"))
    ap.add_argument("--n-random", type=int, default=20)
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    t0 = time.time()
    x = load_excess_returns(data_dir)
    y = x.to_numpy()
    log = [f"S1 - ước lượng DGP (Proposal 5.4) | {time.strftime('%Y-%m-%d %H:%M:%S')}",
           f"Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | pandas {pd.__version__}",
           f"Seed ước lượng {SEED_FIT} | seed mô phỏng {SEED_SIM} | điểm khởi đầu: 1 từ dữ liệu + {args.n_random} ngẫu nhiên",
           f"Dữ liệu: lợi suất log vượt rf x 100, {x.index.min().date()} -> {x.index.max().date()}, {len(y)} phiên",
           f"Mô men dữ liệu: {json.dumps({k: round(v, 4) for k, v in moments(y).items()}, ensure_ascii=False)}",
           f"Dung sai chạm biên: xác suất chuyển/b/rho(M) cách biên < {g.EPS_BIEN}; a0, a1 < {g.EPS_A1}; "
           f"nu trong 1% của biên ({g.NU_LO}, {g.NU_HI}); |phi| > 0,99", ""]
    specs = {
        "ms_gauss": g.Spec("ms_gauss", dist="norm"),
        "carry": g.Spec("carry", dist="norm"),        # MS-AR(1) Gaussian (Q005 mục 2; bản t không hội tụ, nu chạm biên)
        "msgarch_norm": g.Spec("msgarch", dist="norm"),
        "msgarch_t": g.Spec("msgarch", dist="t"),
        "garch_t": g.Spec("msgarch", K=1, dist="t"),
    }
    fits = {}
    for key, spec in specs.items():
        res = g.fit(spec, y, n_random=args.n_random, seed=SEED_FIT)
        fits[key] = res
        log.append(f"[{key}] {spec.name}")
        log += fmt_fit(g.diagnostics(res))
        log.append("")

    # Chọn MS-GARCH (Proposal 5.4): trong các bản đầy đủ hợp lệ, chọn BIC nhỏ nhất;
    # không bản đầy đủ nào hợp lệ -> F1 (cũng chọn theo BIC); F1 cũng không hợp lệ -> F2 (bỏ MS-GARCH).
    def valid(r):
        return len(g.needs_fallback(r)) == 0

    full = {k: fits[k] for k in ("msgarch_norm", "msgarch_t")}
    reasons = {k: g.needs_fallback(r) for k, r in full.items()}
    log.append("Chọn DGP MS-GARCH (Proposal 5.4):")
    for k, r in full.items():
        log.append(f"  {k}: BIC {r.bic:.3f} | lý do không hợp lệ: {reasons[k] if reasons[k] else 'không'}")
    chosen_key, branch = None, None
    cands = {k: r for k, r in full.items() if valid(r)}
    if cands:
        chosen_key, branch = min(cands, key=lambda k: cands[k].bic), "đầy đủ"
    else:
        log.append("  Không bản đầy đủ nào hợp lệ -> ước lượng F1 (a1, b chung; Haas et al. 2004, pt. 18)")
        for dist in ("norm", "t"):
            k = f"msgarch_F1_{dist}"
            fits[k] = g.fit(g.Spec("msgarch", dist=dist, shared_ab=True), y, n_random=args.n_random, seed=SEED_FIT)
            log.append(f"[{k}]")
            log += fmt_fit(g.diagnostics(fits[k]))
        f1 = {k: fits[k] for k in ("msgarch_F1_norm", "msgarch_F1_t") if valid(fits[k])}
        if f1:
            chosen_key, branch = min(f1, key=lambda k: f1[k].bic), "F1"
        else:
            branch = "F2"
    log.append(f"  => Nhánh: {branch}; DGP MS-GARCH dùng: {chosen_key if chosen_key else 'không (F2: bỏ MS-GARCH)'}")
    log.append("")

    # Kiểm tra phương sai hữu hạn
    vchk = None
    if chosen_key:
        r = fits[chosen_key]
        vchk = variance_check(r.spec, r.params)
        log.append(f"Phương sai mẫu của chuỗi mô phỏng {chosen_key} ({vchk['n_paths']} chuỗi, burn-in 250):")
        for L, m, lo, hi, mx in zip(vchk["lengths"], vchk["mean_var"], vchk["p5_var"], vchk["p95_var"], vchk["max_var"]):
            log.append(f"  n = {L:>7}: trung bình {m:.4f} | P5 {lo:.4f} | P95 {hi:.4f} | lớn nhất {mx:.4f}")
        log.append(f"  mọi giá trị hữu hạn: {vchk['all_finite']} | phương sai mẫu dữ liệu huấn luyện: {np.var(y, ddof=1):.4f}")
        log.append("")

    # Mô men chuỗi mô phỏng so với dữ liệu
    final = {"ms_gauss": fits["ms_gauss"], "carry": fits["carry"], "garch_t": fits["garch_t"]}
    if chosen_key:
        final["msgarch"] = fits[chosen_key]
    log.append(f"Mô men 200 chuỗi mô phỏng dài {len(y)} phiên (trung vị [P5, P95]) so với dữ liệu:")
    dm = moments(y)
    sims = {}
    for key, r in final.items():
        sm = sim_moments(r.spec, r.params, len(y))
        sims[key] = sm
        parts = [f"{c} {sm[c]['median']:.3f} [{sm[c]['p5']:.3f}, {sm[c]['p95']:.3f}] (dữ liệu {dm[c]:.3f})"
                 for c in ("sd", "skew", "exkurt", "rho1", "rho1_sq")]
        log.append(f"  {key}: " + " | ".join(parts) + f" | tỷ lệ Bear {sm['bear_share']['median']:.3f}")
    log.append("")
    log.append("Kiểm tra phục hồi tham số (10.000 phiên, tiêu chí |z| < 2):")
    ph = {}
    for key, r in final.items():
        ph[key] = phuc_hoi(r)
        bad = {k: round(v["abs_z"], 2) for k, v in ph[key].items() if not (v["abs_z"] < 2)}
        log.append(f"  {key}: |z| lớn nhất {max(v['abs_z'] for v in ph[key].values()):.2f} | tham số |z| >= 2: "
                   f"{bad if bad else 'không'}")
    log.append("")
    log.append(f"Thời gian chạy: {time.time() - t0:.1f} giây")

    out = {"train": [TRAIN_START, TRAIN_END], "n_obs": len(y), "units": "phần trăm (100 x lợi suất log vượt rf)",
           "seed_fit": SEED_FIT, "seed_sim": SEED_SIM, "msgarch_branch": branch, "msgarch_chosen": chosen_key,
           "fits": {k: g.diagnostics(r) for k, r in fits.items()},
           "dgp": {k: {"spec": {"kind": r.spec.kind, "K": r.spec.K, "dist": r.spec.dist, "shared_ab": r.spec.shared_ab},
                       "params": g.diagnostics(r)["params"]} for k, r in final.items()},
           "variance_check": vchk, "sim_moments": sims, "data_moments": dm, "phuc_hoi": ph}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "s1_tham_so_dgp.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                                 encoding="utf-8")
    (out_dir / "s1_kiem_dinh.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    sys.exit(main())
