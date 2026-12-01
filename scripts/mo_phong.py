"""Monte Carlo của Proposal 5.4 và 6.1: sinh chuỗi từ 4 DGP của S1, ước lượng tầng 1 và heuristic, tính metric 5.2.
Bước này chỉ sinh chuỗi, ước lượng và ghi metric theo chuỗi x cấu hình. Chọn λ, chọn tham số heuristic và kiểm định H1
làm ở bước sau, chỉ đọc file metric.

Chạy từ thư mục gốc repo:  python scripts/mo_phong.py --jobs 4
                           (chạy lại cùng lệnh để tiếp tục: chuỗi đã xong không chạy lại)
Đầu vào (chỉ đọc):         data/processed/s1_tham_so_dgp.json
                           data/processed/d1_vnindex.csv, CHỈ cột ngày, để đếm số phiên 2016-2025 (độ dài đoạn đánh giá,
                           Proposal 5.4); không đọc giá sau 2015.
Đầu ra:                    data/processed/s3_tam/               một file cho mỗi chuỗi (để tiếp tục khi dừng giữa chừng)
                           data/processed/s3_metric_hc.csv.gz    metric theo chuỗi x cấu hình, bộ hiệu chỉnh
                           data/processed/s3_metric_kd.csv.gz    metric theo chuỗi x cấu hình, bộ kiểm định
                           data/processed/s3_chan_doan.csv.gz    chẩn đoán hội tụ và thời gian theo chuỗi
                           data/processed/s3_kiem_dinh.txt       thông tin chạy, KHÔNG có metric nhận diện

Thiết kế (Proposal 5.3, 5.4, 6.1; Q001 mục 1, 5; Q002 mục 6):
  - 4 DGP x (200 chuỗi hiệu chỉnh + 200 chuỗi kiểm định), hai dãy seed riêng.
  - Mỗi chuỗi: 250 phiên khởi động feature + đoạn huấn luyện (số phiên 2006-2015) + đoạn đánh giá (số phiên 2016-2025).
    Bộ sinh DGP tự bỏ thêm 250 phiên burn-in của chính nó và bắt đầu từ phân phối dừng (dgp.Spec.simulate).
    Đoạn huấn luyện phải có đủ hai trạng thái, nếu không thì sinh lại và đếm (Nystrup et al. 2020, tr. 7).
  - Gaussian HMM, Student-t HMM: ML trực tiếp (BFGS, Q005 mục 1), 1 điểm từ dữ liệu + 4 điểm ngẫu nhiên, ước lượng một lần trên đoạn huấn luyện; xác suất
    filtered với tham số cố định; ngưỡng 0,05; 0,10; ...; 0,95 cho cả hai (0,5/0,6/0,7 của Gaussian là mốc H1; cả lưới
    dùng cho đường đánh đổi và phân tích phụ của 6.1).
  - Jump Model: lưới chọn λ {5, 15, 50, 150, 500}, điểm mép 5/3 và 1.500 (Q001 mục 1), lưới so khớp mịn [0, 5] bước 0,25
    (Q002 mục 6; λ = 0 là k-means trên cùng feature). Mọi λ chạy trên mọi DGP, cả hai bộ.
  - Heuristic: MA L {20, 50, 100, 150, 200} + mép 10, 300; volatility p {50, ..., 90} + mép 40, 95.
  - Metric 5.2 trên đoạn đánh giá so với trạng thái thật (Bear = trạng thái có độ lệch chuẩn cao hơn, Q005 mục 3); không ghép nhãn bằng
    hoán vị. Báo động giả với cửa sổ 20 (chính), 10 và 40 (phụ lục).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # một luồng mỗi tiến trình khi chạy song song

import argparse
import json
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgp as g  # noqa: E402
import heuristic as h  # noqa: E402
import metric as mt  # noqa: E402
import mo_hinh as m  # noqa: E402

GOC = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC = GOC / "data" / "processed"
SEED_BO = {"hc": 20160201, "kd": 20160202}
N_FEATURE_BURN = 250
N_RANDOM = 4
DGP_ORDER = ("ms_gauss", "carry", "msgarch", "garch_t")
MAX_REGEN = 1000
OOS_START, OOS_END = "2016-01-01", "2025-12-31"

THR_GRID = tuple(round(0.05 * k, 2) for k in range(1, 20))
LAM_CHON = (5.0, 15.0, 50.0, 150.0, 500.0)
LAM_MEP = (5.0 / 3.0, 1500.0)
LAM_MIN = tuple(round(0.25 * k, 2) for k in range(0, 21))          # 0; 0,25; ...; 5
LAM_GRID = tuple(sorted(set(LAM_CHON) | set(LAM_MEP) | set(LAM_MIN)))
MA_GRID = (10, 20, 50, 100, 150, 200, 300)
VOL_GRID = (40, 50, 60, 70, 80, 90, 95)
FA_WINDOWS = (20, 10, 40)
METRIC_KEYS = ("so_dot", "do_tre_trung_vi", "so_bo_lo", "ty_le_bo_lo", "false_alarm", "false_alarm_nam",
               "false_alarm_chua_xac_dinh", "false_alarm_nam_ke_ca_chua_xac_dinh", "flicker_nam", "bac")


def load_dgps(proc: Path = PROC):
    raw = json.loads((proc / "s1_tham_so_dgp.json").read_text(encoding="utf-8"))
    out = {}
    for key in DGP_ORDER:
        if key not in raw["dgp"]:
            continue                                  # nhánh F2 của S1: không có MS-GARCH
        sp = raw["dgp"][key]["spec"]
        spec = g.Spec(sp["kind"], K=sp["K"], dist=sp["dist"], shared_ab=sp["shared_ab"])
        d = {k: (None if v is None else (float(v) if np.isscalar(v) else np.asarray(v, float)))
             for k, v in raw["dgp"][key]["params"].items()}
        out[key] = (spec, d)
    return out, int(raw["n_obs"])


def count_oos_sessions(proc: Path = PROC) -> int:
    dates = pd.read_csv(proc / "d1_vnindex.csv", usecols=["date"], parse_dates=["date"])["date"]
    return int(((dates >= OOS_START) & (dates <= OOS_END)).sum())


def simulate_chain(spec, d, n_train, n_eval, rng):
    """Trả về (r phần trăm, trạng thái thật 0/1, số lần sinh lại). Bear của DGP = chỉ số K-1 (độ lệch chuẩn cao hơn)."""
    n = N_FEATURE_BURN + n_train + n_eval
    for regen in range(MAX_REGEN):
        y, s = spec.simulate(d, n, rng, burn=250)
        s_tr = s[N_FEATURE_BURN:N_FEATURE_BURN + n_train]
        if spec.K == 1 or len(np.unique(s_tr)) == 2:
            truth = np.zeros(len(s), dtype=int) if spec.K == 1 else (s == spec.K - 1).astype(int)
            return y, truth, regen
    raise RuntimeError(f"Sau {MAX_REGEN} lần vẫn không sinh được đoạn huấn luyện có đủ hai trạng thái")


def metric_row(sig, truth, **tag):
    s = mt.summarize(sig, truth, window=FA_WINDOWS[0])
    row = dict(tag)
    row.update({k: s[k] for k in METRIC_KEYS})
    for w in FA_WINDOWS[1:]:
        sw = mt.summarize(sig, truth, window=w)
        row[f"false_alarm_nam_w{w}"] = sw["false_alarm_nam"]
    row["do_tre_cac_dot"] = ";".join(str(-1 if r["do_tre"] is None else r["do_tre"]) for r in s["bang_dot"])
    return row


def run_chain(seed, dgp, spec, d, i, n_train, n_eval, tag=None, lam_grid=LAM_GRID):
    """Một chuỗi: trả về (các dòng metric, dòng chẩn đoán). Mọi seed con rút từ rng của chuỗi theo thứ tự cố định."""
    rng = np.random.default_rng([seed, DGP_ORDER.index(dgp), i])
    y, truth_all, regen = simulate_chain(spec, d, n_train, n_eval, rng)
    a, b = N_FEATURE_BURN, N_FEATURE_BURN + n_train        # huấn luyện = [a, b), đánh giá = [b, end)
    y_tr, truth = y[a:b], truth_all[b:]
    key = dict(tag or {}, dgp=dgp, chuoi=i)
    rows, diag = [], dict(key, so_lan_sinh_lai=regen, ty_le_bear_danh_gia=float(truth.mean()))
    t_all = time.perf_counter()

    for dist, name in (("norm", "gauss_hmm"), ("t", "t_hmm")):
        seed_fit = int(rng.integers(2**31))
        model = m.HMM(dist)
        t0 = time.perf_counter()
        fit = m.fit_hmm(model, y_tr, n_random=N_RANDOM, seed=seed_fit)
        prob = model.filtered_bear(y[a:], fit.params)[n_train:]
        diag.update({f"{name}_hoi_tu": fit.converged, f"{name}_diem_tot_nhat": fit.best_start,
                     f"{name}_so_diem_hop_le": fit.n_starts_ok, f"{name}_loglik": fit.loglik,
                     f"{name}_canh_bao": "; ".join(fit.flags), f"{name}_giay": time.perf_counter() - t0})
        if dist == "t":
            diag.update(t_hmm_nu=fit.params["nu"], t_hmm_nu_cham_can=fit.nu_at_cap)
        for thr in THR_GRID:
            rows.append(metric_row((prob > thr).astype(int), truth, **key, mo_hinh=name, tham_so=thr))

    r_dec = y / 100.0                                       # feature Jump Model dùng đơn vị thập phân
    X = m.jump_features(r_dec)
    t0 = time.perf_counter()
    for lam in lam_grid:
        jf = m.fit_jump(X[a:b], y_tr, lam, n_init=10, seed=int(rng.integers(2**31)))
        sig = m.jump_online(X, jf, window=n_train, start=b)
        rows.append(metric_row(sig, truth, **key, mo_hinh="jump", tham_so=lam))
        diag[f"jump_{lam:g}_mot_trang_thai"] = jf.one_state
    diag["jump_giay"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    P = h.price_index(r_dec)
    for L in MA_GRID:
        rows.append(metric_row(h.ma_signal(P, L)[b:], truth, **key, mo_hinh="ma", tham_so=L))
    sd = h.rolling_sd(y)
    for p in VOL_GRID:
        q = h.vol_threshold(sd, slice(a, b), p)
        rows.append(metric_row(h.vol_signal(sd, q)[b:], truth, **key, mo_hinh="vol", tham_so=p))
    diag["heuristic_va_metric_giay"] = time.perf_counter() - t0
    diag["giay"] = time.perf_counter() - t_all
    return rows, diag


# ---- chạy song song, ghi từng chuỗi để tiếp tục khi dừng ----
_CTX = {}


def _init(proc, n_train, n_eval):
    _CTX["dgps"], _ = load_dgps(Path(proc))
    _CTX["n_train"], _CTX["n_eval"] = n_train, n_eval


def _task(job):
    bo, dgp, i, tmp = job
    spec, d = _CTX["dgps"][dgp]
    rows, diag = run_chain(SEED_BO[bo], dgp, spec, d, i, _CTX["n_train"], _CTX["n_eval"], tag={"bo": bo})
    stem = Path(tmp) / f"{bo}_{dgp}_{i:03d}"
    pd.DataFrame(rows).to_csv(f"{stem}_metric.csv", index=False, encoding="utf-8")
    pd.DataFrame([diag]).to_csv(f"{stem}_chan_doan.csv", index=False, encoding="utf-8")   # ghi sau cùng = chuỗi xong
    return job[:3], diag["giay"]


def summary_lines(diag):
    L = [f"Chuỗi xong: {len(diag)} | thời gian trung bình mỗi chuỗi {diag['giay'].mean():.1f} giây "
         f"(Gaussian {diag['gauss_hmm_giay'].mean():.1f}, Student-t {diag['t_hmm_giay'].mean():.1f}, "
         f"Jump {diag['jump_giay'].mean():.1f})",
         f"Sinh lại do đoạn huấn luyện thiếu trạng thái: {diag.groupby(['bo', 'dgp'])['so_lan_sinh_lai'].sum().to_dict()}",
         "", "Chẩn đoán HMM:"]
    for name in ("gauss_hmm", "t_hmm"):
        L.append(f"  {name}: hội tụ {diag[f'{name}_hoi_tu'].mean():.1%} | nghiệm tốt nhất từ điểm ngẫu nhiên "
                 f"{(diag[f'{name}_diem_tot_nhat'] == 'ngau_nhien').mean():.1%} | có cảnh báo "
                 f"{(diag[f'{name}_canh_bao'].fillna('') != '').mean():.1%}")
    L.append(f"  t_hmm: ν chạm cận 40 {diag['t_hmm_nu_cham_can'].mean():.1%} | ν trung vị theo DGP "
             f"{diag.groupby('dgp')['t_hmm_nu'].median().round(1).to_dict()}")
    cols = [c for c in diag.columns if c.endswith("_mot_trang_thai")]
    L.append("  Jump Model chỉ còn một trạng thái (tỷ lệ chuỗi): "
             + ", ".join(f"λ={c[5:-15]}: {diag[c].mean():.0%}" for c in cols))
    return L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc-dir", default=str(PROC))
    ap.add_argument("--out-dir", default=str(PROC))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n-chuoi", type=int, default=200)
    ap.add_argument("--n-train", type=int, default=None, help="chỉ dùng trong test")
    ap.add_argument("--n-eval", type=int, default=None, help="chỉ dùng trong test")
    ap.add_argument("--dgp", nargs="*", default=None)
    args = ap.parse_args(argv)
    proc, out_dir = Path(args.proc_dir), Path(args.out_dir)
    tmp = out_dir / "s3_tam"
    tmp.mkdir(parents=True, exist_ok=True)
    dgps, n_obs = load_dgps(proc)
    dgp_list = args.dgp or [k for k in DGP_ORDER if k in dgps]
    n_train = args.n_train or n_obs
    n_eval = args.n_eval or count_oos_sessions(proc)
    jobs = [(bo, dgp, i, str(tmp)) for bo in ("hc", "kd") for dgp in dgp_list for i in range(args.n_chuoi)
            if not (tmp / f"{bo}_{dgp}_{i:03d}_chan_doan.csv").exists()]
    total = 2 * len(dgp_list) * args.n_chuoi
    head = [f"S3 - Monte Carlo đầy đủ | {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | "
            f"pandas {pd.__version__} | {platform.platform()}",
            f"Seed {SEED_BO} | {args.n_chuoi} chuỗi mỗi DGP mỗi bộ | DGP {dgp_list} | {args.jobs} tiến trình",
            f"Độ dài: khởi động {N_FEATURE_BURN} + huấn luyện {n_train} + đánh giá {n_eval} phiên",
            f"HMM: 1 điểm dữ liệu + {N_RANDOM} ngẫu nhiên | ngưỡng {THR_GRID[0]}-{THR_GRID[-1]} | "
            f"λ {[round(x, 4) for x in LAM_GRID]} | MA {MA_GRID} | vol {VOL_GRID} | báo động giả cửa sổ {FA_WINDOWS}",
            f"Còn {len(jobs)}/{total} chuỗi cần chạy", ""]
    print("\n".join(head), flush=True)
    t_start = time.time()
    if jobs:
        with Pool(args.jobs, initializer=_init, initargs=(str(proc), n_train, n_eval)) as pool:
            for k, _ in enumerate(pool.imap_unordered(_task, jobs), 1):
                if k % 10 == 0 or k == len(jobs):
                    el = (time.time() - t_start) / 60
                    print(f"  {k}/{len(jobs)} chuỗi | {el:.1f} phút | còn khoảng {el / k * (len(jobs) - k):.0f} phút",
                          flush=True)
    done = sorted(tmp.glob("*_chan_doan.csv"))
    if len(done) < total:
        print(f"Mới xong {len(done)}/{total} chuỗi; chạy lại lệnh để tiếp tục.")
        return None
    for bo in ("hc", "kd"):
        parts = [pd.read_csv(f) for f in sorted(tmp.glob(f"{bo}_*_metric.csv"))]
        pd.concat(parts, ignore_index=True).to_csv(out_dir / f"s3_metric_{bo}.csv.gz", index=False, encoding="utf-8")
    diag = pd.concat([pd.read_csv(f) for f in done], ignore_index=True)
    diag.to_csv(out_dir / "s3_chan_doan.csv.gz", index=False, encoding="utf-8")
    log = head + [f"Thời gian thực lần chạy này: {(time.time() - t_start) / 60:.1f} phút"] + summary_lines(diag)
    (out_dir / "s3_kiem_dinh.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log[len(head):]), flush=True)
    return diag


if __name__ == "__main__":
    main(sys.argv[1:])
