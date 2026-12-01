"""S2 - Đo thời gian Monte Carlo trên 20 chuỗi mỗi DGP và áp quy tắc cắt của Q001 mục 5.

Chạy từ thư mục gốc repo, TRÊN MÁY SẼ CHẠY S3:  python scripts/s2_do_thoi_gian.py --jobs 4
Đầu vào (chỉ đọc):  như scripts/mo_phong.py.
Đầu ra:             data/processed/s2_thoi_gian.csv (thời gian từng chuỗi), data/processed/s2_kiem_dinh.txt

Chuỗi chạy thử dùng seed riêng, không trùng hai bộ của S3. Không ghi metric nhận diện nào: chuỗi chạy thử không được dùng
để chọn λ, ngưỡng hay tham số heuristic.
Quy tắc cắt (Q001 mục 5): tổng thời gian ước tính của 200 + 200 chuỗi mỗi DGP > 20 giờ -> dùng 100 + 100.
Tổng thời gian ước tính = thời gian trung bình mỗi chuỗi (một tiến trình) x số chuỗi / số tiến trình.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mo_phong as mc  # noqa: E402

SEED_S2 = 20160203
NGAN_SACH_GIO = 20.0


def _task(job):
    dgp, i, n_train, n_eval = job
    dgps, _ = mc.load_dgps()
    spec, d = dgps[dgp]
    _, diag = mc.run_chain(SEED_S2, dgp, spec, d, i, n_train, n_eval, tag={"bo": "s2"})
    keep = ("dgp", "chuoi", "so_lan_sinh_lai", "giay", "gauss_hmm_giay", "t_hmm_giay", "jump_giay",
            "heuristic_va_metric_giay", "gauss_hmm_hoi_tu", "t_hmm_hoi_tu")
    return {k: diag[k] for k in keep}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4, help="số tiến trình sẽ dùng khi chạy S3")
    ap.add_argument("--n-chuoi", type=int, default=20)
    args = ap.parse_args(argv)
    dgps, n_train = mc.load_dgps()
    n_eval = mc.count_oos_sessions()
    dgp_list = [k for k in mc.DGP_ORDER if k in dgps]
    jobs = [(dgp, i, n_train, n_eval) for dgp in dgp_list for i in range(args.n_chuoi)]
    t0 = time.time()
    with Pool(args.jobs) as pool:
        rows = list(pool.imap_unordered(_task, jobs))
    wall = time.time() - t0
    df = pd.DataFrame(rows).sort_values(["dgp", "chuoi"])
    df.to_csv(mc.PROC / "s2_thoi_gian.csv", index=False, encoding="utf-8")

    per = float(df["giay"].mean())
    L = [f"S2 - đo thời gian | {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | "
         f"pandas {pd.__version__} | {platform.platform()} | {os.cpu_count()} CPU logic",
         f"Seed {SEED_S2} | {args.n_chuoi} chuỗi x {len(dgp_list)} DGP | {args.jobs} tiến trình | "
         f"huấn luyện {n_train} + đánh giá {n_eval} phiên | {len(mc.LAM_GRID)} giá trị λ",
         f"Thời gian thực: {wall / 60:.1f} phút", "",
         "Thời gian mỗi chuỗi (giây, một tiến trình): trung bình | trung vị | P90 | max"]
    for c in ("giay", "gauss_hmm_giay", "t_hmm_giay", "jump_giay", "heuristic_va_metric_giay"):
        x = df[c]
        L.append(f"  {c:<26} {x.mean():8.1f} | {x.median():8.1f} | {x.quantile(0.9):8.1f} | {x.max():8.1f}")
    L.append("  theo DGP (trung bình): " + ", ".join(f"{k} {v:.1f}" for k, v in df.groupby("dgp")["giay"].mean().items()))
    L.append("")
    est = {}
    for n in (200, 100):
        tot = 2 * n * len(dgp_list)
        est[n] = per * tot / args.jobs / 3600
        L.append(f"Ước tính {n} + {n} chuỗi mỗi DGP ({tot} chuỗi, {args.jobs} tiến trình): {est[n]:.1f} giờ")
    chon = 200 if est[200] <= NGAN_SACH_GIO else 100
    L += ["", f"Quy tắc Q001 mục 5 (ngân sách {NGAN_SACH_GIO:g} giờ): dùng {chon} + {chon} chuỗi mỗi DGP",
          f"Lệnh S3: python scripts/mo_phong.py --jobs {args.jobs} --n-chuoi {chon}",
          f"HMM hội tụ (chỉ chẩn đoán): Gaussian {df['gauss_hmm_hoi_tu'].mean():.0%}, Student-t {df['t_hmm_hoi_tu'].mean():.0%}"]
    (mc.PROC / "s2_kiem_dinh.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
