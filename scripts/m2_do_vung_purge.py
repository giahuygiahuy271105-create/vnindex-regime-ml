"""M2 – kiểm tra độ vững (Q013): C của logistic L1 khi bỏ khỏi train e phiên quanh mỗi khối test của CV.

Thiết kế chính giữ e = 0 (Q010 mục 1, Q013). Script này chỉ báo cáo; không lựa chọn nào dùng kết quả của nó.
Dữ liệu cắt khi đọc tại 31/12/2015; mốc τ0 = 31/12/2015.
Chạy: python scripts/m2_do_vung_purge.py --breadth-rule tau
Đầu ra: data/processed/m2_do_vung_purge.csv, data/processed/m2_do_vung_purge_kiem_dinh.txt; một dòng nhat_ky_chay.csv.
"""
import argparse
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn

import m1_tang2 as M
import t1_walk_forward as t1

E_GRID = (0, 21, 63, 126)        # 0 = thiết kế chính; 21 = một chu kỳ refit; 63, 126 = 1 và 2 lần halflife dài nhất (63)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--breadth-rule", choices=["tau", "gop"], required=True)
    args = ap.parse_args(argv)
    import r1_chay_oos as r1
    t0 = time.time()
    lam = json.loads((M.PROC / "s4_chon_cau_hinh.json").read_text(encoding="utf-8"))["lambda"]["chon"]
    M._init(M.PROC, M.CHON_DEN)
    dates = M._CTX["r"].index
    if dates.max() > pd.Timestamp(M.CHON_DEN):
        r1.dung_neu_loi(["chỉ được dùng dữ liệu đến 31/12/2015"])
    tau0 = dates.get_loc(pd.Timestamp(t1.FIRST_TAU))
    L = [f"M2 – kiểm tra độ vững theo khoảng loại e (Q013) | {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | "
         f"scikit-learn {sklearn.__version__} | {platform.platform()}",
         f"λ = {lam:g} | τ0 {dates[tau0].date()} | dữ liệu đến {dates.max().date()} | quy tắc breadth {args.breadth_rule}"
         f" | e {list(E_GRID)} | thiết kế chính e = 0", ""]
    print("\n".join(L), flush=True)
    rows = []
    for pb in M.PHIEN_BAN:
        for e in E_GRID:
            r = M.m2_chon_C(M._CTX, pb, lam, tau0, args.breadth_rule, e=e)
            rows.append({"phien_ban": pb, "e": e, "C": r["C"], "C_best": r["C_best"],
                         **{f"dev_{c:.4g}": d for c, d in zip(r["luoi_C"], r["deviance"])}})
            s = f"{pb:>6} e={e:3d}: C = {r['C']:.4g} (deviance nhỏ nhất tại {r['C_best']:.4g})"
            print(s, flush=True)
            L.append(s)
    D = pd.DataFrame(rows)
    doi = D.groupby("phien_ban").apply(lambda g: g["C"].nunique() > 1, include_groups=False)
    L += ["", "Phiên bản có C đổi theo e: " + (", ".join(doi[doi].index) or "không có"),
          f"Thời gian chạy: {(time.time() - t0) / 60:.1f} phút"]
    f_c, f_l = M.PROC / "m2_do_vung_purge.csv", M.PROC / "m2_do_vung_purge_kiem_dinh.txt"
    D.to_csv(f_c, index=False)
    f_l.write_text("\n".join(L) + "\n", encoding="utf-8")
    r1.ghi_nhat_ky("m2_do_vung_purge.py", "do_vung", {"lam": lam, "e": list(E_GRID), "breadth_rule": args.breadth_rule,
                                                      "du_lieu_den": M.CHON_DEN}, M.SEED, [f_c],
                   dau_vao=[M.PROC / "d1_vnindex.csv", M.PROC / "d2_rf.csv", M.PROC / "f1_feature.csv",
                            M.PROC / "s4_chon_cau_hinh.json"])
    print("\n".join(L[-3:]))


if __name__ == "__main__":
    main(sys.argv[1:])
