"""R1 - Chốt chặn trước khi chạy OOS 2016–2025 và nhật ký chạy (CLAUDE.md "Chạy OOS 2016–2025"; kế hoạch R1–R3).

Dùng theo hai cách:
  1. Thư viện: t1_walk_forward.py và m1_tang2.py gọi kiem_tra_truoc_oos() trước khi chạy chế độ OOS và ghi_nhat_ky() sau
     khi chạy xong. Chế độ chạy thử (--thu, chỉ dữ liệu <= 31/12/2015) không cần chốt chặn nhưng vẫn ghi nhật ký.
  2. Dòng lệnh (R2 + R3):  python scripts/r1_chay_oos.py --jobs 8
     -> chạy T1 rồi M1 ở chế độ OOS, mỗi script tự kiểm tra chốt chặn.

Chốt chặn (từ chối chạy nếu không đạt):
  - tag pre-oos tồn tại và nằm trong lịch sử HEAD;
  - cây làm việc sạch: không có thay đổi chưa commit, trừ nhat_ky_chay.csv (thư mục data/ bị .gitignore nên không tính);
  - pytest toàn bộ tests/ qua;
  - script chưa từng chạy OOS ở cùng commit (chạy đúng một lần); muốn chạy lại phải ghi lý do bằng --chay-lai "<lý do>".
Nhật ký: mỗi lần chạy thêm một dòng vào nhat_ky_chay.csv (thoi_diem, commit, script, che_do, cau_hinh, seed, ghi_chu);
ghi_chu chứa SHA-256 của các file đầu ra. Số dòng OOS dùng cho N̂ của Deflated Sharpe Ratio (B3).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

GOC = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NHAT_KY = "nhat_ky_chay.csv"
TAG = "pre-oos"
COT = ["thoi_diem", "commit", "script", "che_do", "cau_hinh", "seed", "ghi_chu"]


def _git(args, goc):
    return subprocess.run(["git", *args], cwd=goc, capture_output=True, text=True)


def thay_doi_chua_commit(goc=GOC):
    """Các dòng git status (kể cả file chưa theo dõi), bỏ qua nhat_ky_chay.csv."""
    st = _git(["status", "--porcelain", "--untracked-files=all"], goc).stdout.splitlines()
    return [s for s in st if s[3:].strip().strip('"') != NHAT_KY]


def commit_hien_tai(goc=GOC, danh_dau=True):
    """Hash ngắn của HEAD; danh_dau=True thêm "+chua_commit" khi code đang chạy khác HEAD (trừ nhat_ky_chay.csv)."""
    r = _git(["rev-parse", "--short", "HEAD"], goc)
    if r.returncode != 0:
        return "khong_co_git"
    h = r.stdout.strip()
    return h + "+chua_commit" if danh_dau and thay_doi_chua_commit(goc) else h


def kiem_tra_truoc_oos(script, goc=GOC, chay_lai=None, chay_pytest=True):
    """Trả danh sách lỗi (rỗng = được chạy)."""
    loi = []
    if _git(["rev-parse", "-q", "--verify", f"refs/tags/{TAG}"], goc).returncode != 0:
        loi.append(f"chưa có tag {TAG}")
    elif _git(["merge-base", "--is-ancestor", TAG, "HEAD"], goc).returncode != 0:
        loi.append(f"tag {TAG} không nằm trong lịch sử HEAD")
    ban = thay_doi_chua_commit(goc)
    if ban:
        loi.append("còn thay đổi chưa commit: " + ", ".join(s[3:] for s in ban[:5]) + (" ..." if len(ban) > 5 else ""))
    nk = goc / NHAT_KY
    if nk.exists() and not chay_lai:
        commit = commit_hien_tai(goc, danh_dau=False)
        with open(nk, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["script"] == script and row["che_do"] == "oos" and row["commit"].split("+")[0] == commit:
                    loi.append(f"{script} đã chạy OOS ở commit {commit} lúc {row['thoi_diem']}; chạy lại phải có --chay-lai")
                    break
    if chay_pytest and not loi:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/"], cwd=goc, capture_output=True, text=True)
        if r.returncode != 0:
            loi.append("pytest có test lỗi:\n" + r.stdout[-2000:])
    return loi


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def ghi_nhat_ky(script, che_do, cau_hinh, seed, dau_ra, goc=GOC, ghi_chu_them="", dau_vao=()):
    """Ghi một dòng nhật ký; SHA-256 (16 ký tự đầu) của file đầu ra và file đầu vào (data/ không nằm trong git)."""
    nk = goc / NHAT_KY
    moi = not nk.exists()
    hs = {Path(p).name: sha256(p) for p in dau_ra if Path(p).exists()}
    hv = {Path(p).name: sha256(p) for p in dau_vao if Path(p).exists()}
    row = {"thoi_diem": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": commit_hien_tai(goc), "script": script,
           "che_do": che_do, "cau_hinh": json.dumps(cau_hinh, ensure_ascii=False, default=str), "seed": seed,
           "ghi_chu": json.dumps({"sha256": hs, "sha256_dau_vao": hv, "ghi_chu": ghi_chu_them}, ensure_ascii=False)}
    with open(nk, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COT)
        if moi:
            w.writeheader()
        w.writerow(row)


def dung_neu_loi(loi):
    if loi:
        print("TỪ CHỐI CHẠY OOS:\n  - " + "\n  - ".join(loi))
        sys.exit(2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--chay-lai", default=None)
    args = ap.parse_args(argv)
    extra = ["--chay-lai", args.chay_lai] if args.chay_lai else []
    for cmd in (["scripts/t1_walk_forward.py", "--jobs", str(args.jobs)],
                ["scripts/m1_tang2.py", "--jobs", str(args.jobs), "--breadth-rule", "tau"]):
        print(f"== {' '.join(cmd)}", flush=True)
        r = subprocess.run([sys.executable, *cmd, *extra], cwd=GOC)
        if r.returncode != 0:
            sys.exit(r.returncode)


if __name__ == "__main__":
    main(sys.argv[1:])
