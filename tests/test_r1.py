"""Kiểm tra chốt chặn OOS và nhật ký (scripts/r1_chay_oos.py). Chạy: python -m pytest tests/test_r1.py -q

Tạo một repo git tạm: không có tag pre-oos -> từ chối; có tag nhưng còn thay đổi chưa commit -> từ chối; chỉ nhat_ky_chay.csv
thay đổi -> được chạy; đã chạy OOS ở cùng commit -> từ chối, trừ khi có lý do chạy lại; nhật ký ghi SHA-256 của đầu ra.
"""
import csv
import json
import os
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import r1_chay_oos as r1  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="cần git")


def _git(goc, *a):
    subprocess.run(["git", *a], cwd=goc, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "test")
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "nhat_ky_chay.csv").write_text(",".join(r1.COT) + "\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_chot_chan(repo):
    loi = r1.kiem_tra_truoc_oos("x.py", goc=repo, chay_pytest=False)
    assert any("chưa có tag" in e for e in loi)
    _git(repo, "tag", r1.TAG)
    assert r1.kiem_tra_truoc_oos("x.py", goc=repo, chay_pytest=False) == []
    (repo / "a.txt").write_text("y")
    assert any("chưa commit" in e for e in r1.kiem_tra_truoc_oos("x.py", goc=repo, chay_pytest=False))
    (repo / "a.txt").write_text("x")
    (repo / "moi.py").write_text("z")
    assert any("chưa commit" in e for e in r1.kiem_tra_truoc_oos("x.py", goc=repo, chay_pytest=False))
    (repo / "moi.py").unlink()
    out = repo / "out.csv"
    out.write_text("1,2\n")
    r1.ghi_nhat_ky("x.py", "oos", {"a": 1}, 7, [out], goc=repo)
    out.unlink()
    assert r1.kiem_tra_truoc_oos("y.py", goc=repo, chay_pytest=False) == []       # chỉ nhật ký thay đổi
    loi = r1.kiem_tra_truoc_oos("x.py", goc=repo, chay_pytest=False)
    assert any("đã chạy OOS" in e for e in loi)
    assert r1.kiem_tra_truoc_oos("x.py", goc=repo, chay_lai="sửa lỗi in", chay_pytest=False) == []
    rows = list(csv.DictReader(open(repo / "nhat_ky_chay.csv", encoding="utf-8")))
    assert rows[-1]["script"] == "x.py" and rows[-1]["che_do"] == "oos"
    assert len(json.loads(rows[-1]["ghi_chu"])["sha256"]["out.csv"]) == 16


def test_nhat_ky_danh_dau_code_chua_commit(repo):
    h = r1.commit_hien_tai(repo)
    assert "+" not in h                                                       # cây sạch
    (repo / "nhat_ky_chay.csv").write_text(",".join(r1.COT) + "\n\n")
    assert r1.commit_hien_tai(repo) == h                                      # chỉ nhật ký đổi -> không đánh dấu
    (repo / "a.txt").write_text("sua")
    assert r1.commit_hien_tai(repo) == h + "+chua_commit"
    assert r1.commit_hien_tai(repo, danh_dau=False) == h
    r1.ghi_nhat_ky("x.py", "thu", {}, 1, [], goc=repo)
    rows = list(csv.DictReader(open(repo / "nhat_ky_chay.csv", encoding="utf-8")))
    assert rows[-1]["commit"] == h + "+chua_commit"
