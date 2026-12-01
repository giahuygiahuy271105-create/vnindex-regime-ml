"""Bộ đo lường cho tín hiệu Bear nhị phân (Proposal 5.2).

  - Đợt Bear: một đoạn liên tục các ngày nhãn tham chiếu = 1; ngày bắt đầu là ngày đầu đoạn.
  - Độ trễ phát hiện: số phiên từ ngày bắt đầu đợt đến tín hiệu Bear đầu tiên trong đợt (0 nếu bật ngay ngày bắt đầu).
  - Bỏ lỡ: hết đợt mà không có tín hiệu nào.
  - Báo động giả: một lần chuyển 0 -> 1 tại t khi nhãn tại t là Bull và không có đợt Bear nào bắt đầu trong `window`
    phiên sau t. Phiên đầu mẫu có tín hiệu 1 không tính là một lần chuyển.
  - Cuối mẫu: lần chuyển tại t mà sau t còn ít hơn `window` phiên và chưa có đợt Bear theo sau là "chưa xác định":
    loại khỏi tử số và khỏi mẫu số (mẫu số = T - window phiên). Bản coi chúng là báo động giả (mẫu số = T phiên)
    được báo cáo kèm (cột *_ke_ca_chua_xac_dinh).
  - Flickering: số lần đổi tín hiệu mỗi năm. BAC = (TPR + TNR) / 2.
  - "Mỗi năm" = số phiên / phien_moi_nam (252 trên mô phỏng; số phiên trung bình mỗi năm trên dữ liệu thật).
"""
from __future__ import annotations

import numpy as np


def bear_episodes(label):
    """Danh sách (bắt đầu, kết thúc) theo chỉ số, kết thúc tính cả ngày đó."""
    lab = np.asarray(label, int)
    eps, t, T = [], 0, len(lab)
    while t < T:
        if lab[t] == 1:
            s = t
            while t + 1 < T and lab[t + 1] == 1:
                t += 1
            eps.append((s, t))
        t += 1
    return eps


def episode_table(signal, label):
    sig = np.asarray(signal, int)
    rows = []
    for s, e in bear_episodes(label):
        hit = np.flatnonzero(sig[s:e + 1] == 1)
        rows.append({"bat_dau": s, "ket_thuc": e, "do_dai": e - s + 1,
                     "do_tre": int(hit[0]) if len(hit) else None, "bo_lo": len(hit) == 0})
    return rows


def false_alarms(signal, label, window=20):
    """Trả về (danh sách false alarm đã xác định, danh sách lần chuyển chưa xác định ở cuối mẫu)."""
    sig = np.asarray(signal, int)
    lab = np.asarray(label, int)
    T = len(sig)
    onsets = np.zeros(T, dtype=bool)
    for s, _ in bear_episodes(lab):
        onsets[s] = True
    fa, cens = [], []
    for t in range(1, T):
        if sig[t] == 1 and sig[t - 1] == 0 and lab[t] == 0:
            if onsets[t + 1:t + 1 + window].any():
                continue                                   # báo động đúng
            if T - 1 - t < window:
                cens.append(t)                             # chưa đủ window phiên để kết luận
            else:
                fa.append(t)
    return fa, cens


def balanced_accuracy(signal, label):
    sig = np.asarray(signal, int)
    lab = np.asarray(label, int)
    pos, neg = lab == 1, lab == 0
    tpr = (sig[pos] == 1).mean() if pos.any() else np.nan
    tnr = (sig[neg] == 0).mean() if neg.any() else np.nan
    return float(np.nanmean([tpr, tnr])) if (pos.any() and neg.any()) else np.nan


def summarize(signal, label, window=20, phien_moi_nam=252.0):
    sig = np.asarray(signal, int)
    lab = np.asarray(label, int)
    if sig.shape != lab.shape:
        raise ValueError("signal và label phải cùng độ dài")
    years = len(sig) / phien_moi_nam
    tab = episode_table(sig, lab)
    fa, cens = false_alarms(sig, lab, window)
    delays = [r["do_tre"] for r in tab if r["do_tre"] is not None]
    return {
        "so_dot": len(tab),
        "do_tre_trung_vi": float(np.median(delays)) if delays else np.nan,
        "so_bo_lo": int(sum(r["bo_lo"] for r in tab)),
        "ty_le_bo_lo": float(np.mean([r["bo_lo"] for r in tab])) if tab else np.nan,
        "false_alarm": len(fa),
        "false_alarm_nam": len(fa) / ((len(sig) - window) / phien_moi_nam) if len(sig) > window else np.nan,
        "false_alarm_chua_xac_dinh": len(cens),
        "false_alarm_ke_ca_chua_xac_dinh": len(fa) + len(cens),
        "false_alarm_nam_ke_ca_chua_xac_dinh": (len(fa) + len(cens)) / years,
        "flicker_nam": int(np.abs(np.diff(sig)).sum()) / years,
        "bac": balanced_accuracy(sig, lab),
        "bang_dot": tab,
    }
