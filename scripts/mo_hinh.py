"""Lõi online tầng 1: Gaussian HMM, Student-t HMM và Jump Model (Proposal 5.3).

Quy ước chung
  - Đầu vào là lợi suất log vượt rf tính bằng phần trăm (r = 100 * (ln P_t - ln P_{t-1} - rf_t)), như s1_uoc_luong_dgp.py.
  - Trạng thái 0 = Bull, 1 = Bear. Bear = trạng thái có độ lệch chuẩn cao hơn (Q005 mục 3, thay Proposal 5.3):
    HMM theo sigma ước lượng; Jump Model theo độ lệch chuẩn của r trong từng trạng thái trên cửa sổ huấn luyện.
  - Tín hiệu chỉ dùng dữ liệu đến t: xác suất filtered của HMM; trạng thái cuối của quy hoạch động trên cửa sổ nhìn lại
    của Jump Model (Proposal 5.2, 5.3). Không có hàm làm mịn hay Viterbi nào được dùng cho tín hiệu.

HMM
  - Hợp lý cực đại trực tiếp (Bulla 2011, tr. 460) bằng BFGS. Log-likelihood K = 2 tính bằng tích ma trận 2x2 của đệ quy
    tiến chưa chuẩn hóa (alpha_t = alpha_{t-1} P diag(f_t)), rút gọn theo cây có chuẩn hóa để không tràn số; kết quả bằng
    bộ lọc Hamilton (Hamilton 1989, tr. 367-369; Hamilton 1994, pt. 22.4.5-22.4.8), được kiểm trong test.
  - Khởi động bằng phân phối dừng (Hamilton 1989, tr. 368-369).
  - Student-t: hai trạng thái t chuẩn hóa phương sai 1, một nu chung, nu thuộc (2, 40] (Bulla 2011, tr. 460).
  - Điểm khởi đầu: 1 điểm từ dữ liệu (EM -> Viterbi, Ardia et al. 2019, tr. 8) + điểm ngẫu nhiên; walk-forward thêm tham
    số lần refit trước.

Jump Model (Proposal 5.3)
  - Feature: DD EWM halflife 10, Sortino EWM halflife 20 và 60 (Shu et al. 2024, Table 2),
    EWM đệ quy m_t = (1 - a) m_{t-1} + a x_t với a = 1 - 0,5^(1/h), m_0 = x_0 (tương đương pandas ewm(adjust=False)).
    Mọi chuỗi lợi suất log đầu vào của phần feature đều ở đơn vị thập phân (ví dụ: -0.015 đại diện cho -1.5%),
    vì epsilon = 1e-6 ở mẫu số Sortino (Proposal 5.3) giả định đơn vị này. Phần HMM dùng đơn vị phần trăm như s1_uoc_luong_dgp.py.
  - Ước lượng: Thuật toán 3 của Nystrup et al. (2020, tr. 4): lặp tâm cụm / quy hoạch động, tối đa 10 vòng hoặc mục tiêu
    đổi < 1e-6, 10 khởi đầu bằng k-means++.
  - Online K = 2: lượt tiến của quy hoạch động viết dưới dạng d_t = dL_t + clip(d_{t-1}, -lam, lam), với
    d_t = V_t(0) - V_t(1), dL_t = L_t(0) - L_t(1), suy từ pt. 2a-2b; trạng thái cuối = 1 nếu d_t > 0.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, special

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgp as g  # noqa: E402

NU_LO, NU_HI_T = 2.05, 40.0           # nu < 40 (Bulla 2011, tr. 460)
BULL, BEAR = 0, 1


# ======================================================================================================================
# HMM
# ======================================================================================================================
def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def loglik_k2(logf, P, xi0):
    """Log-likelihood của HMM 2 trạng thái, tính bằng rút gọn cây trên tích ma trận P diag(f_t)."""
    m = logf.max(axis=1)
    if not np.all(np.isfinite(m)):
        return -np.inf
    f = np.exp(logf - m[:, None])
    log_scale = float(m.sum())
    v = np.asarray(xi0, float) * f[0]
    if len(f) == 1:
        return log_scale + math.log(v.sum())
    A = P[None, :, :] * f[1:, None, :]                    # A_t[i, j] = P[i, j] f_t(j)
    while A.shape[0] > 1:
        if A.shape[0] % 2:
            A = np.concatenate([A, np.eye(2)[None]], axis=0)
        A = np.matmul(A[0::2], A[1::2])
        s = A.max(axis=(1, 2))
        if not np.all(s > 0) or not np.all(np.isfinite(s)):
            return -np.inf
        A = A / s[:, None, None]
        log_scale += float(np.log(s).sum())
    tot = float((v @ A[0]).sum())
    return log_scale + math.log(tot) if tot > 0 else -np.inf


@dataclass
class HMM:
    dist: str = "norm"          # "norm" (Gaussian HMM) | "t" (Student-t HMM, nu chung)

    def names(self):
        n = ["c0", "c1", "sigma0", "sigma1"]
        if self.dist == "t":
            n.append("nu")
        return n + ["p11", "p22"]

    def unpack(self, th):
        th = np.asarray(th, float)
        d = {"c": th[0:2].copy(), "sigma": np.exp(th[2:4])}
        i = 4
        if self.dist == "t":
            d["nu"] = float(NU_LO + (NU_HI_T - NU_LO) * special.expit(th[4]))
            i = 5
        else:
            d["nu"] = None
        d["p"] = special.expit(th[i:i + 2])
        d["P"] = g.trans_matrix(d["p"])
        return d

    def pack(self, d):
        th = list(d["c"]) + list(np.log(d["sigma"]))
        if self.dist == "t":
            nu = float(np.clip(d["nu"], NU_LO + 1e-6, NU_HI_T - 1e-6))
            th.append(float(_logit((nu - NU_LO) / (NU_HI_T - NU_LO))))
        th += list(_logit(np.asarray(d["p"], float)))
        return np.array(th, float)

    def logf(self, y, d):
        z = (np.asarray(y, float)[:, None] - d["c"][None, :]) / d["sigma"][None, :]
        lp = g.norm_logpdf(z) if self.dist == "norm" else g.std_t_logpdf(z, d["nu"])
        return lp - np.log(d["sigma"])[None, :]

    def loglik(self, y, d):
        lf = self.logf(y, d)
        if not np.all(np.isfinite(lf)):
            return -np.inf
        return loglik_k2(lf, d["P"], g.stationary(d["P"]))

    def filtered_bear(self, y, d):
        """P(Bear tại t | y_1..y_t) với tham số cố định d (Bear ở chỉ số 1)."""
        _, filt = g.hamilton_filter(self.logf(y, d), d["P"], g.stationary(d["P"]))
        return filt[:, BEAR]


def start_hmm(model: HMM, y):
    """Điểm khởi đầu từ dữ liệu: EM Gaussian -> Viterbi -> trung bình, độ lệch chuẩn, xác suất chuyển trong từng nhóm;
    nu từ phần dư chuẩn hóa (Ardia et al. 2019, tr. 8, chú thích 7)."""
    y = np.asarray(y, float)
    d = g.start_values(g.Spec("ms_gauss"), y)
    d["sigma"] = np.maximum(d["sigma"], 1e-3 * y.std())
    if model.dist == "t":
        s = g.viterbi(g.Spec("ms_gauss").logf(y, d), d["P"], g.stationary(d["P"]))
        z = (y - d["c"][s]) / d["sigma"][s]
        d["nu"] = float(min(g._fit_nu(z), NU_HI_T - 1e-3))
    else:
        d["nu"] = None
    d["p"] = np.clip(d["p"], 0.5, 0.999)
    d["P"] = g.trans_matrix(d["p"])
    return d


def relabel(d):
    """Bear = trạng thái có độ lệch chuẩn sigma cao hơn, đặt ở chỉ số 1 (Q005 mục 3; Bulla 2011, tr. 470).
    Với Student-t HMM, nhiễu t chuẩn hóa phương sai 1 nên sigma cũng là độ lệch chuẩn của trạng thái."""
    if d["sigma"][1] >= d["sigma"][0]:
        return d
    d2 = dict(d)
    d2["c"], d2["sigma"], d2["p"] = d["c"][::-1].copy(), d["sigma"][::-1].copy(), d["p"][::-1].copy()
    d2["P"] = g.trans_matrix(d2["p"])
    return d2


@dataclass
class HMMFit:
    model: HMM
    params: dict
    loglik: float
    converged: bool
    best_start: str                # "du_lieu" | "lan_truoc" | "ngau_nhien"
    n_starts_ok: int
    nu_at_cap: bool = False
    flags: list = field(default_factory=list)
    bfgs_status: int = 0           # mã trạng thái scipy của nghiệm tốt nhất (2 = precision loss); dùng cho tiêu chí Q006
    theta: np.ndarray = None       # tham số không ràng buộc của nghiệm tốt nhất (trước khi xếp lại nhãn)


def fit_hmm(model: HMM, y, n_random=4, seed=0, prev=None, maxiter=2000):
    """ML trên tham số không ràng buộc. Mô phỏng: 1 điểm từ dữ liệu + 4 ngẫu nhiên (Proposal 5.3)."""
    y = np.asarray(y, float)
    T = len(y)
    rng = np.random.default_rng(seed)

    def nll(th):
        try:
            ll = model.loglik(y, model.unpack(th))
        except (FloatingPointError, ValueError, np.linalg.LinAlgError):
            return 1e10
        return -ll / T if np.isfinite(ll) else 1e10

    th_data = model.pack(start_hmm(model, y))
    starts = [("du_lieu", th_data)]
    if prev is not None:
        starts.insert(0, ("lan_truoc", model.pack(prev)))
    starts += [("ngau_nhien", th_data + rng.normal(0.0, 1.0, size=len(th_data))) for _ in range(n_random)]
    best, best_tag, n_ok = None, None, 0
    with np.errstate(all="ignore"):
        for tag, st in starts:
            if nll(st) >= 1e10:
                continue
            r = optimize.minimize(nll, st, method="BFGS", options={"maxiter": maxiter, "gtol": 1e-6})
            if not np.isfinite(r.fun) or r.fun >= 1e10:
                continue
            n_ok += 1
            if best is None or r.fun < best.fun - 1e-9:
                best, best_tag = r, tag
    if best is None:
        raise RuntimeError("HMM: không điểm khởi đầu nào cho likelihood hữu hạn")
    d = relabel(model.unpack(best.x))
    res = HMMFit(model=model, params=d, loglik=-best.fun * T, converged=bool(best.success), best_start=best_tag,
                 n_starts_ok=n_ok, bfgs_status=int(best.status), theta=np.asarray(best.x, float))
    if model.dist == "t":
        res.nu_at_cap = d["nu"] > NU_HI_T - 0.01
        if res.nu_at_cap:
            res.flags.append(f"nu={d['nu']:.3f} chạm cận {NU_HI_T}")
    for i, p in enumerate(d["p"]):
        if p > 1 - 1e-4:
            res.flags.append(f"p{i + 1}{i + 1}={p:.6f} sát 1")
    return res


# ======================================================================================================================
# Jump Model
# ======================================================================================================================
EPS_SORTINO = 1e-6        # Proposal 5.3
HALFLIFE = {"dd": 10, "sortino": (20, 60)}


def ewm(x, halflife):
    """EWM đệ quy, chỉ dùng dữ liệu đến t."""
    x = np.asarray(x, float)
    a = 1.0 - 0.5 ** (1.0 / halflife)
    out = np.empty_like(x)
    m = x[0]
    for t in range(len(x)):
        m = (1.0 - a) * m + a * x[t] if t else x[0]
        out[t] = m
    return out


def jump_features(r_dec):
    """Bộ 3 feature của Proposal 5.3 (Shu et al. 2024, Table 2); trả về mảng T x 3.

    r_dec: lợi suất log vượt rf ở ĐƠN VỊ THẬP PHÂN (ví dụ: -0.015 đại diện cho -1.5%). Không truyền chuỗi phần trăm.
    """
    r = np.asarray(r_dec, float)
    if np.nanmax(np.abs(r)) > 1.0:
        raise ValueError("jump_features nhận lợi suất thập phân; |r| > 1 cho thấy chuỗi đang ở đơn vị phần trăm")
    neg2 = np.where(r < 0, r * r, 0.0)
    dd10 = np.sqrt(ewm(neg2, HALFLIFE["dd"]))
    cols = [dd10]
    for h in HALFLIFE["sortino"]:
        cols.append(ewm(r, h) / (np.sqrt(ewm(neg2, h)) + EPS_SORTINO))
    return np.column_stack(cols)


def zscore_fit(X):
    """Trung bình và độ lệch chuẩn của cửa sổ huấn luyện (Proposal 5.3)."""
    mu, sd = X.mean(axis=0), X.std(axis=0)
    return mu, np.where(sd > 0, sd, 1.0)


def _losses(X, theta):
    """L[t, k] = 0,5 ||x_t - theta_k||^2."""
    diff = X[:, None, :] - theta[None, :, :]
    return 0.5 * np.einsum("tkj,tkj->tk", diff, diff)


def dp_path(L, lam):
    """Quy hoạch động (pt. 2a-3b của Nystrup et al. 2020): chuỗi trạng thái tối thiểu sum L + lam * số lần đổi.
    Dùng trong ƯỚC LƯỢNG (cần truy vết ngược); không dùng cho tín hiệu.
    K = 2 đi qua _dp_path_k2: cùng phép tính, cùng quy tắc hòa (chỉ số nhỏ hơn), kết quả trùng từng bit với bản tổng quát
    (kiểm trong test), nhanh hơn khoảng 13 lần vì dùng số thực Python thay cho mảng numpy 2 x 2 ở mỗi bước."""
    if L.shape[1] == 2:
        return _dp_path_k2(L, lam)
    return _dp_path_generic(L, lam)


def _dp_path_k2(L, lam):
    T = L.shape[0]
    l0, l1 = L[:, 0].tolist(), L[:, 1].tolist()
    back0, back1 = bytearray(T), bytearray(T)
    v0, v1 = l0[0], l1[0]
    for t in range(1, T):
        a, b = v0, v1 + lam                     # đến trạng thái 0: từ 0 hoặc từ 1
        if b < a:
            n0 = b + l0[t]
            back0[t] = 1
        else:
            n0 = a + l0[t]
        a, b = v0 + lam, v1                     # đến trạng thái 1: từ 0 hoặc từ 1
        if b < a:
            n1 = b + l1[t]
            back1[t] = 1
        else:
            n1 = a + l1[t]
        v0, v1 = n0, n1
    s = np.empty(T, dtype=int)
    s[-1] = 1 if v1 < v0 else 0
    for t in range(T - 1, 0, -1):
        s[t - 1] = back1[t] if s[t] else back0[t]
    return s, float(v1 if v1 < v0 else v0)


def _dp_path_generic(L, lam):
    T, K = L.shape
    V = L[0].copy()
    back = np.zeros((T, K), dtype=np.int8)
    jump = lam * (1.0 - np.eye(K))
    for t in range(1, T):
        cand = V[:, None] + jump                 # cand[i, j]: đi từ i sang j
        back[t] = cand.argmin(axis=0)
        V = cand.min(axis=0) + L[t]
    s = np.empty(T, dtype=int)
    s[-1] = int(V.argmin())
    for t in range(T - 1, 0, -1):
        s[t - 1] = back[t, s[t]]
    return s, float(V.min())


def kmeanspp_centers(X, K, rng):
    """k-means++: tâm đầu chọn đều, tâm sau chọn với xác suất tỷ lệ bình phương khoảng cách (Arthur & Vassilvitskii 2007)."""
    idx = [int(rng.integers(len(X)))]
    d2 = ((X - X[idx[0]]) ** 2).sum(axis=1)
    for _ in range(1, K):
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(len(X), 1.0 / len(X))
        idx.append(int(rng.choice(len(X), p=p)))
        d2 = np.minimum(d2, ((X - X[idx[-1]]) ** 2).sum(axis=1))
    return X[idx].copy()


@dataclass
class JumpFit:
    theta: np.ndarray            # 2 x n_feature, theo nhãn đã gán (0 = Bull, 1 = Bear)
    lam: float
    objective: float
    states_train: np.ndarray     # chuỗi trạng thái ước lượng trên cửa sổ huấn luyện (theo nhãn đã gán)
    n_iter: list
    mu: np.ndarray               # tham số z-score của cửa sổ huấn luyện
    sd: np.ndarray
    one_state: bool = False


def fit_jump(X_raw, r, lam, n_init=10, max_iter=10, tol=1e-6, seed=0):
    """Thuật toán 3 (Nystrup et al. 2020, tr. 4) trên feature đã z-score bằng thống kê của chính cửa sổ này.
    r: lợi suất vượt rf cùng cửa sổ (đơn vị nào cũng được), chỉ để gán nhãn: Bear = trạng thái có độ lệch chuẩn của r
    cao hơn trên cửa sổ huấn luyện (Q005 mục 3). Khi chỉ còn một trạng thái, mọi ngày là Bull."""
    mu, sd = zscore_fit(X_raw)
    X = (X_raw - mu) / sd
    rng = np.random.default_rng(seed)
    best = None
    iters = []
    for _ in range(n_init):
        th = kmeanspp_centers(X, 2, rng)
        s = _losses(X, th).argmin(axis=1)          # chuỗi trạng thái ban đầu: gán vào tâm gần nhất
        obj_prev, obj, n_it = np.inf, np.inf, 0
        for n_it in range(1, max_iter + 1):
            if np.all(s == s[0]):
                break                                    # chỉ còn một trạng thái: dừng khởi đầu này
            th = np.vstack([X[s == k].mean(axis=0) for k in range(2)])     # bước theta
            s_new, obj = dp_path(_losses(X, th), lam)                      # bước chuỗi trạng thái
            changed = bool(np.any(s_new != s))
            s = s_new
            if not changed or abs(obj_prev - obj) < tol:
                break
            obj_prev = obj
        iters.append(n_it)
        if np.all(s == s[0]):
            th1 = X.mean(axis=0)
            obj = float(_losses(X, np.vstack([th1, th1]))[:, 0].sum())
            cand = (obj, np.vstack([th1, th1]), s.copy(), True)
        else:
            cand = (obj, th, s.copy(), False)
        if best is None or cand[0] < best[0] - 1e-12:
            best = cand
    obj, th, s, one = best
    # Gán nhãn: Bear = trạng thái có độ lệch chuẩn của r cao hơn trên cửa sổ huấn luyện (Q005 mục 3)
    r = np.asarray(r, float)
    if one:
        s = np.zeros_like(s)
    else:
        sdk = [r[s == k].std() if np.count_nonzero(s == k) > 1 else -np.inf for k in range(2)]
        if sdk[0] > sdk[1]:
            th, s = th[::-1].copy(), 1 - s
    return JumpFit(theta=th, lam=lam, objective=obj, states_train=s, n_iter=iters, mu=mu, sd=sd, one_state=one)


def jump_online(X_raw, fit: JumpFit, window, start=0):
    """Tín hiệu online (Proposal 5.3): với mỗi t >= start, quy hoạch động trên cửa sổ [t - window + 1, t] (hoặc từ 0 nếu
    chưa đủ dài) với theta, z-score cố định; trả về trạng thái cuối (0/1) cho t = start..T-1.
    Tính đồng thời mọi cửa sổ: mỗi bước là một phép toán vector trên tất cả các ngày kết thúc."""
    X = (np.asarray(X_raw, float) - fit.mu) / fit.sd
    L = _losses(X, fit.theta)
    dL = L[:, 0] - L[:, 1]
    T = len(dL)
    ends = np.arange(start, T)
    begins = np.maximum(ends - window + 1, 0)
    D = dL[begins].copy()
    lam = fit.lam
    for step in range(1, window):
        pos = begins + step
        act = pos <= ends
        if not act.any():
            break
        D[act] = dL[pos[act]] + np.clip(D[act], -lam, lam)
    return (D > 0).astype(int)


def jump_full_history(X_raw, fit: JumpFit):
    """Trạng thái cuối của quy hoạch động chạy liên tục từ đầu chuỗi (chỉ để kiểm tra trong test)."""
    X = (np.asarray(X_raw, float) - fit.mu) / fit.sd
    L = _losses(X, fit.theta)
    dL = L[:, 0] - L[:, 1]
    out = np.empty(len(dL), dtype=int)
    d = dL[0]
    out[0] = int(d > 0)
    for t in range(1, len(dL)):
        d = dL[t] + min(max(d, -fit.lam), fit.lam)
        out[t] = int(d > 0)
    return out
