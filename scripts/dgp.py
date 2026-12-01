"""Bộ ước lượng và mô phỏng 4 DGP của Proposal 5.4 (dùng ở bước S1–S3).

Mô hình (lợi suất tính bằng phần trăm, r = 100 * lợi suất log vượt rf):
  - "ms_gauss":  r_t = c_s + sigma_s * e_t, e_t ~ N(0, 1)                  (DGP đối chứng)
  - "carry":     r_t = c_s + phi_s * r_{t-1} + sigma_s * e_t, e_t ~ N(0, 1) (DGP MS-AR(1) Gaussian, Q005 mục 2)
                 hoặc t chuẩn hóa với một nu chung (bản của Proposal 5.4, không hội tụ ở S1)
                 (xấp xỉ hiệu ứng dồn biến động của biên độ giá, Proposal 5.4; Hamilton 1994, pt. 22.4.1)
  - "msgarch":   r_t = mu_s + sigma_{s,t} * e_t,
                 sigma2_{j,t} = a0_j + a1_j (r_{t-1} - mu_j)^2 + b_j sigma2_{j,t-1}
                 (Haas, Mittnik & Paolella 2004, tr. 499, 502), nhiễu chuẩn hoặc t chuẩn hóa.
                 shared_ab=True: phương án dự phòng F1, a1 và b dùng chung (Haas et al. 2004, pt. 18).
  - "garch_t":   GARCH(1,1)-t một regime (DGP null) = msgarch với K = 1.

Nhãn: Bear = regime có độ lệch chuẩn của r cao hơn, xếp ở chỉ số cuối (Q005 mục 3; hàm regime_sd).

Likelihood: bộ lọc Hamilton (Hamilton 1994, pt. 22.4.5-22.4.8). Mật độ của mọi mô hình chỉ phụ thuộc regime hiện tại
và dữ liệu quá khứ, nên không có phụ thuộc đường đi.

Lưu ý leakage: module này chỉ ước lượng tham số DGP trên dữ liệu được truyền vào. Script gọi nó phải chỉ truyền đoạn
2006–2015 (Proposal 5.4). Hàm làm mịn (forward-backward, Viterbi) chỉ dùng để tạo điểm khởi đầu ước lượng,
không bao giờ dùng để tạo tín hiệu.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, signal, special

NU_LO, NU_HI = 2.05, 200.0
EPS_BIEN = 1e-4          # dung sai "chạm biên" cho xác suất chuyển, b, rho(M)
EPS_A1 = 1e-6            # a0, a1 nhỏ hơn mức này coi là chạm biên dưới (phần trăm^2)
GRAD_TOL = 0.01          # Q006: |gradient| lớn nhất của log-likelihood tổng để coi là hội tụ khi BFGS dừng vì precision loss


# ----------------------------------------------------------------------------------------------------------------------
# Phân phối
# ----------------------------------------------------------------------------------------------------------------------
def norm_logpdf(z):
    return -0.5 * math.log(2.0 * math.pi) - 0.5 * z * z


def std_t_logpdf(z, nu):
    """Student-t chuẩn hóa phương sai 1 (Ardia et al. 2019, tr. 6)."""
    return (special.gammaln((nu + 1.0) / 2.0) - special.gammaln(nu / 2.0)
            - 0.5 * np.log((nu - 2.0) * np.pi) - (nu + 1.0) / 2.0 * np.log1p(z * z / (nu - 2.0)))


def draw_innov(rng, n, dist, nu=None):
    if dist == "norm":
        return rng.standard_normal(n)
    return rng.standard_t(nu, n) * math.sqrt((nu - 2.0) / nu)


def kurt_innov(dist, nu=None):
    """E[e^4] của nhiễu chuẩn hóa; vô hạn nếu nu <= 4."""
    if dist == "norm":
        return 3.0
    return 3.0 * (nu - 2.0) / (nu - 4.0) if nu > 4.0 else math.inf


# ----------------------------------------------------------------------------------------------------------------------
# Chuỗi Markov và bộ lọc Hamilton
# ----------------------------------------------------------------------------------------------------------------------
def stationary(P):
    K = P.shape[0]
    if K == 1:
        return np.ones(1)
    A = np.vstack([P.T - np.eye(K), np.ones(K)])
    b = np.zeros(K + 1)
    b[-1] = 1.0
    pi = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.clip(pi, 0.0, 1.0) / np.clip(pi, 0.0, 1.0).sum()


def hamilton_filter(logf, P, xi0):
    """Trả về (log-likelihood, xác suất filtered T x K).

    logf[t, k] = log f(y_t | s_t = k, dữ liệu đến t-1). P[i, j] = P(s_t = j | s_{t-1} = i).
    xi0 = P(s_1 = k | không có dữ liệu). Pt. 22.4.5-22.4.8 của Hamilton (1994), viết theo log để ổn định số.
    """
    T, K = logf.shape
    filt = np.empty((T, K))
    pred = np.asarray(xi0, dtype=float).copy()
    ll = 0.0
    for t in range(T):
        row = logf[t]
        m = row.max()
        if not np.isfinite(m):
            return -np.inf, filt
        joint = pred * np.exp(row - m)
        c = joint.sum()
        if not (c > 0.0) or not np.isfinite(c):
            return -np.inf, filt
        ll += math.log(c) + m
        filt[t] = joint / c
        pred = filt[t] @ P
    return ll, filt


def forward_backward(logf, P, xi0):
    """Xác suất smoothed, chỉ dùng cho EM tạo điểm khởi đầu ước lượng."""
    T, K = logf.shape
    ll, filt = hamilton_filter(logf, P, xi0)
    smooth = np.empty((T, K))
    smooth[-1] = filt[-1]
    xi_joint = np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        pred = filt[t] @ P
        ratio = np.where(pred > 0, smooth[t + 1] / np.where(pred > 0, pred, 1.0), 0.0)
        smooth[t] = filt[t] * (P @ ratio)
        xi_joint += (filt[t][:, None] * P) * ratio[None, :]
    return ll, smooth, xi_joint


def viterbi(logf, P, xi0):
    """Giải mã trạng thái toàn chuỗi, chỉ dùng để tạo điểm khởi đầu (Ardia et al. 2019, tr. 8, chú thích 7)."""
    T, K = logf.shape
    logP = np.log(np.clip(P, 1e-300, None))
    delta = np.log(np.clip(xi0, 1e-300, None)) + logf[0]
    back = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        cand = delta[:, None] + logP
        back[t] = cand.argmax(axis=0)
        delta = cand.max(axis=0) + logf[t]
    s = np.empty(T, dtype=int)
    s[-1] = int(delta.argmax())
    for t in range(T - 1, 0, -1):
        s[t - 1] = back[t, s[t]]
    return s


# ----------------------------------------------------------------------------------------------------------------------
# Ma trận M, Q của Haas et al. (2004)
# ----------------------------------------------------------------------------------------------------------------------
def _block(mats, K):
    """Xếp khối theo pt. (10): khối (hàng r, cột c) = mats[c][r]."""
    return np.block([[mats[c][r] for c in range(K)] for r in range(K)])


def haas_M(P, a1, b):
    """Pt. (9)-(10), tr. 500: M_ji = p_ji (diag(b) + a1 e_i')."""
    K = len(a1)
    a1 = np.asarray(a1, float).reshape(K, 1)
    B = np.diag(b)
    mats = [[None] * K for _ in range(K)]
    for j in range(K):
        for i in range(K):
            e_i = np.zeros((1, K))
            e_i[0, i] = 1.0
            mats[j][i] = P[j, i] * (B + a1 @ e_i)
    return _block(mats, K)


def haas_Q(P, a1, b, kappa):
    """Pt. (14), tr. 501; hệ số 3 = E[e^4] của nhiễu chuẩn, thay bằng kappa = E[e^4] của nhiễu dùng
    (Haas et al. 2004, tr. 500: kết quả mở rộng trực tiếp cho phân phối khác)."""
    K = len(a1)
    a1c = np.asarray(a1, float).reshape(K, 1)
    B = np.diag(b)
    mats = [[None] * K for _ in range(K)]
    for j in range(K):
        for i in range(K):
            e_i = np.zeros((1, K))
            e_i[0, i] = 1.0
            vdiag = np.diag(e_i.ravel()).reshape(1, K * K, order="F")
            A = a1c @ e_i
            mats[j][i] = P[j, i] * (kappa * np.kron(a1c, a1c) @ vdiag + np.kron(A, B) + np.kron(B, A) + np.kron(B, B))
    return _block(mats, K)


def spectral_radius(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def haas_uncond_regime_var(P, a0, a1, b):
    """Pt. (12), tr. 501: E(sigma2_t) theo từng regime, xác định khi rho(M) < 1. Dùng làm phương sai ban đầu."""
    K = len(a0)
    M = haas_M(P, a1, b)
    pi = stationary(P)
    rhs = np.kron(pi, np.asarray(a0, float))
    v = np.linalg.solve(np.eye(K * K) - M, rhs)
    return np.hstack([np.eye(K)] * K) @ v


def haas_uncond_var(P, a0, a1, b):
    """Pt. (13), tr. 501: E(eps^2) khi trung bình bằng 0."""
    K = len(a0)
    M = haas_M(P, a1, b)
    pi = stationary(P)
    v = np.linalg.solve(np.eye(K * K) - M, np.kron(pi, np.asarray(a0, float)))
    return float(P.reshape(-1, order="F") @ v)


# ----------------------------------------------------------------------------------------------------------------------
# Biến đổi tham số
# ----------------------------------------------------------------------------------------------------------------------
def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def _expit(x):
    return special.expit(x)


def _nu_to(nu):
    return _logit((nu - NU_LO) / (NU_HI - NU_LO))


def _nu_from(x):
    return NU_LO + (NU_HI - NU_LO) * _expit(x)


def trans_matrix(p_stay):
    K = len(p_stay)
    if K == 1:
        return np.ones((1, 1))
    if K != 2:
        raise ValueError("Chỉ hỗ trợ K = 1 hoặc 2")
    p11, p22 = p_stay
    return np.array([[p11, 1 - p11], [1 - p22, p22]])


# ----------------------------------------------------------------------------------------------------------------------
# Đặc tả mô hình
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Spec:
    kind: str                 # "ms_gauss" | "carry" | "msgarch"
    K: int = 2
    dist: str = "norm"        # "norm" | "t"
    shared_ab: bool = False   # F1 cho msgarch

    @property
    def name(self):
        if self.kind == "msgarch" and self.K == 1:
            return f"garch_{self.dist}"
        tag = "_F1" if self.shared_ab else ""
        return f"{self.kind}{tag}_{self.dist}" if self.kind == "msgarch" else self.kind

    # --- danh sách tham số tự nhiên ---
    def natural_names(self):
        K = self.K
        n = []
        if self.kind in ("ms_gauss", "carry"):
            n += [f"c{k}" for k in range(K)]
            if self.kind == "carry":
                n += [f"phi{k}" for k in range(K)]
            n += [f"sigma{k}" for k in range(K)]
        else:
            n += [f"mu{k}" for k in range(K)] + [f"a0_{k}" for k in range(K)]
            if self.shared_ab:
                n += ["a1", "b"]
            else:
                n += [f"a1_{k}" for k in range(K)] + [f"b{k}" for k in range(K)]
        if self.dist == "t":
            n += ["nu"]
        if K == 2:
            n += ["p11", "p22"]
        return n

    def n_params(self):
        return len(self.natural_names())

    # --- theta (không ràng buộc) <-> tham số tự nhiên (dict) ---
    def unpack(self, theta):
        K = self.K
        th = list(theta)
        d = {}

        def take(n):
            out = np.array(th[:n], float)
            del th[:n]
            return out

        if self.kind in ("ms_gauss", "carry"):
            d["c"] = take(K)
            d["phi"] = np.tanh(take(K)) if self.kind == "carry" else np.zeros(K)
            d["sigma"] = np.exp(take(K))
        else:
            d["mu"] = take(K)
            d["a0"] = np.exp(take(K))
            if self.shared_ab:
                d["a1"] = np.repeat(np.exp(take(1)), K)
                d["b"] = np.repeat(_expit(take(1)), K)
            else:
                d["a1"] = np.exp(take(K))
                d["b"] = _expit(take(K))
        d["nu"] = float(_nu_from(take(1)[0])) if self.dist == "t" else None
        d["p"] = _expit(take(2)) if K == 2 else np.ones(1)
        d["P"] = trans_matrix(d["p"])
        return d

    def pack(self, d):
        K = self.K
        th = []
        if self.kind in ("ms_gauss", "carry"):
            th += list(d["c"])
            if self.kind == "carry":
                th += list(np.arctanh(np.clip(d["phi"], -0.999, 0.999)))
            th += list(np.log(d["sigma"]))
        else:
            th += list(d["mu"]) + list(np.log(d["a0"]))
            if self.shared_ab:
                th += [math.log(float(np.mean(d["a1"]))), float(_logit(np.mean(d["b"])))]
            else:
                th += list(np.log(np.maximum(d["a1"], 1e-10))) + list(_logit(d["b"]))
        if self.dist == "t":
            th += [float(_nu_to(np.clip(d["nu"], NU_LO + 1e-6, NU_HI - 1e-6)))]
        if K == 2:
            th += list(_logit(d["p"]))
        return np.array(th, float)

    def natural_vector(self, d):
        K = self.K
        v = []
        if self.kind in ("ms_gauss", "carry"):
            v += list(d["c"])
            if self.kind == "carry":
                v += list(d["phi"])
            v += list(d["sigma"])
        else:
            v += list(d["mu"]) + list(d["a0"])
            v += [d["a1"][0], d["b"][0]] if self.shared_ab else list(d["a1"]) + list(d["b"])
        if self.dist == "t":
            v += [d["nu"]]
        if K == 2:
            v += list(d["p"])
        return np.array(v, float)

    # --- mật độ có điều kiện ---
    def _dist_logpdf(self, z, nu):
        return norm_logpdf(z) if self.dist == "norm" else std_t_logpdf(z, nu)

    def logf(self, y, d):
        """Trả về logf (T_hieu_dung x K). Với carry, quan sát đầu chỉ làm biến trễ (likelihood có điều kiện)."""
        K = self.K
        y = np.asarray(y, float)
        if self.kind == "ms_gauss":
            z = (y[:, None] - d["c"][None, :]) / d["sigma"][None, :]
            return norm_logpdf(z) - np.log(d["sigma"])[None, :]
        if self.kind == "carry":
            yl, yc = y[:-1], y[1:]
            z = (yc[:, None] - d["c"][None, :] - d["phi"][None, :] * yl[:, None]) / d["sigma"][None, :]
            return self._dist_logpdf(z, d["nu"]) - np.log(d["sigma"])[None, :]
        # msgarch
        s2 = self.cond_var(y, d)
        if s2 is None:
            return None
        e = y[:, None] - d["mu"][None, :]
        z = e / np.sqrt(s2)
        return self._dist_logpdf(z, d["nu"]) - 0.5 * np.log(s2)

    def rho_M(self, d):
        return spectral_radius(haas_M(d["P"], d["a1"], d["b"]))

    def init_var(self, d):
        return haas_uncond_regime_var(d["P"], d["a0"], d["a1"], d["b"])

    def cond_var(self, y, d):
        """Phương sai có điều kiện song song của từng regime (Haas et al. 2004, tr. 502)."""
        if self.rho_M(d) >= 1.0 or np.any(d["b"] >= 1.0):
            return None
        s0 = self.init_var(d)
        if np.any(~np.isfinite(s0)) or np.any(s0 <= 0):
            return None
        T, K = len(y), self.K
        s2 = np.empty((T, K))
        for k in range(K):
            e2 = (y - d["mu"][k]) ** 2
            u = d["a0"][k] + d["a1"][k] * e2[:-1]
            s2[0, k] = s0[k]
            if T > 1:
                out, _ = signal.lfilter([1.0], [1.0, -d["b"][k]], u, zi=[d["b"][k] * s0[k]])
                s2[1:, k] = out
        return s2

    def xi0(self, d):
        return stationary(d["P"])

    def loglik(self, y, d):
        lf = self.logf(y, d)
        if lf is None or not np.all(np.isfinite(lf)):
            return -np.inf
        ll, _ = hamilton_filter(lf, d["P"], self.xi0(d))
        return ll

    def n_obs(self, y):
        return len(y) - 1 if self.kind == "carry" else len(y)

    def uncond_means(self, d):
        if self.kind in ("ms_gauss", "carry"):
            return d["c"] / (1.0 - d["phi"])
        return d["mu"].copy()

    # --- mô phỏng ---
    def simulate(self, d, n, rng, burn=250):
        """Sinh n phiên sau burn phiên burn-in (Proposal 5.4). Trạng thái đầu từ phân phối dừng.
        Trả về (r tính bằng phần trăm, trạng thái 0..K-1 theo nhãn của d)."""
        K, N = self.K, n + burn
        P = d["P"]
        s = np.empty(N, dtype=int)
        s[0] = rng.choice(K, p=self.xi0(d))
        u = rng.random(N)
        cum = np.cumsum(P, axis=1)
        for t in range(1, N):
            s[t] = int(np.searchsorted(cum[s[t - 1]], u[t], side="right"))
            s[t] = min(s[t], K - 1)
        e = draw_innov(rng, N, self.dist, d["nu"])
        y = np.empty(N)
        if self.kind == "ms_gauss":
            y = d["c"][s] + d["sigma"][s] * e
        elif self.kind == "carry":
            prev = self.uncond_means(d)[s[0]]
            for t in range(N):
                y[t] = d["c"][s[t]] + d["phi"][s[t]] * prev + d["sigma"][s[t]] * e[t]
                prev = y[t]
        else:
            if self.rho_M(d) >= 1.0:
                raise ValueError("rho(M) >= 1: quá trình không dừng hiệp phương sai (Haas et al. 2004, tr. 500)")
            sig2 = self.init_var(d).astype(float)
            prev = None
            for t in range(N):
                if prev is not None:
                    sig2 = d["a0"] + d["a1"] * (prev - d["mu"]) ** 2 + d["b"] * sig2
                k = s[t]
                y[t] = d["mu"][k] + math.sqrt(sig2[k]) * e[t]
                prev = y[t]
        return y[burn:], s[burn:]


# ----------------------------------------------------------------------------------------------------------------------
# Điểm khởi đầu (Ardia et al. 2019, tr. 8, chú thích 7)
# ----------------------------------------------------------------------------------------------------------------------
def em_ms_gauss(y, K=2, n_iter=500, tol=1e-8):
    """EM cho mô hình chuyển trạng thái tĩnh (phương sai không đổi trong regime)."""
    y = np.asarray(y, float)
    if K == 1:
        return {"c": np.array([y.mean()]), "sigma": np.array([y.std()]), "phi": np.zeros(1),
                "p": np.ones(1), "P": np.ones((1, 1)), "nu": None}
    q = np.abs(y - y.mean()) <= np.median(np.abs(y - y.mean()))
    c = np.array([y[q].mean(), y[~q].mean()])
    sig = np.array([y[q].std(), y[~q].std()])
    P = np.array([[0.95, 0.05], [0.05, 0.95]])
    spec = Spec("ms_gauss", K=2)
    prev = -np.inf
    for _ in range(n_iter):
        d = {"c": c, "sigma": sig, "phi": np.zeros(2), "P": P, "p": np.diag(P), "nu": None}
        lf = spec.logf(y, d)
        ll, sm, xij = forward_backward(lf, P, stationary(P))
        w = sm.sum(axis=0)
        c = (sm * y[:, None]).sum(axis=0) / w
        sig = np.sqrt((sm * (y[:, None] - c[None, :]) ** 2).sum(axis=0) / w)
        sig = np.maximum(sig, 1e-3 * y.std())
        P = xij / xij.sum(axis=1, keepdims=True)
        if ll - prev < tol:
            break
        prev = ll
    d = {"c": c, "sigma": sig, "phi": np.zeros(2), "P": P, "p": np.diag(P).copy(), "nu": None}
    return d


def _fit_nu(z):
    """ML cho nu của t chuẩn hóa trên phần dư đã chuẩn hóa."""
    z = np.asarray(z, float)
    z = z / z.std()
    res = optimize.minimize_scalar(lambda nu: -np.sum(std_t_logpdf(z, nu)), bounds=(NU_LO + 0.01, 60.0),
                                   method="bounded")
    return float(res.x)


def _garch_qml(x, mu):
    """QML GARCH(1,1) nhiễu chuẩn trên các quan sát đã ghép của một regime (bước 3 của Ardia, chú thích 7)."""
    e2 = (np.asarray(x, float) - mu) ** 2
    v = e2.mean()

    def nll(th):
        a0, a1, b = math.exp(th[0]), math.exp(th[1]), _expit(th[2])
        if a1 + b >= 0.999:
            return 1e10
        s0 = a0 / (1 - a1 - b)
        out, _ = signal.lfilter([1.0], [1.0, -b], a0 + a1 * e2[:-1], zi=[b * s0])
        s2 = np.concatenate([[s0], out])
        return 0.5 * np.sum(np.log(s2) + e2 / s2)

    th0 = np.array([math.log(0.1 * v), math.log(0.08), float(_logit(0.85))])
    r = optimize.minimize(nll, th0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
    return math.exp(r.x[0]), math.exp(r.x[1]), float(_expit(r.x[2]))


def start_values(spec: Spec, y):
    """Điểm khởi đầu dựa trên dữ liệu: EM -> Viterbi -> ước lượng trong từng regime -> tham số hình dạng."""
    y = np.asarray(y, float)
    K = spec.K
    em = em_ms_gauss(y, K)
    if K == 2:
        s = viterbi(Spec("ms_gauss").logf(y, em), em["P"], stationary(em["P"]))
        cnt = np.ones((2, 2))
        for a, b_ in zip(s[:-1], s[1:]):
            cnt[a, b_] += 1
        P = cnt / cnt.sum(axis=1, keepdims=True)
        p = np.diag(P).copy()
    else:
        s = np.zeros(len(y), dtype=int)
        p = np.ones(1)
    d = {"P": trans_matrix(p), "p": p, "nu": None}
    if spec.kind == "ms_gauss":
        d.update(c=np.array([y[s == k].mean() for k in range(K)]),
                 sigma=np.array([y[s == k].std() for k in range(K)]), phi=np.zeros(K))
        return d
    if spec.kind == "carry":
        c, phi, sig, res_all = np.zeros(K), np.zeros(K), np.zeros(K), []
        yl, yc, sc = y[:-1], y[1:], s[1:]
        for k in range(K):
            m = sc == k
            X = np.column_stack([np.ones(m.sum()), yl[m]])
            beta, *_ = np.linalg.lstsq(X, yc[m], rcond=None)
            res = yc[m] - X @ beta
            c[k], phi[k], sig[k] = beta[0], np.clip(beta[1], -0.9, 0.9), res.std()
            res_all.append(res / res.std())
        d.update(c=c, phi=phi, sigma=sig)
        if spec.dist == "t":
            d["nu"] = _fit_nu(np.concatenate(res_all))
        return d
    # msgarch
    mu, a0, a1, b, zs = np.zeros(K), np.zeros(K), np.zeros(K), np.zeros(K), []
    for k in range(K):
        xk = y[s == k]
        mu[k] = xk.mean()
        a0[k], a1[k], b[k] = _garch_qml(xk, mu[k])
        zs.append((xk - mu[k]) / xk.std())
    if spec.shared_ab:
        a1[:] = a1.mean()
        b[:] = b.mean()
    d.update(mu=mu, a0=a0, a1=a1, b=b)
    if spec.dist == "t":
        d["nu"] = _fit_nu(np.concatenate(zs))
    # đưa về miền rho(M) < 1 nếu cần
    for _ in range(60):
        if spectral_radius(haas_M(d["P"], d["a1"], d["b"])) < 0.995:
            break
        d["a1"] = d["a1"] * 0.9
        d["b"] = d["b"] * 0.98
    return d


# ----------------------------------------------------------------------------------------------------------------------
# Ước lượng
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class FitResult:
    spec: Spec
    params: dict
    loglik: float
    n_obs: int
    k: int
    converged: bool
    message: str
    theta: np.ndarray
    se: dict = field(default_factory=dict)
    hessian_pd: bool = False
    n_starts_ok: int = 0
    flags: list = field(default_factory=list)
    grad_max: float = float("nan")     # max |d loglik / d theta| tại nghiệm (log-likelihood tổng)
    bfgs_success: bool = False

    @property
    def bic(self):
        return -2 * self.loglik + self.k * math.log(self.n_obs)

    @property
    def aic(self):
        return -2 * self.loglik + 2 * self.k


def _central_grad(f, x, h=1e-5):
    g = np.empty(len(x))
    for i in range(len(x)):
        e = np.zeros(len(x))
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def converged_rule(bfgs_success: bool, bfgs_status: int, grad_max: float, hessian_pd: bool) -> bool:
    """Q006: hội tụ khi BFGS báo thành công; hoặc BFGS dừng vì precision loss (status 2) mà gradient của log-likelihood
    tổng gần 0 (max |g_i| <= GRAD_TOL) và Hessian của -log-likelihood xác định dương (Hamilton 1994, tr. 137)."""
    if bfgs_success:
        return True
    return bfgs_status == 2 and np.isfinite(grad_max) and grad_max <= GRAD_TOL and bool(hessian_pd)


def _numeric_hessian(f, x, h=1e-4):
    n = len(x)
    H = np.empty((n, n))
    hs = h * np.maximum(1.0, np.abs(x))
    f0 = f(x)
    for i in range(n):
        for j in range(i, n):
            ei = np.zeros(n)
            ej = np.zeros(n)
            ei[i] = hs[i]
            ej[j] = hs[j]
            if i == j:
                v = (f(x + ei) - 2 * f0 + f(x - ei)) / hs[i] ** 2
            else:
                v = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * hs[i] * hs[j])
            H[i, j] = H[j, i] = v
    return H


N_SD_BEAR = 100_000      # số phiên mô phỏng để đo độ lệch chuẩn theo regime của MS-GARCH
SEED_SD_BEAR = 20061231


def regime_sd(spec: Spec, d):
    """Độ lệch chuẩn của r trong từng regime, dùng để gán nhãn Bear (Q005 mục 3).
    MS Gaussian, MS-AR(1): sigma_k (độ lệch chuẩn có điều kiện, Bulla 2011, tr. 470).
    MS-GARCH: phương sai có điều kiện phụ thuộc đường đi nên không có sigma_k cố định; dùng độ lệch chuẩn thực nghiệm của r
    trong từng regime trên N_SD_BEAR phiên mô phỏng với seed cố định. Nếu không mô phỏng được (rho(M) >= 1) thì dùng
    a0 / (1 - a1 - b) của từng regime (vô cùng khi a1 + b >= 1)."""
    if spec.kind in ("ms_gauss", "carry"):
        return np.asarray(d["sigma"], float)
    try:
        with np.errstate(all="ignore"):
            y, s = spec.simulate(d, N_SD_BEAR, np.random.default_rng(SEED_SD_BEAR), burn=250)
        sd = np.array([y[s == k].std() if np.count_nonzero(s == k) > 1 else -np.inf for k in range(spec.K)])
        if np.all(np.isfinite(sd) | (sd == -np.inf)):
            return sd
    except (ValueError, FloatingPointError, OverflowError):
        pass
    a0, a1, b = (np.asarray(d[k], float) for k in ("a0", "a1", "b"))
    pers = a1 + b
    return np.where(pers < 1, np.sqrt(np.abs(a0) / np.maximum(1 - pers, 1e-12)), np.inf)


def bear_is_first(spec: Spec, d) -> bool:
    """True khi regime 0 có độ lệch chuẩn cao hơn, tức cần đảo để Bear nằm ở chỉ số cuối."""
    if spec.K == 1:
        return False
    sd = regime_sd(spec, d)
    return bool(sd[0] > sd[1])


def relabel_bear_last(spec: Spec, d):
    """Bear = regime có độ lệch chuẩn của r cao hơn (Q005 mục 3); xếp Bear ở chỉ số cuối (1)."""
    if not bear_is_first(spec, d):
        return d
    d2 = dict(d)
    for key in ("c", "phi", "sigma", "mu", "a0", "a1", "b"):
        if key in d2 and d2[key] is not None:
            d2[key] = np.asarray(d2[key])[::-1].copy()
    d2["p"] = np.asarray(d["p"])[::-1].copy()
    d2["P"] = trans_matrix(d2["p"])
    return d2


def fit(spec: Spec, y, n_random=20, seed=20061231, maxiter=3000):
    """ML bằng BFGS trên tham số không ràng buộc; 1 điểm khởi đầu từ dữ liệu + n_random điểm ngẫu nhiên
    Giữ lời giải có log-likelihood lớn nhất."""
    y = np.asarray(y, float)
    T = spec.n_obs(y)
    rng = np.random.default_rng(seed)

    def nll(theta):
        try:
            d = spec.unpack(theta)
            ll = spec.loglik(y, d)
        except (FloatingPointError, ValueError, np.linalg.LinAlgError):
            return 1e10
        return -ll / T if np.isfinite(ll) else 1e10

    th0 = spec.pack(start_values(spec, y))
    starts = [th0] + [th0 + rng.normal(0.0, 1.0, size=len(th0)) for _ in range(n_random)]
    best, n_ok = None, 0
    with np.errstate(all="ignore"):
        for st in starts:
            if nll(st) >= 1e10:
                continue
            r = optimize.minimize(nll, st, method="BFGS", options={"maxiter": maxiter, "gtol": 1e-6})
            if not np.isfinite(r.fun) or r.fun >= 1e10:
                continue
            n_ok += 1
            if best is None or r.fun < best.fun - 1e-10:
                best = r
    if best is None:
        raise RuntimeError(f"{spec.name}: không điểm khởi đầu nào cho likelihood hữu hạn")
    d = spec.unpack(best.x)
    ll = spec.loglik(y, d)
    # Hessian của -log-likelihood theo theta, sai số chuẩn theo phương pháp delta
    with np.errstate(all="ignore"):
        H = _numeric_hessian(lambda th: nll(th) * T, best.x)
    se = {}
    pd_ok = False
    try:
        ev = np.linalg.eigvalsh(H)
        pd_ok = bool(np.all(ev > 0))
        if pd_ok:
            cov = np.linalg.inv(H)
            J = _jacobian_natural(spec, best.x)
            cov_nat = J @ cov @ J.T
            se = dict(zip(spec.natural_names(), np.sqrt(np.clip(np.diag(cov_nat), 0, None))))
    except np.linalg.LinAlgError:
        pd_ok = False
    with np.errstate(all="ignore"):
        grad_max = float(np.max(np.abs(_central_grad(lambda th: nll(th) * T, best.x))))
    swap = bear_is_first(spec, d)
    res = FitResult(spec=spec, params=relabel_bear_last(spec, d), loglik=ll, n_obs=T, k=spec.n_params(),
                    converged=converged_rule(bool(best.success), int(best.status), grad_max, pd_ok),
                    message=str(best.message), theta=best.x, se=se, hessian_pd=pd_ok, n_starts_ok=n_ok,
                    grad_max=grad_max, bfgs_success=bool(best.success))
    if se and swap:
        res.se = _relabel_se(spec, se)
    res.flags = boundary_flags(spec, res.params)
    return res


def _relabel_se(spec, se):
    out = {}
    for k, v in se.items():
        if k.endswith("0") and k[:-1] + "1" in se:
            out[k[:-1] + "1"] = v
        elif k.endswith("1") and k[:-1] + "0" in se and k not in ("p11",):
            out[k[:-1] + "0"] = v
        elif k == "p11":
            out["p22"] = v
        elif k == "p22":
            out["p11"] = v
        else:
            out[k] = v
    return out


def _jacobian_natural(spec, theta, h=1e-6):
    f0 = spec.natural_vector(spec.unpack(theta))
    J = np.empty((len(f0), len(theta)))
    for i in range(len(theta)):
        e = np.zeros(len(theta))
        e[i] = h
        J[:, i] = (spec.natural_vector(spec.unpack(theta + e)) - spec.natural_vector(spec.unpack(theta - e))) / (2 * h)
    return J


def boundary_flags(spec: Spec, d):
    """Tham số chạm biên (để xét chuyển sang phương án dự phòng F1 của Proposal 5.4). Dung sai ghi ở đầu module."""
    fl = []
    if spec.K == 2:
        for i, p in enumerate(d["p"]):
            if p > 1 - EPS_BIEN or p < EPS_BIEN:
                fl.append(f"p{i + 1}{i + 1}={p:.6f} sát biên")
    if spec.dist == "t" and (d["nu"] > NU_HI * 0.99 or d["nu"] < NU_LO * 1.01):
        fl.append(f"nu={d['nu']:.3f} sát biên ({NU_LO}, {NU_HI})")
    if spec.kind == "carry":
        for k, ph in enumerate(d["phi"]):
            if abs(ph) > 0.99:
                fl.append(f"phi{k}={ph:.4f} sát biên")
    if spec.kind == "msgarch":
        for k in range(spec.K):
            if d["b"][k] > 1 - EPS_BIEN:
                fl.append(f"b{k}={d['b'][k]:.6f} sát 1")
            if d["a1"][k] < EPS_A1:
                fl.append(f"a1_{k}={d['a1'][k]:.2e} sát 0")
            if d["a0"][k] < EPS_A1:
                fl.append(f"a0_{k}={d['a0'][k]:.2e} sát 0")
        rm = spec.rho_M(d)
        if rm > 1 - EPS_BIEN:
            fl.append(f"rho(M)={rm:.6f} sát 1")
    return fl


def diagnostics(res: FitResult):
    spec, d = res.spec, res.params
    out = {"model": spec.name, "loglik": res.loglik, "n_obs": res.n_obs, "k": res.k, "BIC": res.bic, "AIC": res.aic,
           "converged": res.converged, "bfgs_success": res.bfgs_success, "grad_max": res.grad_max,
           "message": res.message, "hessian_pd": res.hessian_pd,
           "n_starts_ok": res.n_starts_ok, "flags": res.flags,
           "params": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()},
           "se": {k: float(v) for k, v in res.se.items()}}
    if spec.K == 2:
        pi = stationary(d["P"])
        out["stationary_prob"] = pi.tolist()
        out["delta"] = float(d["p"][0] + d["p"][1] - 1)
        out["duration"] = (1.0 / (1.0 - d["p"])).tolist()
    out["uncond_mean"] = spec.uncond_means(d).tolist()
    if spec.kind == "msgarch":
        out["rho_M"] = spec.rho_M(d)
        kap = kurt_innov(spec.dist, d["nu"])
        out["rho_Q"] = spectral_radius(haas_Q(d["P"], d["a1"], d["b"], kap)) if np.isfinite(kap) else math.inf
        out["a1_plus_b"] = (d["a1"] + d["b"]).tolist()
        out["init_var"] = spec.init_var(d).tolist()
        out["uncond_var_mean0"] = haas_uncond_var(d["P"], d["a0"], d["a1"], d["b"])
    return out


def needs_fallback(res: FitResult):
    """Điều kiện chuyển sang phương án dự phòng F1 (Proposal 5.4): không hội tụ (theo Q006), Hessian không xác định
    dương, hoặc tham số chạm biên."""
    reasons = []
    if not res.converged:
        reasons.append("không hội tụ: " + res.message)
    if not res.hessian_pd:
        reasons.append("Hessian không xác định dương")
    reasons += res.flags
    return reasons
