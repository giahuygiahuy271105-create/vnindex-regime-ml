"""Kiểm tra module scripts/dgp.py. Chạy: python -m pytest tests/test_dgp.py -q   (từ thư mục gốc repo)

1. Bộ lọc Hamilton cho log-likelihood đúng bằng cách cộng trên mọi đường trạng thái (T nhỏ).
2. MS Gaussian khớp hmmlearn (nếu môi trường có hmmlearn; nếu không, bỏ qua).
3. rho(M) và phương sai ban đầu khớp công thức đóng của Haas et al. (2004) ở các trường hợp kiểm được bằng tay.
4. Mô phỏng rồi ước lượng lại trên chuỗi dài phục hồi được tham số (đánh dấu "cham", chạy khi đặt DGP_CHAM=1).
"""
import itertools
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
import dgp as g  # noqa: E402


def brute_loglik(spec, y, d):
    lf = spec.logf(y, d)
    T, K = lf.shape
    P, xi0 = d["P"], spec.xi0(d)
    tot = 0.0
    for path in itertools.product(range(K), repeat=T):
        lp = math.log(xi0[path[0]]) + lf[0, path[0]]
        for t in range(1, T):
            lp += math.log(P[path[t - 1], path[t]]) + lf[t, path[t]]
        tot += math.exp(lp)
    return math.log(tot)


def _params(kind):
    P = g.trans_matrix(np.array([0.9, 0.8]))
    if kind == "ms_gauss":
        return g.Spec("ms_gauss"), {"c": np.array([0.1, -0.3]), "sigma": np.array([0.8, 1.6]), "phi": np.zeros(2),
                                    "p": np.array([0.9, 0.8]), "P": P, "nu": None}
    if kind == "carry":
        return g.Spec("carry", dist="t"), {"c": np.array([0.1, -0.3]), "phi": np.array([0.05, 0.2]),
                                           "sigma": np.array([0.8, 1.6]), "nu": 6.0, "p": np.array([0.9, 0.8]), "P": P}
    if kind in ("msgarch_norm", "msgarch_t"):
        dist = kind.split("_")[1]
        return g.Spec("msgarch", dist=dist), {"mu": np.array([0.08, -0.2]), "a0": np.array([0.05, 0.3]),
                                              "a1": np.array([0.05, 0.25]), "b": np.array([0.9, 0.8]),
                                              "nu": 7.0 if dist == "t" else None, "p": np.array([0.9, 0.8]), "P": P}
    if kind == "garch_t":
        return g.Spec("msgarch", K=1, dist="t"), {"mu": np.array([0.03]), "a0": np.array([0.05]),
                                                  "a1": np.array([0.08]), "b": np.array([0.9]), "nu": 6.0,
                                                  "p": np.ones(1), "P": np.ones((1, 1))}
    raise KeyError(kind)


@pytest.mark.parametrize("kind", ["ms_gauss", "carry", "msgarch_norm", "msgarch_t", "garch_t"])
def test_filter_matches_brute_force(kind):
    spec, d = _params(kind)
    rng = np.random.default_rng(1)
    y = rng.standard_normal(9) * 1.2
    ll = spec.loglik(y, d)
    assert abs(ll - brute_loglik(spec, y, d)) < 1e-9


def test_ms_gauss_matches_hmmlearn():
    hmm = pytest.importorskip("hmmlearn.hmm")
    spec, d = _params("ms_gauss")
    y, _ = spec.simulate(d, 500, np.random.default_rng(2), burn=0)
    m = hmm.GaussianHMM(n_components=2, covariance_type="diag", init_params="", params="")
    m.startprob_ = g.stationary(d["P"])
    m.transmat_ = d["P"]
    m.means_ = d["c"].reshape(2, 1)
    m.covars_ = (d["sigma"] ** 2).reshape(2, 1)
    assert abs(m.score(y.reshape(-1, 1)) - spec.loglik(y, d)) < 1e-8


def test_rho_M_explicit_k2():
    """So với ma trận viết tay của pt. (11), tr. 500."""
    p11, p22 = 0.9, 0.8
    P = g.trans_matrix(np.array([p11, p22]))
    a11, a12, b1, b2 = 0.05, 0.25, 0.9, 0.8
    p12, p21 = 1 - p11, 1 - p22
    M11 = np.array([[p11 * (a11 + b1), 0, p21 * (a11 + b1), 0],
                    [p11 * a12, p11 * b2, p21 * a12, p21 * b2],
                    [p12 * b1, p12 * a11, p22 * b1, p22 * a11],
                    [0, p12 * (a12 + b2), 0, p22 * (a12 + b2)]])
    assert np.allclose(g.haas_M(P, [a11, a12], [b1, b2]), M11)


def test_k1_reduces_to_garch():
    P = np.ones((1, 1))
    assert abs(g.spectral_radius(g.haas_M(P, [0.08], [0.9])) - 0.98) < 1e-12
    assert abs(g.haas_uncond_regime_var(P, [0.05], [0.08], [0.9])[0] - 0.05 / 0.02) < 1e-10


def test_shared_ab_rho_equals_a1_plus_b():
    """Haas et al. 2004, tr. 503: khi a1, b chung thì rho(M) = a1 + b."""
    P = g.trans_matrix(np.array([0.97, 0.93]))
    assert abs(g.spectral_radius(g.haas_M(P, [0.07, 0.07], [0.88, 0.88])) - 0.95) < 1e-10


@pytest.mark.skipif(os.environ.get("DGP_CHAM") != "1", reason="chậm; đặt DGP_CHAM=1 để chạy")
@pytest.mark.parametrize("kind", ["carry", "msgarch_norm"])
def test_recovery_long(kind):
    spec, d = _params(kind)
    d = dict(d)
    d["p"] = np.array([0.98, 0.95])
    d["P"] = g.trans_matrix(d["p"])
    if spec.kind == "msgarch":
        d["b"] = np.array([0.9, 0.65])   # để rho(M) < 1 với xác suất ở lại cao hơn
        assert spec.rho_M(d) < 1
    y, _ = spec.simulate(d, 10_000, np.random.default_rng(3))
    res = g.fit(spec, y, n_random=3)
    est = res.spec.natural_vector(res.params)
    true = spec.natural_vector(g.relabel_bear_last(spec, d))
    se = np.array([res.se.get(n, np.nan) for n in spec.natural_names()])
    z = np.abs(est - true) / se
    assert np.all(z < 4), dict(zip(spec.natural_names(), np.round(z, 2)))


def test_relabel_bear_is_higher_sd():
    """Q005 mục 3: Bear = regime có độ lệch chuẩn cao hơn, xếp ở chỉ số cuối, kể cả khi trung bình của nó cao hơn."""
    spec = g.Spec("ms_gauss")
    d = {"c": np.array([-0.05, 0.02]), "sigma": np.array([2.0, 0.9]), "phi": np.zeros(2), "nu": None,
         "p": np.array([0.95, 0.98])}
    d["P"] = g.trans_matrix(d["p"])
    d2 = g.relabel_bear_last(spec, d)
    assert d2["sigma"][1] == 2.0 and d2["c"][1] == -0.05 and d2["p"][1] == 0.95


def test_relabel_msgarch_uses_realized_sd():
    """MS-GARCH: regime ngắn, trung bình âm sâu có độ lệch chuẩn thực nghiệm cao hơn dù a0 nhỏ -> là Bear."""
    spec = g.Spec("msgarch", dist="norm")
    d = {"mu": np.array([-1.5, 0.09]), "a0": np.array([1e-5, 0.05]), "a1": np.array([0.34, 0.16]),
         "b": np.array([0.62, 0.80]), "p": np.array([0.64, 0.965]), "nu": None}
    d["P"] = g.trans_matrix(d["p"])
    sd = g.regime_sd(spec, d)
    assert sd[0] > sd[1]
    d2 = g.relabel_bear_last(spec, d)
    assert d2["mu"][1] == -1.5


def test_converged_rule_q006():
    assert g.converged_rule(True, 0, float("nan"), False)
    assert g.converged_rule(False, 2, 0.002, True)                  # precision loss tại điểm có gradient ~ 0
    assert not g.converged_rule(False, 2, 0.002, False)             # Hessian không xác định dương
    assert not g.converged_rule(False, 2, 0.5, True)                # gradient còn lớn
    assert not g.converged_rule(False, 1, 0.002, True)              # hết số vòng lặp: không áp ngoại lệ


def test_fit_records_small_gradient():
    spec = g.Spec("ms_gauss")
    d = {"c": np.array([0.05, -0.2]), "sigma": np.array([0.9, 2.0]), "phi": np.zeros(2), "nu": None,
         "p": np.array([0.98, 0.95])}
    d["P"] = g.trans_matrix(d["p"])
    y, _ = spec.simulate(d, 1500, np.random.default_rng(5))
    res = g.fit(spec, y, n_random=2, seed=1)
    assert np.isfinite(res.grad_max) and res.grad_max <= g.GRAD_TOL and res.converged
