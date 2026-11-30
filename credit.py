"""Defaultable ZCB prices under Recovery at Face (RF) and Recovery at Treasury (RT).

Hazard-rate model of lecture 10: deterministic r and gamma, Q[tau > t] = exp(-int_0^t gamma).
Every closed form below is checked against (i) direct quadrature of the risk-neutral expectation
and (ii) Monte Carlo on tau. Prices are quoted at t given tau > t, so the indicator 1_{tau>t} = 1.
"""
import os
import numpy as np
from scipy import integrate

ROOT = os.path.dirname(os.path.abspath(__file__))

# Lecture 10 example (slide "Weibull intensity"): lambda = .125, alpha = 1.05, r = 5%, delta = .5
LAM, ALPHA, R, DELTA = 0.125, 1.05, 0.05, 0.5


def gamma_w(s):                      # Weibull hazard gamma(s) = lambda alpha s^(alpha - 1)
    return LAM * ALPHA * np.power(s, ALPHA - 1)


def Gamma_w(a, b):                   # int_a^b gamma
    return LAM * (b ** ALPHA - a ** ALPHA)


def prices(t, T, r=R, delta=DELTA, gam=gamma_w, Gam=Gamma_w):
    """Closed forms. r is a constant here (deterministic, as the lecture allows); gamma general."""
    Rt = lambda a, b: r * (b - a)
    p0 = np.exp(-Rt(t, T))
    p1 = np.exp(-Rt(t, T) - Gam(t, T))                                   # zero recovery
    rf_leg = integrate.quad(lambda s: gam(s) * np.exp(-Rt(t, s) - Gam(t, s)), t, T, limit=200)[0]
    pRF = p1 + (1 - delta) * rf_leg                                      # slide 13
    pRT = (1 - delta) * p0 + delta * p1                                  # derived in the write-up
    gap = (1 - delta) * integrate.quad(                                  # RF - RT, integrand >= 0
        lambda s: gam(s) * np.exp(-Gam(t, s)) * (np.exp(-Rt(t, s)) - np.exp(-Rt(t, T))), t, T, limit=200)[0]
    return dict(p0=p0, p1=p1, pRF=pRF, pRT=pRT, gap=gap, Qdef=1 - np.exp(-Gam(t, T)))


def rt_by_quadrature(t, T, r=R, delta=DELTA):
    """RT straight from the payoff, without the simplification: discount (1-delta) from T,
    integrate against the conditional density of tau on (t, T]."""
    dens = lambda s: gamma_w(s) * np.exp(-Gamma_w(t, s))
    rec = integrate.quad(lambda s: (1 - delta) * np.exp(-r * (T - t)) * dens(s), t, T, limit=200)[0]
    return np.exp(-(r + 0) * (T - t) - Gamma_w(t, T)) + rec


def monte_carlo(t, T, n, seed, r=R, delta=DELTA):
    """Sample tau given tau > t by inverting Q[tau > s | tau > t] = exp(-lambda (s^a - t^a))."""
    rng = np.random.default_rng(seed)
    E = rng.exponential(size=n)
    tau = (t ** ALPHA + E / LAM) ** (1 / ALPHA)
    surv = tau > T
    rf = np.where(surv, np.exp(-r * (T - t)), (1 - delta) * np.exp(-r * (tau - t)))
    rt = np.where(surv, 1.0, 1 - delta) * np.exp(-r * (T - t))
    # pathwise: at tau the RF holder buys (1-delta)/p0(tau,T) >= 1-delta Treasury ZCBs
    n_treas = np.where(surv, 1.0, (1 - delta) / np.exp(-r * (T - tau)))
    return dict(rf=rf.mean(), rf_se=rf.std(ddof=1) / np.sqrt(n), rt=rt.mean(), rt_se=rt.std(ddof=1) / np.sqrt(n),
                gap=(rf - rt).mean(), pathwise_ok=bool(np.all(n_treas >= np.where(surv, 1.0, 1 - delta) - 1e-15)))


def run():
    out = {"table": []}
    for T in (1, 5, 10, 30):
        c = prices(0.0, T)
        q = rt_by_quadrature(0.0, T)
        assert abs(q - c["pRT"]) < 1e-12, (T, q, c["pRT"])                # simplification is right
        assert abs((c["pRF"] - c["pRT"]) - c["gap"]) < 1e-10               # gap formula is right
        assert c["gap"] > 0 and c["p1"] < c["pRT"] < min(c["pRF"], c["p0"])   # RT sits between p1 and p0; RF need not
        mc = monte_carlo(0.0, T, 2_000_000, seed=731 + T)
        assert abs(mc["rf"] - c["pRF"]) < 4 * mc["rf_se"] and abs(mc["rt"] - c["pRT"]) < 4 * mc["rt_se"]
        assert mc["pathwise_ok"]
        out["table"].append(dict(T=T, **c, mc_rf=mc["rf"], mc_rt=mc["rt"], mc_se=max(mc["rf_se"], mc["rt_se"])))

    # pricing at t > 0 (conditional on survival to t) uses the same formulas
    c = prices(2.0, 7.0); assert abs(rt_by_quadrature(2.0, 7.0) - c["pRT"]) < 1e-12 and c["gap"] > 0
    mc = monte_carlo(2.0, 7.0, 2_000_000, seed=7312)
    assert abs(mc["rt"] - c["pRT"]) < 4 * mc["rt_se"] and abs(mc["rf"] - c["pRF"]) < 4 * mc["rf_se"]
    out["t2"] = dict(**c, mc_rf=mc["rf"], mc_rt=mc["rt"])

    # limiting cases
    z = prices(0.0, 5.0, r=0.0);        assert abs(z["gap"]) < 1e-14 and abs(z["pRF"] - z["pRT"]) < 1e-12   # r = 0: equal
    d1 = prices(0.0, 5.0, delta=1.0);   assert abs(d1["pRF"] - d1["p1"]) < 1e-14 and abs(d1["pRT"] - d1["p1"]) < 1e-14
    d0 = prices(0.0, 5.0, delta=0.0);   assert abs(d0["pRT"] - d0["p0"]) < 1e-14 and d0["pRF"] > d0["p0"]
    neg = prices(0.0, 5.0, r=-0.01);    assert neg["gap"] < 0                                              # r < 0 flips it
    out["d0_RF"], out["d0_p0"], out["neg_gap"] = d0["pRF"], d0["p0"], neg["gap"]

    # constant gamma: both have elementary closed forms
    g, T, r, d = 0.02, 5.0, 0.05, 0.4
    cg = prices(0.0, T, r=r, delta=d, gam=lambda s: g + 0 * s, Gam=lambda a, b: g * (b - a))
    rf_cf = np.exp(-(r + g) * T) + (1 - d) * g / (r + g) * (1 - np.exp(-(r + g) * T))
    rt_cf = np.exp(-(r + g) * T) + (1 - d) * np.exp(-r * T) * (1 - np.exp(-g * T))
    assert abs(cg["pRF"] - rf_cf) < 1e-12 and abs(cg["pRT"] - rt_cf) < 1e-14
    out["const"] = dict(g=g, T=T, r=r, d=d, rf=rf_cf, rt=rt_cf)

    # curve for the figure
    Ts = np.linspace(0.05, 30, 300)
    cur = [prices(0.0, T) for T in Ts]
    out["curve"] = dict(T=Ts, **{k: np.array([c[k] for c in cur]) for k in ("p0", "p1", "pRF", "pRT", "gap")})
    return out


if __name__ == "__main__":
    o = run()
    for row in o["table"]:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    print("t=2,T=7:", {k: round(float(v), 6) for k, v in o["t2"].items()})
    print("const:", o["const"])
