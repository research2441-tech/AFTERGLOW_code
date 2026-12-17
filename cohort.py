"""Longitudinal post-operative infant cohort: VAO trajectories, home capture
adherence and scheduled clinic visits. Days are counted from surgery."""
import numpy as np
from scipy.stats import norm

THETA_SIG = 0.30   # clinically significant axis obstruction
THETA_FA = 0.15    # an alarm below this AOI is a false alarm
HORIZON = 365
CLINIC_DAYS = np.array([30, 90, 180, 270, 365])


def make_cohort(n_inf, rng, gap_scale=1.0, handset_set=(0, 1, 2), pig_p=(1 / 3, 1 / 3, 1 / 3)):
    c = {}
    pig = rng.choice(3, n_inf, p=pig_p)
    hs = rng.choice(np.array(handset_set), n_inf)
    uni = rng.random(n_inf) < 0.45
    age = np.clip(rng.gamma(2.0, 2.5, n_inf) + 0.7, 0.7, 12.0)          # months at surgery
    iol = rng.random(n_inf) < np.where(age < 6, 0.30, 0.75)
    u = rng.normal(size=n_inf)
    c.update(pig=pig, hs=hs, uni=uni, age=age, iol=iol)
    # eyes: two per infant; eye 1 is the fellow eye when unilateral
    E = 2 * n_inf
    inf = np.repeat(np.arange(n_inf), 2)
    side = np.tile([0, 1], n_inf)
    op = ~((side == 1) & uni[inf])
    lens = np.where(op, np.where(iol[inf], 1, 2), 0)
    p12 = np.where(iol[inf], 0.50, 0.15) * np.where(age[inf] < 6, 1.25, 0.85)
    latent = 0.6 * u[inf] + 0.8 * rng.normal(size=E)
    vao = op & (norm.cdf(latent) < p12)
    t0 = 21 + rng.gamma(2.0, 45.0, E)
    vao = vao & (t0 < HORIZON - 10)
    tau = rng.uniform(15, 60, E)
    amax = rng.uniform(0.35, 0.85, E)
    b0 = np.where(op, rng.uniform(0, 0.05, E), 0.0)
    haze = op & ~vao & (rng.random(E) < 0.25)
    hmax = rng.uniform(0.04, 0.11, E); th0 = rng.uniform(30, 250, E)
    benign = op & (rng.random(E) < 0.35)
    pmax = rng.uniform(0.3, 1.0, E); tb = rng.uniform(20, 220, E)
    c.update(E=E, inf=inf, side=side, op=op, lens=lens, vao=vao, t0=t0, tau=tau, amax=amax, b0=b0,
             haze=haze, hmax=hmax, th0=th0, benign=benign, pmax=pmax, tb=tb)
    # crossing time of the significance threshold (inf if never within horizon)
    tc = np.full(E, np.inf)
    ok = vao & (amax > THETA_SIG)
    frac = (THETA_SIG - b0[ok]) / (amax[ok] - b0[ok])
    tc[ok] = t0[ok] - tau[ok] * np.log(1 - frac)
    tc[tc > HORIZON] = np.inf
    c['tc'] = tc
    # home sessions (shared by both eyes of an infant)
    st_inf, st_t = [], []
    gmean = 7.0 * gap_scale * np.exp(rng.normal(0, 0.35, n_inf))
    for i in range(n_inf):
        t = 14.0
        while t <= HORIZON:
            st_inf.append(i); st_t.append(t)
            t += max(1.0, np.round(rng.gamma(2.0, gmean[i] / 2)))
            if rng.random() < 0.04:
                t += np.round(rng.uniform(21, 60))
    c['s_inf'] = np.array(st_inf); c['s_t'] = np.array(st_t, float)
    attend = rng.random((n_inf, len(CLINIC_DAYS))) < 0.75
    attend[:, 0] = True
    c['attend'] = attend
    return c


def aoi_at(c, eye, t):
    """True central axis-obstruction index of eye(s) at day t."""
    a = c['b0'][eye].copy()
    h = c['haze'][eye]
    a += h * c['hmax'][eye] * (1 - np.exp(-np.maximum(t - c['th0'][eye], 0) / 40))
    v = c['vao'][eye] & (t > c['t0'][eye])
    a += np.where(v, (c['amax'][eye] - c['b0'][eye]) * (1 - np.exp(-np.maximum(t - c['t0'][eye], 0) / c['tau'][eye])), 0)
    return np.clip(a, 0, 0.95).astype(np.float32)


def periph_at(c, eye, t):
    b = c['benign'][eye]
    return np.where(b, c['pmax'][eye] * (1 - np.exp(-np.maximum(t - c['tb'][eye], 0) / 40)), 0).astype(np.float32)


def clinic_detection_day(c, eye):
    """Day on which scheduled 3-monthly clinic review first sees AOI >= THETA_SIG."""
    out = np.full(len(eye), np.inf)
    for k, d in enumerate(CLINIC_DAYS):
        att = c['attend'][c['inf'][eye], k]
        hit = att & (aoi_at(c, eye, np.full(len(eye), float(d))) >= THETA_SIG) & np.isinf(out)
        out[hit] = d
    return out
