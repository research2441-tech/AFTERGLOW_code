"""One seed of the main study: cohorts -> rendering -> encoders -> session outputs.

Usage: python pipeline.py SEED [OUTDIR]
"""
import sys, os, time, pickle
import numpy as np
import torch
import cohort as C
import target_world as W
import encoder as E

T = 6
NU_MIN = 2.0
SIZES = dict(ft=150, cal=260, test=420)
PRE_N, PRE_EP = 20000, 4


def eyes_for(c, rng):
    inf = c['inf']
    return W.make_eyes(c['E'], rng, np.where(c['iol'][inf], 1, 2), c['pig'][inf], c['hs'][inf], c['op'])


def render_cohort_sessions(c, eyes, s_inf, s_t, rng, chunk=1500, degrade=None):
    """Both eyes of every session. Returns uint8 frames (2N,T,32,32) ordered
    [sess0 eye0, sess0 eye1, ...], true aoi, periph, frame quality."""
    eye = np.stack([2 * s_inf, 2 * s_inf + 1], 1).reshape(-1)
    t = np.repeat(s_t, 2)
    aoi = C.aoi_at(c, eye, t); per = C.periph_at(c, eye, t)
    X = np.zeros((len(eye), T, 32, 32), np.uint8); Q = np.zeros((len(eye), T), np.float32)
    ach = np.zeros(len(eye), np.float32)
    for i in range(0, len(eye), chunk):
        sl = slice(i, i + chunk)
        f, q, a = W.render_sessions(eyes, eye[sl], aoi[sl], per[sl], T, rng, degrade=degrade)
        X[sl] = (f * 255).round().astype(np.uint8); Q[sl] = q; ach[sl] = a
    return X, ach, per, Q, eye, t


def ft_set(c, eyes, rng):
    """Labelled sessions: home captures within 3 days of attended clinic visits,
    graded at the slit lamp (label noise sd 0.03); fellow eyes graded clear."""
    sel = []
    for k, d in enumerate(C.CLINIC_DAYS):
        for i in range(len(c['uni'])):
            if not c['attend'][i, k]:
                continue
            m = np.where((c['s_inf'] == i) & (np.abs(c['s_t'] - d) <= 3))[0]
            if len(m):
                sel.append(m[0])
    sel = np.array(sorted(set(sel)))
    X, aoi, per, Q, eye, t = render_cohort_sessions(c, eyes, c['s_inf'][sel], c['s_t'][sel], rng)
    y = np.clip(aoi + rng.normal(0, 0.03, len(aoi)) * c['op'][eye], 0, 0.95).astype(np.float32)
    y[~c['op'][eye]] = 0.0
    return X, y, c['inf'][eye]


def run(seed, out):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(1000 + seed)
    t0 = time.time()
    co = {k: C.make_cohort(n, rng) for k, n in SIZES.items()}
    ey = {k: eyes_for(co[k], rng) for k in co}
    Xf, yf, inff = ft_set(co['ft'], ey['ft'], rng)
    vinf = rng.permutation(SIZES['ft'])[:SIZES['ft'] // 5]
    va = np.isin(inff, vinf)
    print('ft sessions', len(yf), 'val', va.sum(), 'pos', (yf >= C.THETA_SIG).mean(), flush=True)

    Xp, yp, qp = E.make_pretrain_set(PRE_N, T, 50 + seed)
    Xg, yg, qg = E.make_pretrain_set(PRE_N, T, 80 + seed, generic=True)
    print('pretrain data %.0fs' % (time.time() - t0), flush=True)

    specs = {
        'E1_cnn': ('cnn', 'mean', False, None),
        'E2_res': ('res', 'mean', False, None),
        'E3_dr': ('cnn', 'mean', False, 'generic'),
        'E4_nogate': ('cnn', 'mean', True, 'physics'),
        'A1_nopre': ('cnn', 'gate', True, None),
        'FULL': ('cnn', 'gate', True, 'physics'),
    }
    models, const_sig = {}, {}
    for name, (tr, pool, het, pre) in specs.items():
        torch.manual_seed(seed)
        m = E.SessionModel(tr, pool, het)
        if pre == 'physics':
            E.train(m, Xp, yp, qp, epochs=PRE_EP, lr=2e-3, seed=seed)
            if name == 'FULL':
                torch.save(m.state_dict(), f'{out}/pre_FULL_s{seed}.pt')
        elif pre == 'generic':
            E.train(m, Xg, yg, None, epochs=PRE_EP, lr=2e-3, seed=seed)
        E.train(m, Xf[~va], yf[~va], None, epochs=60, lr=5e-4 if pre else 1.5e-3, seed=seed, Xv=Xf[va], yv=yf[va], patience=10)
        mu, sg, nu = E.predict(m, Xf[va])
        const_sig[name] = float(np.sqrt(np.mean((mu - yf[va]) ** 2)))
        models[name] = m
        torch.save(m.state_dict(), f'{out}/{name}_s{seed}.pt')
        print(name, 'val rmse %.4f  %.0fs' % (const_sig[name], time.time() - t0), flush=True)
    del Xp, Xg

    res = {'const_sig': const_sig, 'cohorts': co}
    for k in ('cal', 'test'):
        c = co[k]
        X, aoi, per, Q, eye, t = render_cohort_sessions(c, ey[k], c['s_inf'], c['s_t'], rng)
        out_k = {}
        for name, m in models.items():
            out_k[name] = E.predict(m, X)
        # capture-time re-take: if any operated eye's effective frame count is low,
        # the app asks for a new capture the next day (parent complies with p=0.6)
        nu = out_k['FULL'][2].reshape(-1, 2)
        opm = c['op'][eye].reshape(-1, 2)
        bad = ((nu < NU_MIN) & opm).any(1)
        nxt = np.r_[c['s_t'][1:], np.inf]; same = np.r_[c['s_inf'][1:] == c['s_inf'][:-1], False]
        room = ~same | (nxt - c['s_t'] > 1.5)
        rt = np.where(bad & room & (rng.random(len(bad)) < 0.6) & (c['s_t'] + 1 <= C.HORIZON))[0]
        if len(rt) == 0:
            rt = np.array([0])  # keep shapes simple; one duplicate capture is harmless
        X2, aoi2, per2, Q2, eye2, t2 = render_cohort_sessions(c, ey[k], c['s_inf'][rt], c['s_t'][rt] + 1, rng)
        for name, m in models.items():
            o2 = E.predict(m, X2)
            out_k[name] = tuple(np.concatenate([a, b]) for a, b in zip(out_k[name], o2))
        res[k] = dict(eye=np.r_[eye, eye2], t=np.r_[t, t2], aoi=np.r_[aoi, aoi2], per=np.r_[per, per2],
                      qtrue=np.r_[Q.mean(1), Q2.mean(1)], retake=np.r_[np.zeros(len(eye), bool), np.ones(len(eye2), bool)],
                      out=out_k)
        print(k, 'eye-sessions', len(res[k]['eye']), 'retakes', len(rt), '%.0fs' % (time.time() - t0), flush=True)
        if k == 'test' and seed == 0:
            np.savez_compressed(f'{out}/test_frames_sample_s0.npz', X=X[:4000], aoi=aoi[:4000], eye=eye[:4000], t=t[:4000])
        del X
    with open(f'{out}/run_s{seed}.pkl', 'wb') as f:
        pickle.dump(res, f)
    print('done seed', seed, '%.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else 'results')
