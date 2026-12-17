"""Robustness studies on one seed: capture adherence, image degradation and
leave-one-handset-out transfer. Usage: python robust.py SEED [OUTDIR]"""
import sys, pickle, json, time
import numpy as np
import torch
import cohort as C
import encoder as E
import detectors as D
import pipeline as P

T = 6


def encode_cohort(c, eyes, models, rng, degrade=None):
    X, aoi, per, Q, eye, t = P.render_cohort_sessions(c, eyes, c['s_inf'], c['s_t'], rng, degrade=degrade)
    outs = {n: E.predict(m, X) for n, m in models.items()}
    return dict(eye=eye, t=t, aoi=aoi, per=per, qtrue=Q.mean(1), retake=np.zeros(len(eye), bool), out=outs)


def ag(res_cal, co_cal, res_t, co_t, enc='FULL', gap=True, const=None, gate=True):
    tc = D.eye_tables(res_cal, co_cal, enc, const, gate)
    tt = D.eye_tables(res_t, co_t, enc, const, gate)
    bank = D.calibration_scores(tc, co_cal)
    det = D.run_edetector(tt, co_t, bank, c=400, c_tele=40, gap_aware=gap)
    return D.evaluate(det, tt, co_t), tc, tt


def summ(ev):
    return {k: float(ev[k]) for k in ('n_cross', 'sens', 'med_delay', 'mean_delay_det', 'fa_rate', 'arl')}


def encode_phase(seed, out):
    """Render and encode every robustness cohort once; cache encoder outputs."""
    t0 = time.time()
    models = {}
    for n, spec in [('FULL', ('cnn', 'gate', True)), ('E4_nogate', ('cnn', 'mean', True)), ('E1_cnn', ('cnn', 'mean', False))]:
        m = E.SessionModel(*spec); m.load_state_dict(torch.load(f'{out}/{n}_s{seed}.pt')); models[n] = m
    rng = np.random.default_rng(7000 + seed)
    cache = {'adherence': {}, 'degrade': {}, 'lobo': {}}
    for gs in [0.5, 1.0, 2.0, 4.0]:
        c = C.make_cohort(260, rng, gap_scale=gs); ey = P.eyes_for(c, rng)
        cache['adherence'][gs] = (c, encode_cohort(c, ey, {'FULL': models['FULL']}, rng))
        print('adherence', gs, '%.0fs' % (time.time() - t0), flush=True)
    for dg in [None, 'under', 'blur', 'jpeg']:
        c = C.make_cohort(220, rng); ey = P.eyes_for(c, rng)
        cache['degrade'][str(dg)] = (c, encode_cohort(c, ey, models, rng, degrade=dg))
        print('degrade', dg, '%.0fs' % (time.time() - t0), flush=True)
    for h in range(3):
        others = tuple(x for x in range(3) if x != h)
        cft = C.make_cohort(150, rng, handset_set=others); eft = P.eyes_for(cft, rng)
        ccal = C.make_cohort(200, rng, handset_set=others); ecal = P.eyes_for(ccal, rng)
        cte = C.make_cohort(200, rng, handset_set=(h,)); ete = P.eyes_for(cte, rng)
        Xf, yf, inff = P.ft_set(cft, eft, rng)
        va = np.isin(inff, rng.permutation(150)[:30])
        m = E.SessionModel('cnn', 'gate', True); m.load_state_dict(torch.load(f'{out}/pre_FULL_s{seed}.pt'))
        E.train(m, Xf[~va], yf[~va], None, epochs=60, lr=5e-4, seed=seed, Xv=Xf[va], yv=yf[va], patience=10)
        cache['lobo'][h] = (ccal, encode_cohort(ccal, ecal, {'FULL': m}, rng), cte, encode_cohort(cte, ete, {'FULL': m}, rng))
        print('lobo', h, '%.0fs' % (time.time() - t0), flush=True)
    pickle.dump(cache, open(f'{out}/robust_cache_s{seed}.pkl', 'wb'))


def eval_phase(seed, out):
    run = pickle.load(open(f'{out}/run_s{seed}.pkl', 'rb'))
    cache = pickle.load(open(f'{out}/robust_cache_s{seed}.pkl', 'rb'))
    cs = run['const_sig']
    co_cal = run['cohorts']['cal']; res_cal = run['cal']
    tcal = D.eye_tables(res_cal, co_cal, 'FULL')
    h_cusum = D.calibrate_threshold(tcal, co_cal, 'cusum', 0.10, 0, 40)
    R = {'adherence': {}, 'degrade': {}, 'lobo': {}}
    for gs, (c, rt) in cache['adherence'].items():
        e1, _, tt = ag(res_cal, co_cal, rt, c)
        e2, _, _ = ag(res_cal, co_cal, rt, c, gap=False)
        e3 = D.evaluate(D.run_stat_detector(tt, 'cusum', h_cusum), tt, c)
        R['adherence'][gs] = dict(sessions_per_year=float(len(c['s_t']) / len(c['uni']) / (351 / 365)),
                                  gap_aware=summ(e1), constant=summ(e2), cusum=summ(e3))
    for dg, (c, rt) in cache['degrade'].items():
        row = {}
        for n in rt['out']:
            mu, sg, nu = rt['out'][n]
            op = c['op'][rt['eye']]
            row[n] = dict(mae=float(np.abs(mu[op] - rt['aoi'][op]).mean()),
                          valid=float((nu[op] >= D.NU_MIN).mean()) if n == 'FULL' else 1.0)
            ev, _, _ = ag(res_cal, co_cal, rt, c, enc=n, const=cs[n] if n == 'E1_cnn' else None, gate=(n == 'FULL'))
            row[n].update(summ(ev))
        R['degrade'][dg] = row
    for h, (ccal, rc, cte, rt) in cache['lobo'].items():
        e1, tc, tt = ag(rc, ccal, rt, cte)
        hh = D.calibrate_threshold(tc, ccal, 'cusum', 0.10, 0, 40)
        e2 = D.evaluate(D.run_stat_detector(tt, 'cusum', hh), tt, cte)
        e3 = D.evaluate(D.run_stat_detector(tt, 'thr', C.THETA_SIG), tt, cte)
        mu, sg, nu = rt['out']['FULL']; op = cte['op'][rt['eye']]
        R['lobo'][h] = dict(mae=float(np.abs(mu[op] - rt['aoi'][op]).mean()), afterglow=summ(e1), cusum=summ(e2), threshold=summ(e3))
    json.dump(R, open(f'{out}/robust_s{seed}.json', 'w'), indent=1)
    print(json.dumps(R, indent=1)[:4000])


if __name__ == '__main__':
    seed = int(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else 'results'
    phase = sys.argv[3] if len(sys.argv) > 3 else 'all'
    if phase in ('all', 'encode'):
        encode_phase(seed, out)
    if phase in ('all', 'eval'):
        eval_phase(seed, out)
