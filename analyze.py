"""Main comparison, encoder study, ablations, operating curves and subgroup
analysis from the saved per-seed pipeline outputs.

Usage: python analyze.py results
"""
import sys, glob, pickle, json
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import cohort as C
import detectors as D

C_ALARM, C_TELE, TARGET = 400.0, 40.0, 0.10
ENCODERS = ['E1_cnn', 'E2_res', 'E3_dr', 'E4_nogate', 'A1_nopre', 'FULL']


def est_metrics(rk, co, enc, cs):
    mu, sg, nu = rk['out'][enc]
    if enc in ('E1_cnn', 'E2_res', 'E3_dr'):
        sg = np.full_like(mu, cs[enc])
    op = co['op'][rk['eye']]
    y = rk['aoi']
    m = op
    mae = np.abs(mu[m] - y[m]).mean(); rmse = np.sqrt(((mu[m] - y[m]) ** 2).mean())
    rho = spearmanr(mu[m], y[m]).correlation
    auc = roc_auc_score(y[m] >= C.THETA_SIG, mu[m])
    cov = (np.abs(mu[m] - y[m]) <= 1.645 * sg[m]).mean()
    # within-eye change error relative to the first three sessions
    errs = []
    order = np.lexsort((rk['t'], rk['eye']))
    eo = rk['eye'][order]
    for e in np.where(co['op'])[0]:
        o = order[np.searchsorted(eo, e):np.searchsorted(eo, e, side='right')]
        if len(o) < 5:
            continue
        bm, by = np.median(mu[o[:3]]), np.median(y[o[:3]])
        errs.append(np.abs((mu[o[3:]] - bm) - (y[o[3:]] - by)))
    cmae = np.concatenate(errs).mean()
    fel = (~op)
    return dict(mae=mae, rmse=rmse, rho=rho, auc=auc, cov90=cov, change_mae=cmae, fellow_bias=mu[fel].mean())


def ag_config(res, enc='FULL', gate=True, const=False, strat=True, gap=True, fellow=False, eye_ref=True, c=C_ALARM, cohort_key='test'):
    cs = res['const_sig'][enc] if const else None
    tc = D.eye_tables(res['cal'], res['cohorts']['cal'], enc, cs, gate)
    tt = D.eye_tables(res[cohort_key], res['cohorts'][cohort_key], enc, cs, gate)
    bank = D.calibration_scores(tc, res['cohorts']['cal'], strat=strat, fellow=fellow, eye_ref=eye_ref)
    det = D.run_edetector(tt, res['cohorts'][cohort_key], bank, c=c, c_tele=c / 10, strat=strat, gap_aware=gap,
                          fellow=fellow, eye_ref=eye_ref)
    return det, tt


def summarize(ev):
    return {k: ev[k] for k in ('n_cross', 'sens', 'med_delay', 'mean_delay_det', 'early', 'fa_rate', 'tele_rate', 'recap_rate', 'arl', 'fa', 'expo', 'null_sessions')}


def per_seed(res):
    co_t, co_c = res['cohorts']['test'], res['cohorts']['cal']
    S = {'est': {}, 'main': {}, 'enc': {}, 'abl': {}, 'curve': {}, 'sub': {}, 'delays': {}, 'pe': {}}
    for enc in ENCODERS:
        S['est'][enc] = est_metrics(res['test'], co_t, enc, res['const_sig'])
    # main detector comparison (all on the FULL encoder outputs)
    det, tt = ag_config(res)
    ev = D.evaluate(det, tt, co_t); S['main']['AFTERGLOW'] = summarize(ev); S['delays']['AFTERGLOW'] = (ev['eyes'].tolist(), ev['capped'].tolist())
    S['pe']['AFTERGLOW'] = ev['pe'].tolist()
    S['traces'] = {int(e): det[e]['trace'] for e in list(tt)[:400]}
    evc = D.evaluate(det, tt, co_t, clinic=True); S['main']['AFTERGLOW+clinic'] = summarize(evc); S['pe']['AFTERGLOW+clinic'] = evc['pe'].tolist()
    S['delays']['AFTERGLOW+clinic'] = (evc['eyes'].tolist(), evc['capped'].tolist())
    ev0 = D.evaluate(None, tt, co_t, clinic=True); S['main']['Clinic 3-monthly'] = summarize(ev0); S['delays']['Clinic 3-monthly'] = (ev0['eyes'].tolist(), ev0['capped'].tolist())
    S['pe']['Clinic 3-monthly'] = ev0['pe'].tolist()
    tcal = D.eye_tables(res['cal'], co_c, 'FULL')
    for name, kind, h in [('Threshold', 'thr', C.THETA_SIG), ('Threshold x2', 'thr2', C.THETA_SIG)]:
        e = D.evaluate(D.run_stat_detector(tt, kind, h), tt, co_t); S['main'][name] = summarize(e); S['delays'][name] = (e['eyes'].tolist(), e['capped'].tolist())
        S['pe'][name] = e['pe'].tolist()
    for name, kind, rng_, grid in [('CUSUM', 'cusum', (0, 40), np.geomspace(0.5, 20, 14)), ('EWMA', 'ewma', (0, 8), np.geomspace(0.3, 4, 14)), ('Bayesian CPD', 'bocpd', (0, 1), 1 - np.geomspace(0.6, 0.002, 14))]:
        h = D.calibrate_threshold(tcal, co_c, kind, TARGET, *rng_)
        e = D.evaluate(D.run_stat_detector(tt, kind, h), tt, co_t); S['main'][name] = summarize(e); S['main'][name]['h'] = h
        S['pe'][name] = e['pe'].tolist()
        S['delays'][name] = (e['eyes'].tolist(), e['capped'].tolist())
        # operating curve
        pts = []
        for hh in grid:
            ee = D.evaluate(D.run_stat_detector(tt, kind, hh), tt, co_t); pts.append((ee['fa_rate'], ee['med_delay'], ee['sens'], float(hh)))
        S['curve'][name] = pts
    detm, _ = ag_config(res, strat=False, gap=False, fellow=False, eye_ref=False)
    e = D.evaluate(detm, tt, co_t); S['main']['Conformal martingale'] = summarize(e); S['pe']['Conformal martingale'] = e['pe'].tolist(); S['delays']['Conformal martingale'] = (e['eyes'].tolist(), e['capped'].tolist())
    pts = []
    for c in [20, 40, 80, 150, 250, 400, 700, 1200, 2500, 5000]:
        dd, _ = ag_config(res, c=c); ee = D.evaluate(dd, tt, co_t); pts.append((ee['fa_rate'], ee['med_delay'], ee['sens'], c, ee['null_sessions'], ee['fa']))
    S['curve']['AFTERGLOW'] = pts
    # encoder study under the AFTERGLOW detector
    for enc in ['E1_cnn', 'E2_res', 'E3_dr']:
        dd, t2 = ag_config(res, enc=enc, gate=False, const=True); S['enc'][enc] = summarize(D.evaluate(dd, t2, co_t))
    # ablations (component removal)
    abl = {'Full': {},
           'w/o physics pretraining': dict(enc='A1_nopre'),
           'w/o quality gate': dict(enc='E4_nogate', gate=False),
           'w/o eye-specific baseline': dict(eye_ref=False),
           'w/o stratum-conditional calibration': dict(strat=False),
           'w/o gap-aware betting': dict(gap=False),
           'w/o heteroscedastic variance': dict(const=True),
           '+ fellow-eye differencing': dict(fellow=True)}
    for name, kw in abl.items():
        if name == 'w/o heteroscedastic variance':
            res['const_sig'].setdefault('FULL', res['const_sig']['FULL'])
        dd, t2 = ag_config(res, **kw); S['abl'][name] = summarize(D.evaluate(dd, t2, co_t))
    # constructive (cumulative) ablation
    build = [('Base: CNN-T, absolute score, pooled bank, constant bet', dict(enc='E1_cnn', gate=False, const=True, eye_ref=False, strat=False, gap=False)),
             ('+ renderer pretraining (R-NoGate encoder)', dict(enc='E4_nogate', gate=False, eye_ref=False, strat=False, gap=False)),
             ('+ quality gate (AFTERGLOW encoder)', dict(eye_ref=False, strat=False, gap=False)),
             ('+ eye-specific baseline', dict(strat=False, gap=False)),
             ('+ stratum-conditional calibration', dict(gap=False)),
             ('+ gap-aware betting (full AFTERGLOW)', {})]
    S['build'] = {}
    for name, kw in build:
        dd, t2 = ag_config(res, **kw); S['build'][name] = summarize(D.evaluate(dd, t2, co_t))
    # hyperparameter sensitivity of the detector (FULL encoder)
    S['sens'] = {}
    for name, setting in [('B=2', ('B', 2)), ('B=5', ('B', 5)), ('tau=3.5', ('tau', 3.5)), ('tau=14', ('tau', 14.0)), ('tau=28', ('tau', 28.0)),
                          ('nu=1', ('nu', 1.0)), ('nu=3', ('nu', 3.0)), ('lam=0.5', ('lam', 0.5))]:
        kind, v = setting
        oldB, oldnu = D.B_BASE, D.NU_MIN
        if kind == 'B':
            D.B_BASE = v
        if kind == 'nu':
            D.NU_MIN = v
        tc = D.eye_tables(res['cal'], co_c, 'FULL'); t2 = D.eye_tables(res['test'], co_t, 'FULL')
        bank = D.calibration_scores(tc, co_c)
        kw = {}
        if kind == 'tau':
            kw['tau_g'] = v
        if kind == 'lam':
            kw['lam_max'] = v
        dd = D.run_edetector(t2, co_t, bank, c=C_ALARM, c_tele=C_ALARM / 10, **kw)
        S['sens'][name] = summarize(D.evaluate(dd, t2, co_t))
        D.B_BASE, D.NU_MIN = oldB, oldnu
    # tele-review tier: timing relative to crossing and to the surgical referral
    lead_x, lead_r, pre = [], [], 0
    for e in tt:
        tc = co_t['tc'][e]
        if not np.isfinite(tc) or not det[e]['alarms']:
            continue
        ta = det[e]['alarms'][-1]
        if tt[e]['aoi'][np.argmin(np.abs(tt[e]['t'] - ta))] < C.THETA_FA:
            continue
        tl = [x for x in det[e]['teles'] if x <= ta]
        if tl:
            pre += 1; lead_r.append(ta - tl[-1]); lead_x.append(tl[-1] - tc)
    S['tele'] = dict(n_true=int(sum(1 for e in tt if np.isfinite(co_t['tc'][e]) and det[e]['alarms'])), with_tele=pre,
                     lead_ref=float(np.median(lead_r)) if lead_r else np.nan, tele_vs_cross=float(np.median(lead_x)) if lead_x else np.nan)
    # profile of crossing eyes missed by home surveillance alone
    rows = {'det': [], 'miss': []}
    for e in tt:
        if not np.isfinite(co_t['tc'][e]):
            continue
        ok = any(tt[e]['aoi'][np.argmin(np.abs(tt[e]['t'] - a))] >= C.THETA_FA for a in det[e]['alarms'])
        i = co_t['inf'][e]
        rows['det' if ok else 'miss'].append([co_t['pig'][i] == 2, co_t['lens'][e] == 1, co_t['amax'][e], co_t['tau'][e], co_t['tc'][e], co_t['hs'][i] == 2])
    S['miss'] = {k: (np.array(v, float).mean(0).tolist() if v else None, len(v)) for k, v in rows.items()}
    # subgroups: AFTERGLOW vs pooled calibration
    for tag, kw in [('strat', {}), ('pooled', dict(strat=False))]:
        dd, t2 = ag_config(res, **kw)
        for gname, sel in [('light', lambda e: co_t['pig'][co_t['inf'][e]] == 0), ('medium', lambda e: co_t['pig'][co_t['inf'][e]] == 1),
                           ('dark', lambda e: co_t['pig'][co_t['inf'][e]] == 2), ('IOL', lambda e: co_t['lens'][e] == 1),
                           ('aphakic', lambda e: co_t['lens'][e] == 2), ('unilateral', lambda e: co_t['uni'][co_t['inf'][e]]),
                           ('bilateral', lambda e: ~co_t['uni'][co_t['inf'][e]])] + [('handset %d' % h, (lambda h: lambda e: co_t['hs'][co_t['inf'][e]] == h)(h)) for h in range(3)]:
            sub = {e: v for e, v in t2.items() if sel(e)}
            S['sub'][f'{tag}|{gname}'] = summarize(D.evaluate({e: dd[e] for e in sub}, sub, co_t))
    return S


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'results'
    allS = {}
    for f in sorted(glob.glob(f'{out}/run_s*.pkl')):
        seed = int(f.split('_s')[-1].split('.')[0])
        res = pickle.load(open(f, 'rb'))
        allS[seed] = per_seed(res)
        print('seed', seed, json.dumps({k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in allS[seed]['main'].items()}, indent=0)[:3000], flush=True)
    json.dump(allS, open(f'{out}/summary.json', 'w'), default=float)
