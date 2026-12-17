"""Validity of the conformal p-values on stable test eyes.

For operated test eyes that never develop VAO, every post-baseline valid session
is a null session. Under exchangeability with the calibration bank, its p-value
is super-uniform: P(p <= a) <= a. This script measures the empirical rejection
rates at a = 0.05 and 0.01 and the Kolmogorov-Smirnov distance to the uniform
law, with stratum-conditional and pooled banks, by pigmentation and handset.
Usage: python calib.py RESULTS_DIR
"""
import sys, glob, pickle, json
import numpy as np
import detectors as D

PIG = {0: 'light', 1: 'medium', 2: 'dark'}


def null_pvalues(res, strat):
    co_c, co_t = res['cohorts']['cal'], res['cohorts']['test']
    tc = D.eye_tables(res['cal'], co_c, 'FULL')
    tt = D.eye_tables(res['test'], co_t, 'FULL')
    bank = D.calibration_scores(tc, co_c, strat=strat)
    rows = []
    for e, tab in tt.items():
        if co_t['vao'][e]:
            continue
        sc = D.EyeScorer(tab)
        bk = D.pick_bank(bank, D.group_keys(co_t, e, strat))
        i = co_t['inf'][e]
        for j in range(len(tab['t'])):
            z = sc.step(j)
            if z is None:
                continue
            rows.append((D.pvalue(bk, z), int(co_t['pig'][i]), int(co_t['hs'][i])))
    return np.array(rows)


def summary(p):
    p = np.sort(p)
    n = len(p)
    ks = np.max(np.maximum(np.arange(1, n + 1) / n - p, p - np.arange(n) / n)) if n else np.nan
    return dict(n=int(n), r05=float(np.mean(p <= 0.05)), r01=float(np.mean(p <= 0.01)), ks=float(ks))


def main(out):
    acc = {'strat': [], 'pooled': []}
    for f in sorted(glob.glob(f'{out}/run_s*.pkl')):
        res = pickle.load(open(f, 'rb'))
        for k in acc:
            acc[k].append(null_pvalues(res, k == 'strat'))
        print('done', f, flush=True)
    R = {}
    grid = np.linspace(0, 0.2, 81)
    for k, lst in acc.items():
        for gname, sel in [('all', lambda a: np.ones(len(a), bool))] + \
                [(PIG[g], (lambda g: lambda a: a[:, 1] == g)(g)) for g in range(3)] + \
                [('handset %d' % h, (lambda h: lambda a: a[:, 2] == h)(h)) for h in range(3)]:
            per = [summary(a[sel(a), 0]) for a in lst]
            R[f'{k}|{gname}'] = {m: [float(np.mean([s[m] for s in per])), float(np.std([s[m] for s in per]))] for m in ('n', 'r05', 'r01', 'ks')}
            pooled_p = np.concatenate([a[sel(a), 0] for a in lst])
            R[f'{k}|{gname}']['ecdf'] = [float(np.mean(pooled_p <= g)) for g in grid]
    R['grid'] = grid.tolist()
    json.dump(R, open(f'{out}/calib.json', 'w'))
    for k in sorted(R):
        if k != 'grid':
            print(k, {m: round(R[k][m][0], 4) for m in ('n', 'r05', 'r01', 'ks')})


if __name__ == '__main__':
    main(sys.argv[1])
