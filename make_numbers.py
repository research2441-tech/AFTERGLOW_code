"""Aggregate all results into numbers.json for the manuscript (means, SDs, CIs, tests)."""
import json, glob, pickle, time, os
import numpy as np
from scipy.stats import wilcoxon
import torch
import encoder as E
import cohort as C

import sys
OUT = sys.argv[1] if len(sys.argv) > 1 else 'results'


def ms(x, d=3):
    x = np.asarray(x, float)
    return f'{x.mean():.{d}f} ± {x.std():.{d}f}'


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj


def main():
    S = json.load(open(f'{OUT}/summary.json'))
    seeds = sorted(S, key=int)
    N = {'seeds': len(seeds)}
    # ---------- estimation ----------
    est = {}
    for enc in ['E1_cnn', 'E2_res', 'E3_dr', 'A1_nopre', 'E4_nogate', 'FULL']:
        est[enc] = {k: [S[s]['est'][enc][k] for s in seeds] for k in S[seeds[0]]['est'][enc]}
    N['est'] = {e: {k: (float(np.mean(v)), float(np.std(v))) for k, v in d.items()} for e, d in est.items()}
    # ---------- main ----------
    methods = list(S[seeds[0]]['main'].keys())
    N['main'] = {m: {k: (float(np.mean([S[s]['main'][m][k] for s in seeds])), float(np.std([S[s]['main'][m][k] for s in seeds])))
                     for k in ('sens', 'med_delay', 'mean_delay_det', 'early', 'fa_rate', 'tele_rate', 'recap_rate', 'arl')} for m in methods}
    # pooled per-eye paired tests on capped delays
    def pooled(m):
        d = {}
        for s in seeds:
            eyes, cap = S[s]['delays'][m]
            for e, c in zip(eyes, cap):
                d[(s, e)] = c
        return d
    ref = pooled('AFTERGLOW')
    tests = {}
    comps = ['Clinic 3-monthly', 'Threshold', 'Threshold x2', 'CUSUM', 'EWMA', 'Bayesian CPD', 'Conformal martingale']
    ps = []
    for m in comps:
        o = pooled(m); keys = sorted(set(ref) & set(o))
        a = np.array([ref[k] for k in keys]); b = np.array([o[k] for k in keys])
        diff = a - b
        nz = diff[diff != 0]
        st = wilcoxon(a, b, zero_method='wilcox')
        # matched-pairs rank-biserial correlation
        r = np.argsort(np.argsort(np.abs(nz))) + 1
        rbc = (r[nz > 0].sum() - r[nz < 0].sum()) / r.sum() if len(nz) else 0.0
        tests[m] = dict(n=len(keys), med_diff=float(np.median(diff)), p=float(st.pvalue), rbc=float(rbc))
        ps.append(st.pvalue)
    for m, pa in zip(comps, holm(np.array(ps))):
        tests[m]['p_holm'] = float(pa)
    # AFTERGLOW+clinic vs clinic
    a = pooled('AFTERGLOW+clinic'); b = pooled('Clinic 3-monthly'); keys = sorted(set(a) & set(b))
    aa = np.array([a[k] for k in keys]); bb = np.array([b[k] for k in keys]); st = wilcoxon(aa, bb)
    nz = (aa - bb)[(aa - bb) != 0]; r = np.argsort(np.argsort(np.abs(nz))) + 1
    tests['combined_vs_clinic'] = dict(n=len(keys), med_diff=float(np.median(aa - bb)), p=float(st.pvalue),
                                       rbc=float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()))
    N['tests'] = tests
    # bootstrap CIs over infants (within seeds) for FAR and median delay
    rng = np.random.default_rng(0)
    boot = {}
    for m in ['AFTERGLOW', 'AFTERGLOW+clinic', 'Clinic 3-monthly', 'CUSUM']:
        pes = {s: np.array(S[s]['pe'][m], float) for s in seeds}
        infs = {s: pes[s][:, 0].astype(int) // 2 for s in seeds}
        far, med = [], []
        for b in range(2000):
            fa = ex = 0.0; dl = []
            for s in seeds:
                u = np.unique(infs[s]); pick = rng.choice(u, len(u))
                cnt = np.bincount(np.searchsorted(u, pick), minlength=len(u))
                w = cnt[np.searchsorted(u, infs[s])]
                pe = pes[s]
                fa += (w * pe[:, 1]).sum(); ex += (w * pe[:, 2]).sum()
                cr = np.isfinite(pe[:, 3])
                d = pe[cr, 4] - pe[cr, 3]
                dl.append(np.repeat(d, w[cr]))
            far.append(fa / ex); med.append(np.median(np.concatenate(dl)))
        boot[m] = dict(far=(float(np.percentile(far, 2.5)), float(np.percentile(far, 97.5))),
                       med=(float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))))
        # pooled point estimates
        fa = sum(pes[s][:, 1].sum() for s in seeds); ex = sum(pes[s][:, 2].sum() for s in seeds)
        dl = np.concatenate([pes[s][np.isfinite(pes[s][:, 3]), 4] - pes[s][np.isfinite(pes[s][:, 3]), 3] for s in seeds])
        boot[m]['far_pooled'] = float(fa / ex); boot[m]['med_pooled'] = float(np.median(dl))
    N['boot'] = boot
    # ---------- encoders under detector, ablations, subgroups ----------
    N['enc'] = {m: {k: (float(np.mean([S[s]['enc'][m][k] for s in seeds])), float(np.std([S[s]['enc'][m][k] for s in seeds]))) for k in ('sens', 'med_delay', 'fa_rate')}
                for m in S[seeds[0]]['enc']}
    N['abl'] = {m: {k: (float(np.mean([S[s]['abl'][m][k] for s in seeds])), float(np.std([S[s]['abl'][m][k] for s in seeds]))) for k in ('sens', 'med_delay', 'fa_rate', 'arl')}
                for m in S[seeds[0]]['abl']}
    N['sub'] = {m: {k: (float(np.mean([S[s]['sub'][m][k] for s in seeds])), float(np.std([S[s]['sub'][m][k] for s in seeds]))) for k in ('sens', 'med_delay', 'fa_rate', 'n_cross')}
                for m in S[seeds[0]]['sub']}
    # ---------- guarantee check across thresholds (pooled over seeds) ----------
    guar = []
    cs = [p[3] for p in S[seeds[0]]['curve']['AFTERGLOW']]
    for i, c in enumerate(cs):
        ns = sum(S[s]['curve']['AFTERGLOW'][i][4] for s in seeds); fa = sum(S[s]['curve']['AFTERGLOW'][i][5] for s in seeds)
        guar.append(dict(c=c, arl=ns / max(fa, 1), fa_events=fa, far=float(np.mean([S[s]['curve']['AFTERGLOW'][i][0] for s in seeds])),
                         med=float(np.nanmean([S[s]['curve']['AFTERGLOW'][i][1] if np.isfinite(S[s]['curve']['AFTERGLOW'][i][1]) else np.nan for s in seeds])),
                         sens=float(np.mean([S[s]['curve']['AFTERGLOW'][i][2] for s in seeds]))))
    N['guar'] = guar
    curves = {}
    for name in ['AFTERGLOW', 'CUSUM', 'EWMA', 'Bayesian CPD']:
        pts = np.array([[p[:3] for p in S[s]['curve'][name]] for s in seeds], float)
        md = np.where(np.isfinite(pts[:, :, 1]), pts[:, :, 1], np.nan)
        curves[name] = dict(far=pts[:, :, 0].mean(0).tolist(), med=np.nanmean(md, 0).tolist(), sens=pts[:, :, 2].mean(0).tolist())
    N['curves'] = curves
    N['build'] = [(m, {k: (float(np.mean([S[s]['build'][m][k] for s in seeds])), float(np.std([S[s]['build'][m][k] for s in seeds]))) for k in ('sens', 'med_delay', 'fa_rate')})
                  for m in S[seeds[0]]['build']]
    N['sens'] = {m: {k: (float(np.mean([S[s]['sens'][m][k] for s in seeds])), float(np.std([S[s]['sens'][m][k] for s in seeds]))) for k in ('sens', 'med_delay', 'fa_rate')}
                 for m in S[seeds[0]]['sens']}
    tl = [S[s]['tele'] for s in seeds]
    N['tele'] = dict(frac=float(np.sum([t['with_tele'] for t in tl]) / max(1, np.sum([t['n_true'] for t in tl]))),
                     lead_ref=float(np.nanmean([t['lead_ref'] for t in tl])), tele_vs_cross=float(np.nanmean([t['tele_vs_cross'] for t in tl])))
    md = np.array([S[s]['miss']['miss'][0] for s in seeds if S[s]['miss']['miss'][0] is not None]); dt = np.array([S[s]['miss']['det'][0] for s in seeds])
    spread = {}
    for mth in ('AFTERGLOW', 'CUSUM', 'EWMA', 'Bayesian CPD'):
        sh, rep = [], []
        for sd in seeds:
            fa = np.array(S[sd]['pe'][mth], float)[:, 1]
            sh.append(float((fa > 0).mean())); rep.append(float((fa >= 2).sum() / max((fa > 0).sum(), 1)))
        spread[mth] = dict(share=[float(np.mean(sh)), float(np.std(sh))], repeat=[float(np.mean(rep)), float(np.std(rep))])
    N['fa_spread'] = spread
    N['miss'] = dict(miss=md.mean(0).tolist(), det=dt.mean(0).tolist(), n_miss=int(sum(S[s]['miss']['miss'][1] for s in seeds)), n_det=int(sum(S[s]['miss']['det'][1] for s in seeds)))
    # ---------- delay by progression speed ----------
    bins = [(15, 30), (30, 45), (45, 60)]
    sp = {m: {str(b): [] for b in bins} for m in ['AFTERGLOW', 'AFTERGLOW+clinic', 'Clinic 3-monthly']}
    for s in seeds:
        res = pickle.load(open(f'{OUT}/run_s{s}.pkl', 'rb')); co = res['cohorts']['test']
        for m in sp:
            pe = np.array(S[s]['pe'][m], float)
            for e, fa, ex, tc, day in pe:
                if not np.isfinite(tc):
                    continue
                tau = co['tau'][int(e)]
                for b in bins:
                    if b[0] <= tau < b[1]:
                        sp[m][str(b)].append(min(day - tc, 365 - tc) if np.isfinite(day) else 365 - tc)
        del res
    N['speed'] = {m: {b: dict(med=float(np.median(v)), n=len(v)) for b, v in d.items()} for m, d in sp.items()}
    # ---------- cohorts ----------
    rows = {}
    for s in seeds:
        res = pickle.load(open(f'{OUT}/run_s{s}.pkl', 'rb'))
        for k in ('ft', 'cal', 'test'):
            c = res['cohorts'][k]
            n = len(c['uni']); op = c['op']
            r = rows.setdefault(k, {})
            r.setdefault('infants', []).append(n)
            r.setdefault('op_eyes', []).append(op.sum())
            r.setdefault('uni', []).append(100 * c['uni'].mean())
            r.setdefault('iol', []).append(100 * (c['lens'][op] == 1).mean())
            r.setdefault('vao', []).append(100 * c['vao'][op].mean())
            r.setdefault('cross', []).append(np.isfinite(c['tc'][op]).sum())
            r.setdefault('sess', []).append(len(c['s_t']))
            r.setdefault('spy', []).append(len(c['s_t']) / n / (351 / 365))
            r.setdefault('clinic', []).append(100 * c['attend'][:, 1:].mean())
            if k in ('cal', 'test'):
                rk = res[k]
                r.setdefault('retake', []).append(100 * rk['retake'].sum() / 2 / len(c['s_t']))
        del res
    N['cohort'] = {k: {kk: (float(np.mean(v)), float(np.std(v))) for kk, v in r.items()} for k, r in rows.items()}
    # ---------- zero-shot MAE and efficiency ----------
    d = np.load(f'{OUT}/test_frames_sample_s0.npz')
    res0 = pickle.load(open(f'{OUT}/run_s0.pkl', 'rb'))
    op = res0['cohorts']['test']['op'][d['eye']]
    m = E.SessionModel('cnn', 'gate', True); m.load_state_dict(torch.load(f'{OUT}/pre_FULL_s0.pt'))
    mu, _, _ = E.predict(m, d['X'][op])
    N['zeroshot_mae'] = float(np.abs(mu - d['aoi'][op]).mean())
    eff = {}
    x = torch.zeros(1, 6, 1, 32, 32)
    for name, spec in [('FULL', ('cnn', 'gate', True)), ('E2_res', ('res', 'mean', False))]:
        mm = E.SessionModel(*spec); mm.eval()
        params = sum(p.numel() for p in mm.parameters()); macs = E.count_macs(mm)
        torch.set_num_threads(1)
        with torch.no_grad():
            for _ in range(20):
                mm(x)
            t0 = time.perf_counter(); n = 300
            for _ in range(n):
                mm(x)
            lat = (time.perf_counter() - t0) / n * 1000
        torch.set_num_threads(2)
        torch.save(mm.state_dict(), '/tmp/m.pt'); size = os.path.getsize('/tmp/m.pt') / 1024
        eff[name] = dict(params=params, macs=macs, lat_ms=lat, size_kb=size)
    # detector cost per session
    import detectors as D
    bank = np.sort(np.random.default_rng(0).normal(size=5000))
    t0 = time.perf_counter(); M = 0.0
    for i in range(20000):
        p = D.pvalue(bank, 1.0); ev = 1 - 0.6 + 0.6 * D.mix_calibrator(p); M = ev * (M + 1)
    eff['detector_us'] = (time.perf_counter() - t0) / 20000 * 1e6
    N['eff'] = eff
    if os.path.exists(f'{OUT}/robust_s0.json'):
        N['robust'] = json.load(open(f'{OUT}/robust_s0.json'))
    if os.path.exists(f'{OUT}/fa_sources.json'):
        N['fa_sources'] = json.load(open(f'{OUT}/fa_sources.json'))
    if os.path.exists(f'{OUT}/calib.json'):
        N['calib'] = {k: v for k, v in json.load(open(f'{OUT}/calib.json')).items() if k != 'grid'}
    json.dump(N, open(f'{OUT}/numbers.json', 'w'), indent=1, default=float)
    print(json.dumps({k: N[k] for k in ('main', 'tests', 'boot', 'zeroshot_mae', 'eff')}, indent=1, default=float)[:6000])


if __name__ == '__main__':
    main()
