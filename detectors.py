"""Eye-specific anytime-valid e-detector (AFTERGLOW) and comparison detectors.

Every detector consumes the per-session encoder outputs of one cohort and
returns, for every operated eye, the alarm history. Ground truth is used only
by evaluate()."""
import numpy as np
import cohort as C

NU_MIN = 2.0
B_BASE = 3


def mix_calibrator(p):
    """Mixture of power calibrators kappa p^(kappa-1) over kappa in (0,1)."""
    p = np.clip(p, 1e-12, 1 - 1e-9)
    lp = np.log(p)
    return (1 - p + p * lp) / (p * lp * lp)


def eye_tables(res_k, cohort, enc, const_sig=None, gate=True):
    """Assemble per operated eye: times, estimate, sd, validity, true aoi,
    and the fellow-eye stream for unilateral cases."""
    eye, t = res_k['eye'], res_k['t']
    mu, sg, nu = res_k['out'][enc]
    if const_sig is not None:
        sg = np.full_like(mu, const_sig)
    valid = nu >= NU_MIN if gate else np.ones(len(mu), bool)
    order = np.lexsort((t, eye))
    tabs = {}
    starts = np.searchsorted(eye[order], np.arange(cohort['E']))
    ends = np.searchsorted(eye[order], np.arange(cohort['E']), side='right')
    for e in np.where(cohort['op'])[0]:
        o = order[starts[e]:ends[e]]
        f = e ^ 1
        of = order[starts[f]:ends[f]]
        # rows of both eyes come from the same sessions; align by time
        tf = dict(zip(np.round(t[of], 3), of))
        fo = np.array([tf.get(round(x, 3), -1) for x in t[o]])
        tabs[e] = dict(t=t[o], mu=mu[o], sg=sg[o], valid=valid[o], aoi=res_k['aoi'][o],
                       fmu=np.where(fo >= 0, mu[fo], np.nan), fsg=np.where(fo >= 0, sg[fo], np.nan),
                       fvalid=np.where(fo >= 0, valid[fo], False), uni=bool(cohort['uni'][cohort['inf'][e]]))
    return tabs


class EyeScorer:
    """Sequential eye-specific scoring. The first B valid sessions (and the first B
    after every reset) form the baseline; later valid sessions get a score."""
    def __init__(self, tab, fellow=False, eye_ref=True):
        self.use_f = fellow and tab['uni']
        self.v = tab['valid'] & (tab['fvalid'] if self.use_f else True)
        self.d = tab['mu'] - (tab['fmu'] if self.use_f else 0.0)
        self.s2 = tab['sg'] ** 2 + ((tab['fsg'] ** 2) if self.use_f else 0.0)
        self.eye_ref = eye_ref
        self.reset()

    def reset(self):
        self.base = []
        self.b = None

    def step(self, j):
        """Returns the score of session j, or None (invalid or part of the baseline)."""
        if not self.v[j]:
            return None
        if not self.eye_ref:
            return self.d[j] / np.sqrt(self.s2[j])
        if self.b is None:
            self.base.append(j)
            if len(self.base) == B_BASE:
                bi = np.array(self.base)
                self.b = np.median(self.d[bi]); self.sb2 = np.mean(self.s2[bi]) / B_BASE * 1.57
            return None
        return (self.d[j] - self.b) / np.sqrt(self.s2[j] + self.sb2)


MIN_BANK = 200


def group_keys(cohort, e, strat=True):
    """Calibration strata from most to least specific: (pigmentation, lens status,
    handset), then (pigmentation, handset), then the pooled bank."""
    if not strat:
        return [0]
    i = cohort['inf'][e]
    pig, lens, hs = int(cohort['pig'][i]), int(cohort['lens'][e]), int(cohort['hs'][i])
    return [('F', pig, lens, hs), ('P', pig, hs), 0]


def calibration_scores(tabs_cal, cohort_cal, strat=True, **kw):
    """Null score bank from calibration eyes that stayed free of VAO."""
    bank = {}
    for e, tab in tabs_cal.items():
        if cohort_cal['vao'][e]:
            continue
        sc = EyeScorer(tab, **kw)
        z = np.array([x for x in (sc.step(j) for j in range(len(tab['t']))) if x is not None])
        for g in set(group_keys(cohort_cal, e, strat) + [0]):
            bank.setdefault(g, []).append(z)
    return {g: np.sort(np.concatenate(v)) for g, v in bank.items()}


def pick_bank(bank, keys):
    for g in keys:
        if g in bank and len(bank[g]) >= MIN_BANK:
            return bank[g]
    return bank[0]


def pvalue(bank_g, z):
    n = len(bank_g)
    ge = n - np.searchsorted(bank_g, z, side='left')
    return (1 + ge) / (n + 1)


def run_edetector(tabs, cohort, bank, c=400.0, c_tele=40.0, strat=True, gap_aware=True,
                  lam_max=1.0, tau_g=7.0, lam_const=0.63, rebase=True, fellow=False, eye_ref=True):
    """Shiryaev-Roberts e-detector on conformal p-values. A true alarm ends
    monitoring; an alarm that the clinic finds clear resets the statistic and,
    with rebase=True, re-establishes the eye's baseline from the next B sessions."""
    out = {}
    for e, tab in tabs.items():
        sc = EyeScorer(tab, fellow, eye_ref)
        bk = pick_bank(bank, group_keys(cohort, e, strat))
        M, alarms, teles, armed_tele = 0.0, [], [], True
        prev_t, trace = None, []
        for j in range(len(tab['t'])):
            if not sc.v[j]:
                continue
            tj = tab['t'][j]
            zj = sc.step(j)
            if zj is None:
                prev_t = tj
                continue
            p = pvalue(bk, zj)
            gap = tj - (prev_t if prev_t is not None else tj - 7.0)
            lam = lam_max * (1 - np.exp(-gap / tau_g)) if gap_aware else lam_const
            ev = 1 - lam + lam * mix_calibrator(p)
            M = ev * (M + 1.0)
            prev_t = tj
            trace.append((tj, M))
            if M >= c_tele and armed_tele:
                teles.append(tj); armed_tele = False
            if M >= c:
                alarms.append(tj)
                if tab['aoi'][j] >= C.THETA_FA:
                    break
                M, armed_tele = 0.0, True
                if rebase:
                    sc.reset()
        out[e] = dict(alarms=alarms, teles=teles, trace=trace)
    return out


def bayes_change_prob(z, hazard=1 / 50, m0=2.0, s0=4.0):
    """Posterior probability that a mean shift has occurred, with a geometric
    change-time prior and a N(m0, s0) post-change mean (unit noise variance)."""
    n = len(z)
    pre = np.r_[0.0, np.cumsum(-0.5 * z ** 2)]
    S1 = np.cumsum(z[::-1])[::-1]
    S2 = np.cumsum((z ** 2)[::-1])[::-1]
    k = np.arange(n)
    m = n - k
    prec = m + 1 / s0
    pmn = (S1 + m0 / s0) / prec
    lm = -0.5 * S2 - 0.5 * m0 ** 2 / s0 + 0.5 * prec * pmn ** 2 - 0.5 * np.log(s0 * prec)
    lw = np.r_[pre[n] + n * np.log(1 - hazard), pre[k] + k * np.log(1 - hazard) + np.log(hazard) + lm]
    lw -= lw.max()
    w = np.exp(lw)
    return 1 - w[0] / w.sum()


def run_stat_detector(tabs, kind, h, k=0.5, w=0.3, rebase=True, fellow=False, eye_ref=True):
    """CUSUM / EWMA / Bayesian change posterior / absolute-threshold rules with threshold h."""
    out = {}
    for e, tab in tabs.items():
        alarms = []
        if kind in ('thr', 'thr2'):
            v = tab['valid']
            run = 0
            for j in np.where(v)[0]:
                run = run + 1 if tab['mu'][j] >= h else 0
                if run >= (2 if kind == 'thr2' else 1):
                    alarms.append(tab['t'][j])
                    if tab['aoi'][j] >= C.THETA_FA:
                        break
                    run = 0
            out[e] = dict(alarms=alarms, teles=[])
            continue
        sc = EyeScorer(tab, fellow, eye_ref)
        S, zs = 0.0, []
        for j in range(len(tab['t'])):
            zj = sc.step(j)
            if zj is None:
                continue
            if kind == 'cusum':
                S = max(0.0, S + zj - k); fire = S >= h
            elif kind == 'ewma':
                S = (1 - w) * S + w * zj; fire = S >= h
            else:
                zs.append(zj)
                S = bayes_change_prob(np.array(zs)); fire = S >= h
            if fire:
                alarms.append(tab['t'][j])
                if tab['aoi'][j] >= C.THETA_FA:
                    break
                S, zs = 0.0, []
                if rebase:
                    sc.reset()
        out[e] = dict(alarms=alarms, teles=[])
    return out


def evaluate(det, tabs, cohort, clinic=False):
    """Detection delay (days from crossing THETA_SIG), sensitivity, and false
    alarms per eye-year of null exposure (true AOI < THETA_FA)."""
    rows, pe = [], []
    fa, expo, tele, recap, rexpo, nulls = 0, 0.0, 0, 0, 0.0, 0
    for e, tab in tabs.items():
        tc = cohort['tc'][e]
        al = det[e]['alarms'] if det is not None else []
        tv = tab['t']
        # first time true AOI reaches THETA_FA (end of null exposure)
        hi = np.where(tab['aoi'] >= C.THETA_FA)[0]
        t_fa = tv[hi[0]] if len(hi) else C.HORIZON
        start = tv[tab['valid']][B_BASE - 1] if tab['valid'].sum() >= B_BASE else tv[0]
        true_alarm = np.inf
        fa0 = fa
        for a in al:
            j = np.argmin(np.abs(tv - a))
            if tab['aoi'][j] >= C.THETA_FA:
                true_alarm = a; break
            fa += 1
        end_null = min(t_fa, true_alarm, C.HORIZON)
        expo += max(0.0, end_null - start) / 365.0
        vt = tv[tab['valid']]
        nulls += int(((vt > start) & (vt < end_null)).sum())
        if det is not None:
            tele += len(det[e].get('teles', []))
        recap += int((~tab['valid']).sum()); rexpo += (tv[-1] - tv[0]) / 365.0
        day = true_alarm
        if clinic:
            cd = C.clinic_detection_day(cohort, np.array([e]))[0]
            day = min(day, cd) if det is not None else cd
        rows.append((e, tc, day))
        pe.append((e, fa - fa0, max(0.0, end_null - start) / 365.0, tc, day))
    rows = np.array(rows)
    cross = np.isfinite(rows[:, 1])
    delay = rows[cross, 2] - rows[cross, 1]
    det_ok = np.isfinite(delay)
    capped = np.where(det_ok, delay, C.HORIZON - rows[cross, 1])
    return dict(n_cross=int(cross.sum()), sens=float(det_ok.mean()) if cross.any() else np.nan,
                med_delay=float(np.median(np.where(det_ok, delay, np.inf))) if cross.any() else np.nan,
                mean_delay_det=float(delay[det_ok].mean()) if det_ok.any() else np.nan,
                early=float((delay[det_ok] < 0).mean()) if det_ok.any() else np.nan,
                fa_rate=fa / max(expo, 1e-9), fa=fa, expo=expo, arl=nulls / max(fa, 1), null_sessions=nulls, tele_rate=tele / max(rexpo, 1e-9),
                recap_rate=recap / max(rexpo, 1e-9), eyes=rows[cross, 0].astype(int), delay=delay, capped=capped, pe=np.array(pe))


def calibrate_threshold(tabs_cal, cohort_cal, kind, target=0.10, lo=0.0, hi=30.0, iters=22, **kw):
    """Bisection on threshold so that calibration false-alarm rate matches target."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        r = evaluate(run_stat_detector(tabs_cal, kind, mid, **kw), tabs_cal, cohort_cal)['fa_rate']
        if r > target:
            lo = mid
        else:
            hi = mid
    return hi
