"""Result figures (grayscale) from summary.json, robust_s0.json and run_s0.pkl."""
import json, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cohort as C
import detectors as D
import analyze as A

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'legend.frameon': False, 'axes.labelsize': 7,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5})
STY = {'AFTERGLOW': dict(color='black', ls='-', lw=1.4),
       'AFTERGLOW+clinic': dict(color='black', ls=(0, (1, 1)), lw=1.3),
       'Clinic 3-monthly': dict(color='#7F7F7F', ls='-', lw=1.2),
       'CUSUM': dict(color='#4D4D4D', ls='--', lw=1.0),
       'EWMA': dict(color='#4D4D4D', ls='-.', lw=1.0),
       'Bayesian CPD': dict(color='#A6A6A6', ls='--', lw=1.0),
       'Conformal martingale': dict(color='#A6A6A6', ls=':', lw=1.2)}


def load(out='results'):
    S = json.load(open(f'{out}/summary.json'))
    return S


def fig_trajectories(path, out='results'):
    res = pickle.load(open(f'{out}/run_s0.pkl', 'rb'))
    co = res['cohorts']['test']
    det, tt = A.ag_config(res)
    # pick a detected VAO eye, a slowly progressing eye and a stable eye with peripheral change
    # (a) detected VAO eye whose delay is closest to the median delay; (b) a stable eye
    # with benign peripheral reproliferation drawn at random (fixed seed)
    ev = D.evaluate(det, tt, co)
    det_ok = np.isfinite(ev['delay'])
    med = np.median(ev['delay'][det_ok])
    ea = int(ev['eyes'][det_ok][np.argmin(np.abs(ev['delay'][det_ok] - med))])
    cand_s = [e for e in tt if not co['vao'][e] and co['benign'][e] and co['pmax'][e] > 0.5 and co['tb'][e] < 150]
    eb = int(np.random.default_rng(5).choice(cand_s))
    eyes = [ea, eb]
    fig, axs = plt.subplots(2, 2, figsize=(3.45, 2.55), sharex=True, gridspec_kw=dict(height_ratios=[1, 1]))
    for col, e in enumerate(eyes):
        tab = tt[e]
        tg = np.linspace(14, 365, 400)
        a0, a1 = axs[0, col], axs[1, col]
        a0.plot(tg, C.aoi_at(co, np.full(len(tg), e), tg), color='black', lw=1.1, label='true AOI')
        v = tab['valid']
        a0.plot(tab['t'][v], tab['mu'][v], 'o', ms=2.0, mfc='white', mec='#4D4D4D', mew=0.6, label='estimate $\\mu$')
        a0.plot(tab['t'][~v], tab['mu'][~v], 'x', ms=2.5, color='#A6A6A6', mew=0.6, label='recapture')
        a0.axhline(C.THETA_SIG, color='#7F7F7F', lw=0.6, ls='--')
        a0.set_ylim(-0.02, 0.9)
        tr = np.array(det[e]['trace']) if det[e]['trace'] else np.zeros((0, 2))
        if len(tr):
            a1.step(tr[:, 0], np.log10(1 + tr[:, 1]), where='post', color='black', lw=1.0)
        a1.axhline(np.log10(1 + 400), color='black', lw=0.6, ls='--')
        a1.axhline(np.log10(1 + 40), color='#7F7F7F', lw=0.6, ls=':')
        a1.set_ylim(0, 3.3)
        if np.isfinite(co['tc'][e]):
            for ax in (a0, a1):
                ax.axvline(co['tc'][e], color='#7F7F7F', lw=0.6)
        for al in det[e]['alarms']:
            a1.plot([al], [np.log10(401)], marker='v', color='black', ms=4)
        a1.set_xlabel('Days after surgery')
        a0.set_title(['(a) eye with VAO (median delay)', '(b) stable eye, peripheral change'][col], fontsize=7, pad=3)
    axs[0, 0].set_ylabel('AOI')
    axs[1, 0].set_ylabel('$\\log_{10}(1+M)$')
    axs[1, 1].text(360, np.log10(401) + 0.08, '$c$', ha='right', va='bottom', fontsize=6.5)
    axs[1, 1].text(360, np.log10(41) + 0.08, '$c/10$', ha='right', va='bottom', fontsize=6.5, color='#4D4D4D')
    axs[0, 1].text(360, C.THETA_SIG + 0.02, '$\\theta_{\\mathrm{sig}}$', ha='right', va='bottom', fontsize=6.5, color='#4D4D4D')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=6.3, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.2)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.93, bottom=0.22, wspace=0.18, hspace=0.12)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_delay_ecdf(path, S):
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    grid = np.arange(-40, 241)
    for name in ['AFTERGLOW+clinic', 'AFTERGLOW', 'Clinic 3-monthly', 'CUSUM', 'EWMA', 'Bayesian CPD', 'Conformal martingale']:
        curves = []
        for s in S.values():
            pe = np.array(s['pe'][name])
            cross = np.isfinite(pe[:, 3])
            d = pe[cross, 4] - pe[cross, 3]
            curves.append([(d <= g).mean() for g in grid])
        c = np.array(curves)
        ax.plot(grid, c.mean(0), label=name, **STY[name])
    ax.set_xlim(-40, 240); ax.set_ylim(0, 1.0)
    ax.set_xlabel('Delay after AOI crosses $\\theta_{\\mathrm{sig}}$ (days)')
    ax.set_ylabel('Fraction of VAO eyes referred')
    ax.axvline(0, color='#BFBFBF', lw=0.5)
    ax.grid(axis='y', color='#E0E0E0', lw=0.4)
    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=6.2, handlelength=2.2)
    fig.subplots_adjust(left=0.13, right=0.62, top=0.97, bottom=0.17)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_operating(path, S):
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    seeds = list(S.values())
    def mean_curve(name):
        pts = np.array([s['curve'][name] for s in seeds], dtype=float)  # seeds x points x 3or4
        fa = pts[:, :, 0].mean(0); md = np.where(np.isfinite(pts[:, :, 1]), pts[:, :, 1], np.nan)
        return fa, np.nanmean(md, 0)
    for name, mk in [('AFTERGLOW', 'o'), ('CUSUM', 's'), ('EWMA', '^'), ('Bayesian CPD', 'D')]:
        fa, md = mean_curve(name)
        ok = np.isfinite(md) & (fa > 0.004)
        st = dict(STY[name]); st['lw'] = 1.0
        ax.plot(fa[ok], md[ok], marker=mk, ms=2.6, mfc='white', label=name, **st)
    fa_c = np.mean([s['main']['AFTERGLOW']['fa_rate'] for s in seeds]); md_c = np.mean([s['main']['AFTERGLOW']['med_delay'] for s in seeds])
    ax.plot([fa_c], [md_c], marker='*', ms=7, color='black', zorder=5, ls='none')
    ax.annotate('$c=400$', (fa_c, md_c), xytext=(-34, -24), textcoords='offset points', fontsize=6.3, arrowprops=dict(arrowstyle='-', lw=0.5))
    ax.set_xscale('log'); ax.set_xlim(0.01, 3)
    ax.set_ylim(0, 130)
    ax.set_xlabel('False alarms per eye-year (log scale)')
    ax.set_ylabel('Median delay (days)')
    ax.grid(color='#E8E8E8', lw=0.4)
    ax.legend(loc='upper right', fontsize=6.2, handlelength=2.2)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.97, bottom=0.17)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_ablation(path, S):
    names = list(next(iter(S.values()))['abl'].keys())
    md = np.array([[s['abl'][n]['med_delay'] for n in names] for s in S.values()], float)
    fa = np.array([[s['abl'][n]['fa_rate'] for n in names] for s in S.values()], float)
    n_inf = (~np.isfinite(md)).sum(0)
    md = np.where(np.isfinite(md), md, 365)
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.35), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, M, lab in [(axs[0], md, 'Median delay (days)'), (axs[1], fa, 'False alarms per eye-year')]:
        m, sd = M.mean(0), M.std(0)
        cols = ['black'] + ['#A6A6A6'] * (len(names) - 1)
        ax.barh(y, m, xerr=sd, color=cols, edgecolor='black', lw=0.4, height=0.62, error_kw=dict(lw=0.6, capsize=1.5))
        ax.axvline(m[0], color='black', lw=0.5, ls=':')
        ax.set_xlabel(lab)
        ax.grid(axis='x', color='#E8E8E8', lw=0.4)
    axs[0].set_yticks(y); axs[0].set_yticklabels([n.replace('w/o ', 'w/o ').replace('stratum-conditional calibration', 'stratum calibration').replace('heteroscedastic variance', 'variance head').replace('physics pretraining', 'renderer pretraining') for n in names], fontsize=6.1)
    XL = 160
    axs[0].set_xlim(0, XL); axs[0].set_xticks([0, 50, 100, 150])
    for yi, mv, k in zip(y, md.mean(0), n_inf):
        if mv > XL:
            axs[0].text(XL - 3, yi, ('>1 yr in %d/%d seeds' % (k, md.shape[0])) if k else '%.0f' % mv, ha='right', va='center', fontsize=5.4, color='black')
    axs[1].set_xlim(0, max(0.25, (fa.mean(0) + fa.std(0)).max() * 1.08)); axs[1].set_xticks([0, 0.1, 0.2])
    fig.subplots_adjust(left=0.40, right=0.98, top=0.97, bottom=0.17, wspace=0.14)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_adherence(path, R):
    ad = R['adherence']
    ks = sorted(ad, key=float)
    spy = [ad[k]['sessions_per_year'] for k in ks]
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.85))
    for name, key, mk in [('AFTERGLOW (gap-aware)', 'gap_aware', 'o'), ('Constant bet', 'constant', 's'), ('CUSUM (calibrated)', 'cusum', '^')]:
        st = {'gap_aware': STY['AFTERGLOW'], 'constant': dict(color='#7F7F7F', ls='--', lw=1.0), 'cusum': STY['CUSUM']}[key]
        axs[0].plot(spy, [ad[k][key]['fa_rate'] for k in ks], marker=mk, ms=2.8, mfc='white', label=name, **st)
        axs[1].plot(spy, [ad[k][key]['med_delay'] if np.isfinite(ad[k][key]['med_delay']) else np.nan for k in ks], marker=mk, ms=2.8, mfc='white', **st)
    for ax in axs:
        ax.set_xscale('log'); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels(['10', '20', '50', '100'])
        ax.set_xlabel('Sessions per eye-year'); ax.grid(color='#E8E8E8', lw=0.4)
    axs[0].set_ylabel('False alarms per eye-year'); axs[1].set_ylabel('Median delay (days)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=6.0, bbox_to_anchor=(0.5, -0.01), handlelength=2.0, columnspacing=1.0)
    fig.subplots_adjust(left=0.12, right=0.965, top=0.96, bottom=0.36, wspace=0.42)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_estimation(path, S, out='results'):
    res = pickle.load(open(f'{out}/run_s0.pkl', 'rb'))
    rk = res['test']; co = res['cohorts']['test']
    op = co['op'][rk['eye']]
    y = rk['aoi'][op]
    bins = np.linspace(0, 0.85, 11); mid = 0.5 * (bins[1:] + bins[:-1])
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.85))
    for enc, lab, st, mk in [('E1_cnn', 'CNN-T', dict(color='#A6A6A6', ls='--'), 's'), ('E3_dr', 'DR-T', dict(color='#7F7F7F', ls='-.'), '^'),
                             ('FULL', 'AFTERGLOW', dict(color='black', ls='-'), 'o')]:
        mu = rk['out'][enc][0][op]
        idx = np.digitize(y, bins) - 1
        m = [mu[idx == i].mean() if (idx == i).sum() > 20 else np.nan for i in range(len(mid))]
        axs[0].plot(mid, m, marker=mk, ms=2.6, mfc='white', lw=1.0, label=lab, **st)
    axs[0].plot([0, 0.85], [0, 0.85], color='#BFBFBF', lw=0.6)
    axs[0].set_xlabel('True AOI'); axs[0].set_ylabel('Mean estimate')
    axs[0].set_xlim(0, 0.85); axs[0].set_ylim(0, 0.85)
    axs[0].legend(loc='upper left', fontsize=6.0, handlelength=2.0)
    encs = ['E1_cnn', 'E2_res', 'E3_dr', 'A1_nopre', 'E4_nogate', 'FULL']
    labs = ['CNN-T', 'ResNet-T', 'DR-T', 'Gate-T', 'R-NoGate', 'AFTERGLOW']
    mae = np.array([[s['est'][e]['mae'] for e in encs] for s in S.values()])
    cm = np.array([[s['est'][e]['change_mae'] for e in encs] for s in S.values()])
    x = np.arange(len(encs))
    axs[1].bar(x - 0.19, mae.mean(0), 0.36, yerr=mae.std(0), color='#BFBFBF', edgecolor='black', lw=0.4, label='absolute', error_kw=dict(lw=0.5, capsize=1.2))
    axs[1].bar(x + 0.19, cm.mean(0), 0.36, yerr=cm.std(0), color='#4D4D4D', edgecolor='black', lw=0.4, label='change', error_kw=dict(lw=0.5, capsize=1.2))
    axs[1].set_xticks(x); axs[1].set_xticklabels(labs, rotation=45, ha='right', fontsize=5.8)
    axs[1].set_ylabel('MAE of AOI'); axs[1].set_ylim(0, max(mae.max(), cm.max()) * 1.35)
    axs[1].legend(loc='upper right', fontsize=6.0, ncol=2, handlelength=1.2, columnspacing=0.8)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.96, bottom=0.30, wspace=0.40)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_subgroups(path, S):
    groups = [('light', 'Light'), ('medium', 'Medium'), ('dark', 'Dark'), ('handset 0', '8 mm'), ('handset 1', '12 mm'), ('handset 2', '18 mm')]
    seeds = list(S.values())
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.9))
    x = np.arange(len(groups))
    for ax, key, lab in [(axs[0], 'sens', 'Sensitivity'), (axs[1], 'fa_rate', 'False alarms per eye-year')]:
        for off, tag, col, nm in [(-0.19, 'pooled', '#BFBFBF', 'pooled bank'), (0.19, 'strat', '#404040', 'stratum banks')]:
            v = np.array([[s['sub'][tag + '|' + g][key] for g, _ in groups] for s in seeds])
            ax.bar(x + off, v.mean(0), 0.36, yerr=v.std(0), color=col, edgecolor='black', lw=0.4, label=nm, error_kw=dict(lw=0.5, capsize=1.2))
        ax.set_xticks(x); ax.set_xticklabels([g for _, g in groups], rotation=45, ha='right', fontsize=6)
        ax.set_ylabel(lab); ax.grid(axis='y', color='#E8E8E8', lw=0.4)
        ax.axvline(2.5, color='#7F7F7F', lw=0.5, ls=':')
    axs[0].set_ylim(0, 1.22)
    axs[0].text(1, 1.12, 'pigmentation', ha='center', fontsize=6, style='italic'); axs[0].text(4, 1.12, 'handset', ha='center', fontsize=6, style='italic')
    ym = axs[1].get_ylim()[1] * 1.22
    axs[1].set_ylim(0, ym)
    axs[1].text(1, ym * 0.92, 'pigmentation', ha='center', fontsize=6, style='italic'); axs[1].text(4, ym * 0.92, 'handset', ha='center', fontsize=6, style='italic')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, fontsize=6.2, bbox_to_anchor=(0.5, -0.01), handlelength=1.5)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.97, bottom=0.33, wspace=0.45)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_speed(path, N):
    sp = N['speed']; bins = list(sp['AFTERGLOW'].keys())
    labs = ['fast\n($\\tau_e$ 15–30 d)', 'medium\n($\\tau_e$ 30–45 d)', 'slow\n($\\tau_e$ 45–60 d)']
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    x = np.arange(len(bins))
    for off, m, col, nm in [(-0.26, 'Clinic 3-monthly', '#BFBFBF', 'Clinic review'), (0.0, 'AFTERGLOW', '#7F7F7F', 'AFTERGLOW'), (0.26, 'AFTERGLOW+clinic', '#262626', 'AFTERGLOW + clinic')]:
        v = [sp[m][b]['med'] for b in bins]
        ax.bar(x + off, v, 0.25, color=col, edgecolor='black', lw=0.4, label=nm)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi + 1.5, '%.0f' % vi, ha='center', va='bottom', fontsize=5.6)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=6.3)
    ax.set_ylabel('Median delay (days)')
    ax.set_ylim(0, max(sp[m][b]['med'] for m in sp for b in bins) * 1.45)
    ax.grid(axis='y', color='#E8E8E8', lw=0.4)
    ax.legend(loc='upper left', fontsize=6.0, ncol=3, handlelength=1.2, columnspacing=0.8)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.24)
    fig.savefig(path, dpi=600); plt.close(fig)


def fig_calibration(path, R):
    g = np.array(R['grid'])
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.85), sharey=True)
    sty = {'handset 0': dict(color='black', ls='-', lw=1.1), 'handset 1': dict(color='#7F7F7F', ls='--', lw=1.1),
           'handset 2': dict(color='black', ls=(0, (1, 1)), lw=1.2), 'dark': dict(color='#A6A6A6', ls='-', lw=1.6)}
    names = {'handset 0': '8 mm handset', 'handset 1': '12 mm handset', 'handset 2': '18 mm handset', 'dark': 'dark eyes'}
    for ax, tag, ttl in [(axs[0], 'pooled', '(a) pooled bank'), (axs[1], 'strat', '(b) stratum banks')]:
        ax.plot(g, g, color='#BFBFBF', lw=0.8, label='uniform')
        for k in ('handset 0', 'handset 1', 'handset 2', 'dark'):
            ax.plot(g, R[tag + '|' + k]['ecdf'], label=names[k], **sty[k])
        ax.set_xlim(0, 0.2); ax.set_ylim(0, 0.32); ax.set_xticks([0, 0.05, 0.10, 0.15]); ax.set_xticklabels(['0', '0.05', '0.10', '0.15'])
        ax.set_xlabel('$\\alpha$'); ax.grid(color='#EDEDED', lw=0.4)
        ax.text(0.01, 0.295, ttl, fontsize=6.3, va='top')
    axs[0].set_ylabel('$P(p \\leq \\alpha)$ on null sessions')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, fontsize=5.6, bbox_to_anchor=(0.5, -0.01), handlelength=1.6, columnspacing=0.7)
    fig.subplots_adjust(left=0.14, right=0.985, top=0.97, bottom=0.33, wspace=0.16)
    fig.savefig(path, dpi=600); plt.close(fig)


if __name__ == '__main__':
    import sys, os
    out = sys.argv[1] if len(sys.argv) > 1 else 'results'
    os.makedirs('figs', exist_ok=True)
    S = load(out)
    fig_trajectories('figs/fig3_trajectories.png', out)
    fig_delay_ecdf('figs/fig4_delay_ecdf.png', S)
    fig_operating('figs/fig5_operating.png', S)
    fig_ablation('figs/fig6_ablation.png', S)
    fig_estimation('figs/fig8_estimation.png', S, out)
    fig_subgroups('figs/fig9_subgroups.png', S)
    if os.path.exists(f'{out}/numbers.json'):
        fig_speed('figs/fig10_speed.png', json.load(open(f'{out}/numbers.json')))
    if os.path.exists(f'{out}/calib.json'):
        fig_calibration('figs/fig11_calibration.png', json.load(open(f'{out}/calib.json')))
    if os.path.exists(f'{out}/robust_s0.json'):
        fig_adherence('figs/fig7_adherence.png', json.load(open(f'{out}/robust_s0.json')))
