"""Architecture diagram and rendered examples (no experimental results needed)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import renderer as R
import target_world as W

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 7, 'axes.linewidth': 0.6})


def box(ax, x, y, w, h, text, fill='#FFFFFF', lw=0.8, ls='-', bold=False):
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.004,rounding_size=0.012',
                       fc=fill, ec='black', lw=lw, ls=ls, zorder=2)
    ax.add_patch(p)
    ax.text(x, y, text, ha='center', va='center', fontsize=6.6, zorder=3, fontweight='bold' if bold else 'normal', linespacing=1.15)
    return (x, y, w, h)


def arrow(ax, p0, p1, ls='-', text=None, toff=(0, 0), rad=0.0, lw=0.8, ha='center'):
    a = FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=7, lw=lw, ls=ls, color='black',
                        shrinkA=0, shrinkB=0, connectionstyle='arc3,rad=%g' % rad, zorder=1)
    ax.add_patch(a)
    if text:
        ax.text((p0[0] + p1[0]) / 2 + toff[0], (p0[1] + p1[1]) / 2 + toff[1], text, fontsize=5.8, ha=ha, va='center', style='italic',
                bbox=dict(fc='white', ec='none', pad=0.3), zorder=4)


def bottom(b):
    return (b[0], b[1] - b[3] / 2)


def top(b):
    return (b[0], b[1] + b[3] / 2)


def left(b):
    return (b[0] - b[2] / 2, b[1])


def right(b):
    return (b[0] + b[2] / 2, b[1])


def elbow(ax, pts, ls='-', lw=0.8):
    """Polyline with an arrow head on the last segment."""
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], color='black', lw=lw, ls=ls, zorder=1, solid_capstyle='butt')
    a = FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=7, lw=lw, ls=ls, color='black', shrinkA=0, shrinkB=0, zorder=1)
    ax.add_patch(a)


def architecture(path, L=None):
    L = L or dict(rend='(2)–(4)', pre='(7)', cal='(5)–(9)', enc='(5)–(6)', score='(8)–(9)', pv='(10)', ev='(11)–(12)', sr='(13)', act='(15)')
    fig = plt.figure(figsize=(3.45, 4.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0.04, 1.30); ax.axis('off')
    ax.add_patch(FancyBboxPatch((0.012, 0.055), 0.335, 1.225, boxstyle='round,pad=0,rounding_size=0.015', fc='#F2F2F2', ec='#7F7F7F', lw=0.6, ls='--', zorder=0))
    ax.add_patch(FancyBboxPatch((0.362, 0.055), 0.626, 1.225, boxstyle='round,pad=0,rounding_size=0.015', fc='#FFFFFF', ec='#7F7F7F', lw=0.6, ls='--', zorder=0))
    ax.text(0.18, 1.245, 'OFFLINE (once)', ha='center', fontsize=6.6, fontweight='bold')
    ax.text(0.675, 1.245, 'ONLINE (each home session)', ha='center', fontsize=6.6, fontweight='bold')
    xl, wl = 0.18, 0.29
    xr, wr = 0.575, 0.36
    H = 0.10
    ys = [1.15, 1.01, 0.87, 0.73, 0.59, 0.45, 0.31, 0.17]
    r1 = box(ax, xl, ys[0], wl, H, 'Renderer of the\noperated infant eye\nEqs. ' + L['rend'], '#E6E6E6')
    r2 = box(ax, xl, ys[1], wl, H, 'Pretraining on\nrendered sessions\nEq. ' + L['pre'], '#E6E6E6')
    r3 = box(ax, xl, ys[2], wl, H, 'Fine-tuning on\nslit-lamp-graded\nhome sessions', '#E6E6E6')
    r4 = box(ax, xl, ys[3], wl, H, 'Calibration cohort:\nstable eyes scored\nwith Eqs. ' + L['cal'], '#E6E6E6')
    r5 = box(ax, xl, ys[4], wl, H, 'Null score banks\n$\\mathcal{S}_g$ by pigmentation,\nlens and handset', '#E6E6E6')
    o1 = box(ax, xr, ys[0], wr, H, 'Parent flash video\nof the operated eye\n$K=6$ frames')
    o2 = box(ax, xr, ys[1], wr, H, 'Quality-gated encoder\noutputs $\\mu$, $s$, $\\nu$\nEqs. ' + L['enc'])
    o3 = box(ax, xr, ys[2], wr, 0.075, 'Enough usable frames?\n$\\nu \\geq \\nu_{\\min}$')
    o4 = box(ax, xr, ys[3], wr, H, 'Eye-specific score $z$\nagainst own baseline\nEq' + ('s. ' if '–' in L['score'] else '. ') + L['score'])
    o5 = box(ax, xr, ys[4], wr, H, 'Conformal p-value $p$\nagainst stratum bank\nEq. ' + L['pv'])
    o6 = box(ax, xr, ys[5], wr, H, 'Gap-aware e-value $E$\nmixture calibrator\nEqs. ' + L['ev'])
    o7 = box(ax, xr, ys[6], wr, H, 'Shiryaev–Roberts\ne-detector $M\\leftarrow E\\,(M+1)$\nEq. ' + L['sr'], '#D9D9D9')
    o8 = box(ax, xr, ys[7], wr, H, 'Action, Eq. ' + L['act'] + ': continue,\ntele-review or\nsurgical review', '#FFFFFF', lw=1.1)
    rc = box(ax, 0.885, ys[2], 0.17, 0.075, 'Recapture\nrequest', '#FFFFFF', ls='--')
    for u, v in [(r1, r2), (r2, r3), (r3, r4), (r4, r5)]:
        arrow(ax, bottom(u), top(v))
    for u, v in [(o1, o2), (o2, o3), (o4, o5), (o5, o6), (o6, o7), (o7, o8)]:
        arrow(ax, bottom(u), top(v))
    arrow(ax, bottom(o3), top(o4), text='yes', toff=(0.03, 0))
    arrow(ax, right(o3), left(rc), text='no', toff=(0, 0.022))
    # fine-tuned weights -> encoder (elbow), bank -> p-value (straight)
    xm = 0.37
    elbow(ax, [right(r3), (xm - 0.012, r3[1]), (xm - 0.012, o2[1]), left(o2)])
    ax.text(xm - 0.017, (r3[1] + o2[1]) / 2, 'weights', rotation=90, fontsize=5.6, style='italic', ha='right', va='center',
            bbox=dict(fc='white', ec='none', pad=0.2), zorder=4)
    arrow(ax, right(r5), left(o5))
    ax.text((right(r5)[0] + left(o5)[0]) / 2, r5[1] + 0.022, 'bank', fontsize=5.6, style='italic', ha='center', va='center')
    # dashed reset path: referral found clear -> M reset
    xd = xr + wr / 2 + 0.035
    elbow(ax, [right(o8), (xd, o8[1]), (xd, o7[1]), right(o7)], ls=(0, (3, 2)))
    ax.text(xd + 0.012, (o7[1] + o8[1]) / 2, 'referral\nfound clear:\nreset $M=0$', fontsize=5.5, ha='left', va='center', style='italic', linespacing=1.1)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def render_examples(path):
    rng = np.random.default_rng(11)
    a = np.array([0.0, 0.10, 0.20, 0.30, 0.45, 0.65], np.float32)
    lensR = np.array([1, 1, 2, 1, 2, 1]); rhoR = np.array([0.85, 0.62, 0.40, 0.85, 0.62, 0.40], np.float32)
    fR, aR, qR = R.render(6, 3, rng, aoi=a, lens=lensR, rho=rhoR)
    pig = np.array([0, 1, 2, 0, 1, 2]); lensS = np.array([1, 2, 1, 1, 2, 1]); hs = np.array([0, 1, 2, 1, 0, 2])
    e = W.make_eyes(6, rng, lensS, pig, hs, np.ones(6, bool))
    fS, qS, aS = W.render_sessions(e, np.arange(6), a, np.array([0, 0.6, 0, 0, 0.6, 0], np.float32), 4, rng)
    fig, axs = plt.subplots(2, 6, figsize=(3.45, 1.55))
    names = ['light', 'medium', 'dark']
    for i in range(6):
        jr = int(np.argmax(qR[i])); js = int(np.argmax(qS[i]))
        axs[0, i].imshow(fR[i, jr], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        axs[1, i].imshow(fS[i, js], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        axs[0, i].set_title('AOI %.2f' % aR[i], fontsize=6, pad=2)
        axs[0, i].set_xlabel('%s, %s' % (names[[0.85, 0.62, 0.40].index(round(float(rhoR[i]), 2))], 'IOL' if lensR[i] == 1 else 'CL'), fontsize=5.2, labelpad=1)
        axs[1, i].set_xlabel('%s, %s, h%d' % (names[pig[i]], 'IOL' if lensS[i] == 1 else 'CL', hs[i] + 1), fontsize=5.2, labelpad=1)
        for r in range(2):
            axs[r, i].set_xticks([]); axs[r, i].set_yticks([])
    axs[0, 0].set_ylabel('Renderer', fontsize=6)
    axs[1, 0].set_ylabel('Deployment', fontsize=6)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.90, bottom=0.10, wspace=0.08, hspace=0.42)
    fig.savefig(path, dpi=600)
    plt.close(fig)


if __name__ == '__main__':
    import os
    os.makedirs('figs', exist_ok=True)
    architecture('figs/fig1_architecture.png')
    architecture('figs/fig1_architecture_f3.png', dict(rend='(2)–(3)', pre='(6)', cal='(4)–(7)', enc='(4)–(5)', score='(7)', pv='(8)', ev='(9)–(10)', sr='(11)', act='(13)'))
    render_examples('figs/fig2_render_examples.png')
