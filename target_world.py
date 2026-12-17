"""Deployment world (target simulator S), written independently of renderer.py.

Differences from the pretraining renderer, on purpose:
  * opacity morphology: advancing reproliferation front with irregular
    Fourier boundary, fibrous strands and grape-like pearl clusters;
  * non-circular and peaked post-operative pupils;
  * three handsets with fixed flash-lens separation (8, 12, 18 mm), auto
    exposure on the whole crop, filmic tone curve, sharpening and 8x8 DCT
    (JPEG-like) quantisation;
  * heavy-tailed infant gaze, more blinks, directional hand-shake blur;
  * fundus reflectance tied to three pigmentation strata.
Every eye keeps its own morphology across sessions, so progression over time
is a change in density of the same structure.
"""
import numpy as np
from scipy.fft import dctn, idctn
from renderer import S, _xx, _yy, central_zone, scale_to_aoi, blur_matrix

RHO_MEAN = np.array([0.85, 0.62, 0.40], np.float32)   # light, medium, dark
SEP_MM = np.array([8.0, 12.0, 18.0], np.float32)      # handset flash-lens separation
JPEG_Q = np.array([0.012, 0.030, 0.020], np.float32)  # DCT quantisation step per handset
SHARP = np.array([0.6, 0.2, 0.9], np.float32)
NOISE = np.array([0.012, 0.022, 0.016], np.float32)


def _blobs(cx, cy, amp, wid):
    dx = _xx[None, None] - cx[..., None, None]
    dy = _yy[None, None] - cy[..., None, None]
    return (amp[..., None, None] * np.exp(-(dx * dx + dy * dy) / (2 * wid[..., None, None] ** 2))).sum(1)


def make_eyes(n, rng, lens, pig, handset, operated):
    """Fixed per-eye attributes. lens: 1 IOL / 2 aphakic CL; operated False -> phakic fellow."""
    e = {}
    e['n'] = n
    e['lens'] = np.where(operated, lens, 0)
    e['pig'] = pig; e['handset'] = handset
    e['rp'] = rng.uniform(7.5, 12.0, n).astype(np.float32)
    e['ell'] = rng.uniform(0.85, 1.0, n).astype(np.float32)
    e['ell_ang'] = rng.uniform(0, np.pi, n).astype(np.float32)
    e['peaked'] = operated & (rng.random(n) < 0.12)
    e['cx'] = rng.normal(0, 1.0, n).astype(np.float32)
    e['cy'] = rng.normal(0, 1.0, n).astype(np.float32)
    e['rho'] = np.clip(RHO_MEAN[pig] + rng.normal(0, 0.05, n), 0.2, 0.98).astype(np.float32)
    e['iris'] = (0.03 + 0.32 * (e['rho'] - 0.2) / 0.78).astype(np.float32)
    e['D'] = np.where(e['lens'] == 1, rng.normal(2.5, 1.5, n), np.where(e['lens'] == 2, rng.normal(0.5, 1.5, n), rng.normal(1.0, 0.8, n))).astype(np.float32)
    e['beta'] = rng.uniform(0.12, 0.35, n).astype(np.float32)
    e['iph'] = rng.uniform(0, 6.3, n).astype(np.float32)
    e['cang'] = rng.uniform(0, 2 * np.pi, n).astype(np.float32)
    e['dec'] = (rng.normal(0, 0.35, (n, 2)) * (e['rp'] / 2.25)[:, None]).astype(np.float32)
    e['capture'] = (e['lens'] == 1) & (rng.random(n) < 0.05)
    # morphology (fixed per eye)
    th = np.linspace(0, 2 * np.pi, 1, endpoint=False)
    dx = _xx[None] - e['cx'][:, None, None]
    dy = _yy[None] - e['cy'][:, None, None]
    rr = np.sqrt(dx ** 2 + dy ** 2); ang = np.arctan2(dy, dx)
    R = np.ones_like(rr)
    for m in range(2, 7):
        R = R + rng.normal(0, 0.12 / m, (n, 1, 1)) * np.cos(m * ang + rng.uniform(0, 2 * np.pi, (n, 1, 1)))
    rf = rng.uniform(0.25, 0.75, (n, 1, 1)) * e['rp'][:, None, None] * R
    front = 1 / (1 + np.exp(-(rr - rf) / 1.0))
    tex = np.zeros_like(rr)
    for k in range(4):
        fx, fy = rng.normal(0, 0.5, (2, n, 1, 1))
        tex += np.cos(fx * _xx[None] + fy * _yy[None] + rng.uniform(0, 6.3, (n, 1, 1)))
    front = front * (0.6 + 0.4 * np.tanh(tex))
    # strands
    st = np.zeros_like(rr)
    for k in range(4):
        a0 = rng.uniform(0, np.pi, (n, 1, 1)); off = rng.normal(0, 0.4, (n, 1, 1)) * e['rp'][:, None, None]
        dist = np.abs(dx * np.sin(a0) - dy * np.cos(a0) - off)
        st += (rng.random((n, 1, 1)) < 0.5) * np.exp(-dist ** 2 / 0.8) * (rr < e['rp'][:, None, None])
    # pearl clusters
    C, Kc = 3, 7
    ccr = e['rp'][:, None] * np.sqrt(rng.uniform(0, 1, (n, C))) * 0.8
    cth = rng.uniform(0, 2 * np.pi, (n, C))
    pcx = np.repeat(e['cx'][:, None] + ccr * np.cos(cth), Kc, 1) + rng.normal(0, 1.2, (n, C * Kc))
    pcy = np.repeat(e['cy'][:, None] + ccr * np.sin(cth), Kc, 1) + rng.normal(0, 1.2, (n, C * Kc))
    pearls = _blobs(pcx, pcy, rng.uniform(0.5, 1, (n, C * Kc)), rng.uniform(0.5, 1.2, (n, C * Kc)).astype(np.float32))
    wts = rng.dirichlet([1.2, 0.6, 1.0], n)
    def nz(a):
        return a / (a.max((1, 2), keepdims=True) + 1e-6)
    M = wts[:, 0, None, None] * nz(front) + wts[:, 1, None, None] * nz(st) + wts[:, 2, None, None] * nz(pearls)
    e['M'] = M.astype(np.float32)
    # benign peripheral reproliferation (Soemmerring-like), outside central zone
    e['Mper'] = (np.exp(-(rr - 0.92 * e['rp'][:, None, None]) ** 2 / 2.0) * (0.5 + 0.5 * np.cos(ang - rng.uniform(0, 6.3, (n, 1, 1))))).astype(np.float32)
    e['Z'] = central_zone(e['cx'], e['cy'], e['rp'])
    return e


def _jpeg(img, q):
    """8x8 block DCT quantisation. img (m,S,S), q (m,)."""
    b = img.reshape(-1, S // 8, 8, S // 8, 8).transpose(0, 1, 3, 2, 4)
    c = dctn(b, axes=(-2, -1), norm='ortho')
    fr = (np.arange(8)[:, None] + np.arange(8)[None]).astype(np.float32)
    step = q[:, None, None, None, None] * (1 + fr)
    c = np.round(c / step) * step
    return idctn(c, axes=(-2, -1), norm='ortho').transpose(0, 1, 3, 2, 4).reshape(-1, S, S)


def _filmic(x):
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def render_sessions(e, idx, aoi, periph, T, rng, degrade=None):
    """Render m sessions for eyes idx (m,) at true AOI aoi (m,) and benign
    peripheral level periph (m,). Returns frames (m,T,S,S), quality (m,T), achieved aoi."""
    m = len(idx)
    g = lambda k: e[k][idx]
    rp, cx0, cy0 = g('rp'), g('cx'), g('cy')
    M, Z = g('M'), g('Z')
    s, ach = scale_to_aoi(M, Z, aoi.astype(np.float32))
    trans = np.exp(-2 * s[:, None, None] * M - 2.0 * periph[:, None, None] * g('Mper'))
    hs = g('handset'); sep = SEP_MM[hs]
    lens = g('lens'); D = g('D'); rho = g('rho'); iris = g('iris')
    frames = np.zeros((m, T, S, S), np.float32)
    qual = np.ones((m, T), np.float32)
    shift = rng.normal(0, 1.0, (m, 2)).astype(np.float32)  # crop jitter per session
    rps = rp * np.exp(rng.normal(0, 0.06, m)).astype(np.float32)  # pupil size varies with ambient light
    for t in range(T):
        cx = cx0 + shift[:, 0] + rng.normal(0, 0.4, m)
        cy = cy0 + shift[:, 1] + rng.normal(0, 0.4, m)
        gz = (rng.standard_t(3, (m, 2)) * 1.8).astype(np.float32)
        ecc = np.hypot(gz[:, 0], gz[:, 1])
        dx = _xx[None] - cx[:, None, None]; dy = _yy[None] - cy[:, None, None]
        ca, sa = np.cos(g('ell_ang'))[:, None, None], np.sin(g('ell_ang'))[:, None, None]
        u = dx * ca + dy * sa; v = (-dx * sa + dy * ca) / g('ell')[:, None, None]
        rr = np.sqrt(u ** 2 + v ** 2)
        ang = np.arctan2(dy, dx)
        rlim = rps[:, None, None] * (1 + 0.25 * g('peaked')[:, None, None] * np.exp(-(np.angle(np.exp(1j * (ang - g('cang')[:, None, None])))) ** 2 / 0.08))
        pupil = 1 / (1 + np.exp((rr - rlim) / 0.35))
        cap = g('capture')[:, None, None] & (np.cos(ang - g('cang')[:, None, None]) > 0.7) & (rr > 0.75 * rps[:, None, None])
        pupil = np.where(cap, pupil * 0.15, pupil)
        proj = (dx * np.cos(g('cang'))[:, None, None] + dy * np.sin(g('cang'))[:, None, None]) / rps[:, None, None]
        cres = np.clip(1 + 0.06 * D[:, None, None] * (sep[:, None, None] / 10) * (proj + 0.3 * proj ** 3), 0.15, 2.2)
        vign = 1 - 0.25 * (rr / rps[:, None, None]) ** 2
        refl = rho[:, None, None] * 1.9 * np.exp(-sep[:, None, None] / 22) * cres * vign * np.exp(-(ecc[:, None, None] / 5.5) ** 1.6)
        L = pupil * (refl * trans + g('beta')[:, None, None] * (1 - trans) * (0.8 + 0.4 * M)) + (1 - pupil) * iris[:, None, None] * (1 + 0.05 * np.cos(9 * ang + g('iph')[:, None, None]))
        de = np.sqrt((dx - g('dec')[:, 0, None, None]) ** 2 + (dy - g('dec')[:, 1, None, None]) ** 2)
        ro = 3.0 * rps / 2.25
        ring = 1 - 0.5 * np.exp(-(de - ro[:, None, None]) ** 2 / 0.6) + 0.3 * np.exp(-(de - ro[:, None, None] - 0.8) ** 2 / 0.3)
        L = np.where((lens == 1)[:, None, None], L * np.where(pupil > 0.5, ring, 1.0), L)
        p1 = _blobs(cx[:, None] + 0.35 * gz[:, :1], cy[:, None] + 0.35 * gz[:, 1:], np.full((m, 1), 4.0), np.full((m, 1), 0.9, np.float32))
        p34 = _blobs(np.concatenate([cx[:, None] - 0.5 * gz[:, :1] + 2.0, cx[:, None] + 0.25 * gz[:, :1] - 1.2], 1),
                     np.concatenate([cy[:, None] - 0.5 * gz[:, 1:] + 0.6, cy[:, None] + 0.25 * gz[:, 1:] - 1.8], 1),
                     np.tile([[0.35, 0.8]], (m, 1)), np.tile(np.array([[1.4, 0.5]], np.float32), (m, 1)))
        glare = 0.6 * np.exp(-(rr - 0.85 * rps[:, None, None]) ** 2 / 2.5) * (np.cos(ang - g('cang')[:, None, None] - 1.0) > 0.3)
        L = L + p1 + np.where((lens == 1)[:, None, None], p34, 0) + np.where((lens == 2)[:, None, None], glare, 0)
        blink = rng.random(m) < 0.15
        lid = np.clip((dy + rng.uniform(-12, 4, (m, 1, 1))) / 2, 0, 1) if True else 0
        L = np.where(blink[:, None, None], L * (1 - lid) + lid * (iris[:, None, None] * 0.6 + 0.12), L)
        # auto exposure on whole crop (dark irides push the reflex toward clipping)
        A = 0.22 / (L.mean((1, 2)) + 0.02) * np.exp(rng.normal(0, 0.15, m))
        if degrade == 'under':
            A = A * 0.45
        img = A[:, None, None] * L
        satf = ((img > 1) * (pupil > 0.5)).sum((1, 2)) / ((pupil > 0.5).sum((1, 2)) + 1)
        img = _filmic(np.clip(img, 0, 4) * 0.8)
        # hand-shake: directional blur approximated by anisotropic separable blur
        shake = rng.random(m) < 0.20
        bsx = np.where(shake, rng.uniform(0.4, 2.0, m), 0.0)
        if degrade == 'blur':
            bsx = np.maximum(bsx, 1.6)
        for v in np.unique(np.round(bsx, 1)):
            if v < 0.25:
                continue
            ii = np.where(np.round(bsx, 1) == v)[0]
            B = blur_matrix(v)
            img[ii] = np.einsum('njk,lk->njl', img[ii], B)
        # sharpening halo
        sm = np.einsum('ij,njk,lk->nil', blur_matrix(1.0), img, blur_matrix(1.0))
        img = img + SHARP[hs][:, None, None] * (img - sm)
        img = img + rng.normal(0, 1, img.shape) * NOISE[hs][:, None, None]
        qj = JPEG_Q[hs] * (3.0 if degrade == 'jpeg' else 1.0)
        img = _jpeg(np.clip(img, 0, 1), qj)
        frames[:, t] = np.round(np.clip(img, 0, 1) * 255) / 255
        qual[:, t] = (~blink) & (ecc < 5.5) & (bsx < 1.3) & (satf < 0.5)
    return frames, qual, ach
