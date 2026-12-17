"""Pretraining renderer (source world R).

Paraxial retro-illumination model of the post-operative infant red reflex.
Pseudophakic (IOL), aphakic (contact lens) and phakic (fellow) eyes are covered.
This module is used ONLY to generate synthetic pretraining sessions; the
deployment world lives in target_world.py and is written independently.
"""
import numpy as np

S = 32  # crop size in pixels
_yy, _xx = np.mgrid[0:S, 0:S].astype(np.float32)
_yy -= S / 2 - 0.5
_xx -= S / 2 - 0.5


def _gauss_blobs(cx, cy, amp, wid):
    """Sum of isotropic Gaussian blobs. cx,cy,amp,wid: (n,K). Returns (n,S,S)."""
    dx = _xx[None, None] - cx[..., None, None]
    dy = _yy[None, None] - cy[..., None, None]
    g = amp[..., None, None] * np.exp(-(dx * dx + dy * dy) / (2 * wid[..., None, None] ** 2))
    return g.sum(1)


def central_zone(cx, cy, rp):
    """Mask of the central 3 mm optical zone (pupil assumed 4.5 mm)."""
    rc = rp * (1.5 / 2.25)
    d2 = (_xx[None] - cx[:, None, None]) ** 2 + (_yy[None] - cy[:, None, None]) ** 2
    return (d2 <= rc[:, None, None] ** 2).astype(np.float32)


def scale_to_aoi(M, Z, target, iters=28):
    """Find density s so that mean_Z(1-exp(-2 s M)) equals target (bisection)."""
    lo = np.zeros(len(M), np.float32)
    hi = np.full(len(M), 40.0, np.float32)
    zc = Z.sum((1, 2)) + 1e-6
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        a = ((1 - np.exp(-2 * mid[:, None, None] * M)) * Z).sum((1, 2)) / zc
        up = a < target
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    s = 0.5 * (lo + hi)
    s = np.where(target <= 1e-4, 0.0, s)
    achieved = ((1 - np.exp(-2 * s[:, None, None] * M)) * Z).sum((1, 2)) / zc
    return s.astype(np.float32), achieved.astype(np.float32)


_BL = {}


def blur_matrix(sig):
    """Row-normalised Gaussian blur matrix (S,S) with edge clamping."""
    key = round(float(sig), 1)
    if key not in _BL:
        i = np.arange(S)[:, None]; j = np.arange(S)[None]
        B = np.exp(-(i - j) ** 2 / (2 * max(key, 1e-3) ** 2)).astype(np.float32)
        _BL[key] = B / B.sum(1, keepdims=True)
    return _BL[key]


def _blur(img, sig):
    """Separable Gaussian blur with per-image sigma (quantised to 0.1 px)."""
    out = img.copy()
    q = np.round(sig, 1)
    for v in np.unique(q):
        if v < 0.25:
            continue
        ii = np.where(q == v)[0]
        B = blur_matrix(v)
        out[ii] = np.einsum('ij,njk,lk->nil', B, img[ii], B)
    return out


def render(n, T, rng, aoi=None, lens=None, rho=None, generic=False):
    """Render n sessions of T frames.

    lens: 0 phakic clear, 1 IOL, 2 aphakic with contact lens.
    generic=True switches to the non-physical domain-randomisation baseline
    (random discs and dark blobs, no IOL, Purkinje or crescent physics).
    Returns frames (n,T,S,S) float32 in [0,1], aoi (n,), quality (n,T).
    """
    if lens is None:
        lens = rng.choice(3, n, p=[0.2, 0.5, 0.3])
    if aoi is None:
        aoi = np.where(rng.random(n) < 0.35, rng.uniform(0, 0.05, n), rng.uniform(0, 0.9, n)).astype(np.float32)
        aoi = np.where(lens == 0, 0.0, aoi).astype(np.float32)
    if rho is None:
        rho = rng.uniform(0.25, 0.95, n).astype(np.float32)
    rp = rng.uniform(7.5, 12.5, n).astype(np.float32)
    cx = rng.normal(0, 1.2, n).astype(np.float32)
    cy = rng.normal(0, 1.2, n).astype(np.float32)
    Z = central_zone(cx, cy, rp)

    # opacity morphology: Elschnig pearls + fibrotic membrane
    K = 24
    r = rp[:, None] * np.sqrt(rng.uniform(0, 1, (n, K))) * rng.uniform(0.3, 1.0, (n, 1))
    th = rng.uniform(0, 2 * np.pi, (n, K))
    pearls = _gauss_blobs(cx[:, None] + r * np.cos(th), cy[:, None] + r * np.sin(th),
                          rng.uniform(0.4, 1.0, (n, K)) * (rng.random((n, K)) < rng.uniform(0.3, 1, (n, 1))),
                          rng.uniform(0.6, 1.8, (n, K)).astype(np.float32))
    mem = _gauss_blobs(cx[:, None] + rng.normal(0, rp[:, None] * 0.3, (n, 3)),
                       cy[:, None] + rng.normal(0, rp[:, None] * 0.3, (n, 3)),
                       rng.uniform(0.3, 1.0, (n, 3)), (rp[:, None] * rng.uniform(0.25, 0.7, (n, 3))).astype(np.float32))
    w = rng.uniform(0, 1, n)[:, None, None]
    M = w * pearls / (pearls.max((1, 2), keepdims=True) + 1e-6) + (1 - w) * mem / (mem.max((1, 2), keepdims=True) + 1e-6)
    M = M.astype(np.float32)
    if generic:
        Mg = _gauss_blobs(rng.uniform(-10, 10, (n, 6)), rng.uniform(-10, 10, (n, 6)),
                          rng.uniform(0, 1, (n, 6)), rng.uniform(1, 5, (n, 6)).astype(np.float32))
        M = (Mg / (Mg.max((1, 2), keepdims=True) + 1e-6)).astype(np.float32)
    s, aoi = scale_to_aoi(M, Z, aoi)
    # peripheral opacities outside the central zone (do not count in AOI)
    pr = rp[:, None] * rng.uniform(0.8, 1.0, (n, 6))
    pth = rng.uniform(0, 2 * np.pi, (n, 6))
    per = _gauss_blobs(cx[:, None] + pr * np.cos(pth), cy[:, None] + pr * np.sin(pth),
                       rng.uniform(0, 1.0, (n, 6)) * (rng.random((n, 1)) < 0.5), rng.uniform(0.8, 2.0, (n, 6)).astype(np.float32))
    trans = np.exp(-2 * s[:, None, None] * M - 1.5 * per)

    D = np.where(lens == 1, rng.normal(2.0, 1.5, n), np.where(lens == 2, rng.normal(0, 2.0, n), rng.normal(1.0, 1.0, n)))
    flash_sep = rng.uniform(6, 20, n)
    ang = rng.uniform(0, 2 * np.pi, n)
    dec = rng.normal(0, 0.4, (n, 2)) * (rp / 2.25)[:, None]
    ro = 3.0 * rp / 2.25
    capture = (lens == 1) & (rng.random(n) < 0.06)
    A = np.exp(rng.normal(0, 0.35, n))
    iris_ref = 0.04 + 0.3 * (rho - 0.25) / 0.7
    beta = rng.uniform(0.05, 0.4, n).astype(np.float32)

    frames = np.zeros((n, T, S, S), np.float32)
    qual = np.ones((n, T), np.float32)
    for t in range(T):
        g = rng.normal(0, 2.0, (n, 2)).astype(np.float32)
        ecc = np.hypot(g[:, 0], g[:, 1])
        dx = _xx[None] - cx[:, None, None]
        dy = _yy[None] - cy[:, None, None]
        rr = np.sqrt(dx ** 2 + dy ** 2)
        pupil = (rr <= rp[:, None, None]).astype(np.float32)
        if capture.any():
            notch = (dx * np.cos(ang)[:, None, None] + dy * np.sin(ang)[:, None, None]) > 0.6 * rp[:, None, None]
            pupil = np.where(capture[:, None, None] & notch & (rr > 0.7 * rp[:, None, None]), 0.0, pupil)
        proj = (dx * np.cos(ang)[:, None, None] + dy * np.sin(ang)[:, None, None]) / rp[:, None, None]
        cres = np.clip(1 + 0.08 * D[:, None, None] * (flash_sep[:, None, None] / 12) * proj, 0.2, 2.0)
        refl = rho[:, None, None] * np.exp(-flash_sep[:, None, None] / 25) * 2.2 * cres * np.exp(-(ecc[:, None, None] / 6) ** 2)
        if generic:
            refl = rho[:, None, None] * rng.uniform(0.6, 1.4, (n, 1, 1))
        # opacities also scatter part of the coaxial flash back toward the camera
        L = pupil * (refl * trans + beta[:, None, None] * (1 - trans)) + (1 - pupil) * iris_ref[:, None, None]
        if not generic:
            # IOL optic edge ring (visible when decentred or captured)
            de = np.sqrt((dx - dec[:, 0, None, None]) ** 2 + (dy - dec[:, 1, None, None]) ** 2)
            ring = 1 - 0.6 * np.exp(-(de - ro[:, None, None]) ** 2 / 0.4)
            L = np.where((lens == 1)[:, None, None], L * np.where(pupil > 0, ring, 1.0), L)
            # Purkinje images: P1 always; P3/P4 for IOL
            p1 = _gauss_blobs(cx[:, None] + 0.4 * g[:, :1], cy[:, None] + 0.4 * g[:, 1:], np.full((n, 1), 3.0), np.full((n, 1), 0.7, np.float32))
            p34 = _gauss_blobs(np.concatenate([cx[:, None] - 0.6 * g[:, :1] + 1.5, cx[:, None] + 0.2 * g[:, :1] - 1.0], 1),
                               np.concatenate([cy[:, None] - 0.6 * g[:, 1:] + 1.0, cy[:, None] + 0.2 * g[:, 1:] - 1.5], 1),
                               np.tile([[0.4, 0.6]], (n, 1)), np.tile(np.array([[1.2, 0.6]], np.float32), (n, 1)))
            arc = np.exp(-(rr - rp[:, None, None] * rng.uniform(0.6, 1.0, (n, 1, 1))) ** 2 / 1.5) * (proj > 0.2) * 0.5
            L = L + p1 + np.where((lens == 1)[:, None, None], p34, 0) + np.where((lens == 2)[:, None, None], arc, 0)
        blink = rng.random(n) < 0.10
        L = np.where(blink[:, None, None], 0.25 * iris_ref[:, None, None] + 0.1, L)
        Ae = A * np.exp(rng.normal(0, 0.1, n))
        img = Ae[:, None, None] * L
        sat = ((img > 1) * pupil).sum((1, 2)) / (pupil.sum((1, 2)) + 1)
        img = np.clip(img, 0, 1) ** (1 / 2.2)
        bs = np.where(rng.random(n) < 0.25, rng.uniform(0.3, 1.8, n), 0.0)
        img = _blur(img, bs)
        img = img + rng.normal(0, 1, img.shape) * (0.01 + 0.02 * np.sqrt(img))
        img = np.round(np.clip(img, 0, 1) * 255) / 255
        frames[:, t] = img
        qual[:, t] = (~blink) & (ecc < 6) & (bs < 1.2) & (sat < 0.5)
    return frames, aoi.astype(np.float32), qual
