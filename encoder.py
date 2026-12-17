"""Session encoders: quality-gated temporal encoder (AFTERGLOW) and baselines."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import renderer as R

import os
torch.set_num_threads(int(os.environ.get("AG_THREADS", "2")))


def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class FrameCNN(nn.Module):
    """Light per-frame trunk: 32x32 -> 64-d embedding."""
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(cbr(1, 16), cbr(16, 32, 2), cbr(32, 48, 2), cbr(48, 64, 2), cbr(64, 64))
        self.dim = 64

    def forward(self, x):
        return self.f(x).mean((2, 3))


class Block(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.a = cbr(i, o, s)
        self.b = nn.Sequential(nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.sc = nn.Sequential() if (i == o and s == 1) else nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.b(self.a(x)) + self.sc(x))


class ResNet10(nn.Module):
    """Residual baseline trunk (four stages of one block each)."""
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(cbr(1, 24), Block(24, 24, 1), Block(24, 48, 2), Block(48, 72, 2), Block(72, 96, 2))
        self.dim = 96

    def forward(self, x):
        return self.f(x).mean((2, 3))


class SessionModel(nn.Module):
    """pool='gate': quality-gated attention pooling; 'mean': plain averaging.
    hetero=True adds a log-variance head."""
    def __init__(self, trunk='cnn', pool='gate', hetero=True):
        super().__init__()
        self.trunk = FrameCNN() if trunk == 'cnn' else ResNet10()
        d = self.trunk.dim
        self.pool, self.hetero = pool, hetero
        self.q = nn.Linear(d, 1)
        self.att = nn.Linear(d, 1)
        self.mu = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 1))
        self.lv = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        B, T = x.shape[:2]
        h = self.trunk(x.reshape(B * T, 1, x.shape[-2], x.shape[-1])).reshape(B, T, -1)
        ql = self.q(h).squeeze(-1)
        if self.pool == 'gate':
            a = torch.softmax(self.att(h).squeeze(-1) + F.logsigmoid(ql), 1)
        else:
            a = torch.full((B, T), 1.0 / T)
        hb = (a.unsqueeze(-1) * h).sum(1)
        mu = torch.sigmoid(self.mu(hb).squeeze(-1))
        lv = self.lv(hb).squeeze(-1).clamp(-9, 1) if self.hetero else torch.zeros(B)
        return mu, lv, ql


def loss_fn(model, mu, lv, ql, y, q=None, wq=0.5):
    if model.hetero:
        L = 0.5 * (lv + (y - mu) ** 2 / lv.exp()).mean()
    else:
        L = F.mse_loss(mu, y)
    if q is not None and model.pool == 'gate':
        L = L + wq * F.binary_cross_entropy_with_logits(ql, q)
    return L


def to_t(X):
    return torch.from_numpy(X.astype(np.float32) / 255.0 if X.dtype == np.uint8 else X)


def make_pretrain_set(n, T, seed, generic=False, chunk=2000):
    rng = np.random.default_rng(seed)
    Xs, ys, qs = [], [], []
    for i in range(0, n, chunk):
        f, a, q = R.render(min(chunk, n - i), T, rng, generic=generic)
        Xs.append((f * 255).round().astype(np.uint8)); ys.append(a); qs.append(q)
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(qs)


def train(model, X, y, q=None, epochs=3, lr=2e-3, bs=64, seed=0, Xv=None, yv=None, patience=8, wd=1e-4):
    """Generic training loop; if a validation set is given, keeps the best state."""
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * int(np.ceil(len(X) / bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        idx = g.permutation(len(X))
        for i in range(0, len(X), bs):
            b = idx[i:i + bs]
            xb = to_t(X[b]).unsqueeze(2)
            # light photometric augmentation
            xb = (xb * torch.exp(torch.randn(len(b), 1, 1, 1, 1) * 0.1)).clamp(0, 1)
            mu, lv, ql = model(xb)
            L = loss_fn(model, mu, lv, ql, torch.from_numpy(y[b]), None if q is None else torch.from_numpy(q[b]))
            opt.zero_grad(); L.backward(); opt.step(); sch.step()
        if Xv is not None:
            mu, lv, _ = predict(model, Xv, raw=True)
            vl = np.mean(0.5 * (lv + (yv - mu) ** 2 / np.exp(lv))) if model.hetero else np.mean((yv - mu) ** 2)
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, X, raw=False, bs=512):
    model.eval()
    mus, lvs, qs = [], [], []
    for i in range(0, len(X), bs):
        mu, lv, ql = model(to_t(X[i:i + bs]).unsqueeze(2))
        mus.append(mu.numpy()); lvs.append(lv.numpy()); qs.append(torch.sigmoid(ql).numpy())
    mu, lv, q = np.concatenate(mus), np.concatenate(lvs), np.concatenate(qs)
    if raw:
        return mu, lv, q
    return mu, np.exp(0.5 * lv), q.sum(1)


def count_macs(model, T=6):
    macs = 0
    def hook(m, i, o):
        nonlocal macs
        if isinstance(m, nn.Conv2d):
            macs += o.numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups
        elif isinstance(m, nn.Linear):
            macs += o.numel() * m.in_features
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, T, 1, 32, 32))
    for h in hs:
        h.remove()
    return macs
