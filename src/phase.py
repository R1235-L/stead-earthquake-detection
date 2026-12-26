"""Model 3 v3: detection plus P and S arrival picking, in one multi-task model.

Same base as Model 3 v2 (convolutional encoder, bidirectional LSTM, attention-pooled detection output,
edge taper, noise-filled time shifts), plus a decoder that goes back from the 93-step sequence to the
6,000 samples of the window, reusing the fine detail of the first layers (U-Net style skip connections,
as in PhaseNet). For every sample it gives the probability of "P arrival", "S arrival" or "nothing".

Phase labels: a Gaussian of SIGMA_S seconds centred on the analyst pick, as in PhaseNet.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import config
from .data import apply_taper
from .deep import WaveformDataset

SIGMA_S = 0.2            # width of the label bell around each pick
PICK_THRESHOLD = 0.3     # a phase is picked where its probability peaks above this value (PhaseNet default)
TOLERANCE_S = 0.5        # a pick counts as correct within this many seconds of the analyst pick


class PhaseDataset(WaveformDataset):
    """Like WaveformDataset, but also returns P and S label curves that follow the time shift.

    Returns x (3, 6000), detection label, phase target (3, 6000) for [P, S, nothing], and the true
    P and S sample in the returned window (-1 when absent).
    """

    def __init__(self, X, y, p_samples, s_samples, **kw):
        super().__init__(X, y, p_samples=p_samples, **kw)
        self.s = np.asarray(s_samples, dtype=np.float64)
        n = np.arange(config.N_SAMPLES)
        self._n = n
        self._sig = SIGMA_S * config.SAMPLING_RATE

    def _bell(self, center):
        if not np.isfinite(center) or center < 0 or center >= config.N_SAMPLES:
            return np.zeros(config.N_SAMPLES, dtype=np.float32), -1.0
        return np.exp(-0.5 * ((self._n - center) / self._sig) ** 2).astype(np.float32), float(center)

    def __getitem__(self, i):
        x = np.asarray(self.X[i], dtype=np.float32)
        p, s = self.p[i], self.s[i]
        if self.augment and self.fill == "noise" and self.rng.random() < 0.5:
            k = int(self.rng.integers(100, self.max_right + 1))
            shifted = np.empty_like(x)
            shifted[:k] = self._background(x, i, k)
            shifted[k:] = x[100:100 + len(x) - k]
            x = shifted
            p, s = p - 100 + k, s - 100 + k        # the picks move with the signal
        if self.taper:
            x = apply_taper(x)
        if self.y[i] == 0:
            p = s = np.nan
        tp, p_true = self._bell(p)
        ts, s_true = self._bell(s)
        both = np.maximum(tp + ts, 1.0)            # P and S bells can overlap when S-P < 1 s: keep a valid distribution
        tp, ts = tp / both, ts / both
        target = np.stack([tp, ts, 1 - tp - ts])
        return (torch.from_numpy(x.T.copy()), torch.tensor(self.y[i]), torch.from_numpy(target),
                torch.tensor([p_true, s_true], dtype=torch.float32))


def _cbr(c_in, c_out, k):
    return nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.ReLU())


class CNNBiLSTMPhase(nn.Module):
    """Encoder (6000 -> 93 steps), bidirectional LSTM, detection head, and a phase decoder back to 6000."""

    def __init__(self, hidden=64, dropout=0.3):
        super().__init__()
        self.e1, self.e2, self.e3 = _cbr(3, 16, 11), _cbr(16, 32, 9), _cbr(32, 64, 7)
        self.pool = nn.MaxPool1d(4)
        self.lstm = nn.LSTM(64, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(2 * hidden, 1)
        self.det = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1))
        self.d3 = _cbr(2 * hidden + 64, 64, 7)
        self.d2 = _cbr(64 + 32, 32, 9)
        self.d1 = _cbr(32 + 16, 16, 11)
        self.out = nn.Conv1d(16, 3, 1)

    def forward(self, x):
        e1 = self.e1(x)                         # (B, 16, 6000)
        e2 = self.e2(self.pool(e1))             # (B, 32, 1500)
        e3 = self.e3(self.pool(e2))             # (B, 64, 375)
        seq, _ = self.lstm(self.pool(e3).transpose(1, 2))   # (B, 93, 128)
        w = torch.softmax(self.attn(seq), dim=1)
        det = self.det((w * seq).sum(dim=1)).squeeze(1)      # detection logit
        z = seq.transpose(1, 2)
        z = self.d3(torch.cat([F.interpolate(z, size=e3.shape[-1]), e3], 1))
        z = self.d2(torch.cat([F.interpolate(z, size=e2.shape[-1]), e2], 1))
        z = self.d1(torch.cat([F.interpolate(z, size=e1.shape[-1]), e1], 1))
        return det, self.out(z)                 # phase logits (B, 3, 6000): P, S, nothing


def loss_fn(det_logit, phase_logit, y, target):
    """Detection: binary cross-entropy. Phases: cross-entropy against the soft P / S / nothing labels."""
    det = F.binary_cross_entropy_with_logits(det_logit.float(), y)
    phase = -(target * F.log_softmax(phase_logit.float(), dim=1)).sum(dim=1).mean()
    return det + phase, det, phase


def picks(prob, threshold=PICK_THRESHOLD):
    """Sample of the highest peak of a probability curve if it exceeds the threshold, else -1."""
    i = prob.argmax(axis=-1)
    return np.where(prob.max(axis=-1) >= threshold, i, -1)


def pick_metrics(pred, true, tol=TOLERANCE_S):
    """Precision, recall, F1 and residuals of picks. pred / true: sample indices, -1 when absent."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    has_t, has_p = true >= 0, pred >= 0
    res = (pred - true) / config.SAMPLING_RATE
    ok = has_t & has_p & (np.abs(res) <= tol)
    tp = int(ok.sum())
    fp = int((has_p & ~ok).sum())
    fn = int((has_t & ~ok).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    r = res[ok]
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "TP": tp, "FP": fp, "FN": fn, "mean_residual_s": float(r.mean()) if tp else np.nan,
            "std_residual_s": float(r.std()) if tp else np.nan, "mae_s": float(np.abs(r).mean()) if tp else np.nan}


def run_epoch(model, loader, device, optimizer=None, scaler=None, progress=None, keep_curves=0, pick_threshold=PICK_THRESHOLD):
    """One pass. Returns mean losses, detection probabilities, labels, P and S picks and true samples.

    keep_curves > 0 also returns the P / S probability curves of the first keep_curves windows.
    pick_threshold: a phase is picked where its curve peaks above it (the app uses 0.15).
    """
    train = optimizer is not None
    model.train(train)
    use_amp = device.type == "cuda"
    tot = det_l = ph_l = 0.0
    probs, labels, pp, ps, tp, ts, curves = [], [], [], [], [], [], []
    with torch.set_grad_enabled(train):
        for b, (x, y, target, true) in enumerate(loader, 1):
            x, y, target = x.to(device, non_blocking=True), y.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                det, ph = model(x)
            loss, ld, lp = loss_fn(det, ph, y, target)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            n = len(y)
            tot, det_l, ph_l = tot + loss.item() * n, det_l + ld.item() * n, ph_l + lp.item() * n
            probs.append(torch.sigmoid(det.float()).detach().cpu().numpy())
            labels.append(y.cpu().numpy())
            if not train:
                sm = torch.softmax(ph.float(), dim=1).detach().cpu().numpy()
                pp.append(picks(sm[:, 0], pick_threshold))
                ps.append(picks(sm[:, 1], pick_threshold))
                tp.append(true[:, 0].numpy())
                ts.append(true[:, 1].numpy())
                if keep_curves and sum(len(c) for c in curves) < keep_curves:
                    curves.append(sm[:, :2])
            if progress is not None:
                progress(b, len(loader))
    n = len(loader.dataset)
    out = {"loss": tot / n, "det_loss": det_l / n, "phase_loss": ph_l / n,
           "prob": np.concatenate(probs), "label": np.concatenate(labels)}
    if not train:
        out.update({"pick_p": np.concatenate(pp), "pick_s": np.concatenate(ps),
                    "true_p": np.concatenate(tp), "true_s": np.concatenate(ts)})
        if keep_curves:
            out["curves"] = np.concatenate(curves)[:keep_curves]
    return out


@torch.no_grad()
def predict(model, batch, device=None):
    """batch: preprocessed traces (n, 6000, 3). Returns detection probabilities (n,) and P / S curves (n, 2, 6000)."""
    device = device or next(model.parameters()).device
    model.eval()
    x = torch.from_numpy(np.ascontiguousarray(np.asarray(batch, dtype=np.float32).transpose(0, 2, 1))).to(device)
    det, ph = model(x)
    return torch.sigmoid(det).cpu().numpy(), torch.softmax(ph, dim=1)[:, :2].cpu().numpy()
