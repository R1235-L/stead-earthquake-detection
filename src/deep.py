"""Deep learning models (PyTorch) for Models 2 and 3, and the shared training loop.

Model 2, CNN1D: stacked 1D convolutions read the raw (preprocessed) waveform and learn their own
features, then a global average pooling summarizes the whole window.

Model 3, CNNBiLSTM: the same kind of convolutional encoder shortens the signal into a sequence of
learned features; a bidirectional LSTM then reads that sequence forward and backward, so each moment
is interpreted with what came before and after it (for example a P arrival followed by an S arrival).
"""
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from . import config
from .data import apply_taper

MAX_SHIFT_RIGHT_S = 30    # random shift augmentation: up to 30 s later
MAX_SHIFT_LEFT_S = 3      # and up to 3 s earlier (P arrives 4 to 10 s into STEAD windows)


class WaveformDataset(Dataset):
    """Traces from the compact dataset (already preprocessed), as (3, 6000) float32 tensors.

    taper=True (Model 3) applies the same edge taper to every trace, see data.apply_taper.
    augment=True applies a random time shift to half of the traces, earthquakes and noise alike:
    in STEAD the P wave almost always arrives around 7 s, while on a real continuous station it can
    arrive at any time. With fill="zeros" (Models 2 and 3) the gap left by the shift is filled with
    zeros; with fill="noise" (Model 3 v2) it is filled with the trace's own background noise, as on a
    real station, and shifts reach max_right_s. Noise traces are shifted and filled the same way, so the
    filling carries no information about the class.
    """

    def __init__(self, X, y, augment=False, taper=False, fill="zeros", p_samples=None,
                 max_right_s=MAX_SHIFT_RIGHT_S, seed=config.SEED):
        self.X, self.y, self.augment, self.taper = X, np.asarray(y, dtype=np.float32), augment, taper
        self.fill, self.max_right = fill, int(max_right_s * config.SAMPLING_RATE)
        self.p = None if p_samples is None else np.asarray(p_samples, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.y)

    def _background(self, x, i, n, at_end=False):
        """n samples of the trace's own background noise, mirrored so that it joins the trace smoothly.

        Taken from the part before the P arrival (earthquakes) or from a random early part (noise),
        skipping the first second, where STEAD earthquake traces are tapered to zero.
        """
        if at_end:
            seg = x[-1500:-100]
        else:
            p = self.p[i] if self.p is not None else np.nan
            end = int(p) - 50 if np.isfinite(p) else int(self.rng.integers(300, 900))
            seg = x[100:max(end, 300)]
        cycle = np.concatenate([seg, seg[::-1]])
        reps = int(np.ceil(n / len(cycle))) + 1
        tiled = np.tile(cycle, (reps, 1))
        # before the trace: must end on seg[0]; after the trace: must start on seg[-1]
        return tiled[len(tiled) - n:] if not at_end else np.tile(np.concatenate([seg[::-1], seg]), (reps, 1))[:n]

    def __getitem__(self, i):
        x = np.asarray(self.X[i], dtype=np.float32)
        if self.augment and self.rng.random() < 0.5 and self.fill == "noise":
            # Shift later only. The first second of the trace (tapered to zero in STEAD earthquakes) is
            # dropped and replaced by the trace's own background noise, which ends exactly on x[100]:
            # no flat segment or tapered dip is left inside the window.
            k = int(self.rng.integers(100, self.max_right + 1))
            shifted = np.empty_like(x)
            shifted[:k] = self._background(x, i, k)
            shifted[k:] = x[100:100 + len(x) - k]
            x = shifted
        elif self.augment and self.rng.random() < 0.5:
            k = int(self.rng.integers(-MAX_SHIFT_LEFT_S * config.SAMPLING_RATE, self.max_right + 1))
            shifted = np.zeros_like(x)
            if k >= 0:
                shifted[k:] = x[:len(x) - k]
            else:
                shifted[:k] = x[-k:]
            x = shifted
        if self.taper:
            x = apply_taper(x)   # after the shift: the window is cut first, then preprocessed
        return torch.from_numpy(x.T.copy()), torch.tensor(self.y[i])


def conv_block(c_in, c_out, k, pool):
    return nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.ReLU(),
                         nn.MaxPool1d(pool))


class CNN1D(nn.Module):
    """Model 2: five convolution blocks, global average pooling, one output (logit)."""

    def __init__(self, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 16, 11, 4),     # 6000 -> 1500
            conv_block(16, 32, 9, 4),     # 1500 -> 375
            conv_block(32, 64, 7, 4),     # 375 -> 93
            conv_block(64, 128, 5, 2),    # 93 -> 46
            conv_block(128, 128, 3, 2),   # 46 -> 23
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


class CNNBiLSTM(nn.Module):
    """Model 3: convolutional encoder (6000 -> 93 steps), bidirectional LSTM, attention pooling."""

    def __init__(self, hidden=64, dropout=0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            conv_block(3, 16, 11, 4),
            conv_block(16, 32, 9, 4),
            conv_block(32, 64, 7, 4),
        )
        self.lstm = nn.LSTM(64, hidden, batch_first=True, bidirectional=True)
        # Attention pooling: the model learns which moments of the sequence matter most
        self.attn = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1))

    def forward(self, x):
        seq = self.encoder(x).transpose(1, 2)          # (batch, steps, 64)
        out, _ = self.lstm(seq)                          # (batch, steps, 2*hidden)
        w = torch.softmax(self.attn(out), dim=1)         # (batch, steps, 1)
        return self.head((w * out).sum(dim=1)).squeeze(1)


MODELS = {"cnn1d": CNN1D, "cnn_bilstm": CNNBiLSTM, "cnn_bilstm_v2": CNNBiLSTM}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_epoch(model, loader, device, optimizer=None, scaler=None, progress=None):
    """One pass over a loader. Trains if an optimizer is given. Returns (mean loss, probabilities, labels)."""
    train = optimizer is not None
    model.train(train)
    loss_fn = nn.BCEWithLogitsLoss()
    total, probs, labels = 0.0, [], []
    use_amp = device.type == "cuda"
    with torch.set_grad_enabled(train):
        for b, (x, y) in enumerate(loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits.float(), y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total += loss.item() * len(y)
            probs.append(torch.sigmoid(logits.float()).detach().cpu().numpy())
            labels.append(y.cpu().numpy())
            if progress is not None:
                progress(b, len(loader))
    return total / len(loader.dataset), np.concatenate(probs), np.concatenate(labels)


@torch.no_grad()
def predict_proba(model, batch, device=None):
    """batch: preprocessed traces (n, 6000, 3). Returns n probabilities."""
    device = device or next(model.parameters()).device
    model.eval()
    x = torch.from_numpy(np.ascontiguousarray(np.asarray(batch, dtype=np.float32).transpose(0, 2, 1))).to(device)
    return torch.sigmoid(model(x)).cpu().numpy()
