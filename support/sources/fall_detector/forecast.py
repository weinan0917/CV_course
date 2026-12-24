import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dataset import HORIZONS, MIN_LEAD


@dataclass
class ClipWindows:
    clip: dict
    features: np.ndarray
    times: np.ndarray
    ends: np.ndarray
    labels: np.ndarray
    eligible: np.ndarray
    seconds: float


def usable_window(valid, times, sample_hz):
    return (bool(valid[-1]) and int(valid.sum()) >= math.ceil(0.7 * len(valid))
            and (len(times) < 2 or float(np.max(np.diff(times))) <= 2.1 / sample_hz))


def load_windows(cache, records, history, stride, sample_hz):
    clips = []
    for clip in records:
        with np.load(cache / "poses" / clip["cache"], allow_pickle=False) as data:
            x = data["x"]
            times = data["t"]
            valid = data["valid"]
        ends = np.arange(history - 1, len(times), stride)
        stop = min(clip["stop"], times[-1] + 1 / sample_hz) if len(times) else clip["start"]
        if clip["onset"] is None:
            # The last two seconds are censored for the largest prediction horizon.
            ends = ends[times[ends] + HORIZONS[-1] <= stop + 1e-8]
            leads = np.full(len(ends), np.inf)
        else:
            leads = clip["onset"] - times[ends]
            ends = ends[leads >= MIN_LEAD]
            leads = clip["onset"] - times[ends]
        labels = (leads[:, None] <= HORIZONS).astype(np.float32)
        eligible = np.array([
            usable_window(valid[i - history + 1:i + 1], times[i - history + 1:i + 1], sample_hz)
            for i in ends
        ], dtype=bool)
        # Decision opportunities cover grid points with and without a usable pose.
        clips.append(ClipWindows(clip, x, times, ends, labels, eligible, len(ends) * stride / sample_hz))
    return clips


class Windows(torch.utils.data.Dataset):
    def __init__(self, clips, history):
        self.clips = clips
        self.history = history
        self.indices = [(i, j) for i, c in enumerate(clips) for j in np.flatnonzero(c.eligible)]
        self.labels = np.concatenate([c.labels[c.eligible] for c in clips], axis=0)
    
    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i, j = self.indices[index]
        clip = self.clips[i]
        end = clip.ends[j] + 1
        return clip.features[end - self.history:end], self.labels[index]


class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.padding = 2 * dilation
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(0.15)

    def forward(self, x):
        y = self.conv(F.pad(x, (self.padding, 0))).transpose(1, 2)
        return x + self.dropout(F.gelu(self.norm(y))).transpose(1, 2)


class Forecaster(nn.Module):
    def __init__(self, input_dim, history, architecture="tcn", width=64):
        super().__init__()
        self.architecture = architecture
        self.project = nn.Sequential(nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU())
        if architecture == "tcn":
            layers = max(1, math.ceil(math.log2((history + 1) / 2)))
            self.temporal = nn.Sequential(*(CausalBlock(width, 2**i) for i in range(layers)))
        else:
            self.temporal = nn.LSTM(width, width, num_layers=2, dropout=0.15, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(0.2), nn.Linear(width, len(HORIZONS)))

    def forward(self, x):
        x = self.project(x)
        if self.architecture == "tcn":
            encoded = self.temporal(x.transpose(1, 2))[:, :, -1]
        else:
            _, (hidden, _) = self.temporal(x)
            encoded = hidden[-1]
        raw = self.head(encoded)
        # Nested odds keep the 2 s score at least as large as the shorter-horizon scores.
        return torch.cat((raw[:, :1], raw[:, :1] + F.softplus(raw[:, 1:]).cumsum(1)), dim=1)


def build_forecaster(input_dim, history, architecture, width):
    if architecture == "motionbert":
        from motionbert import MotionBERTForecaster

        return MotionBERTForecaster(input_dim, history, width)
    return Forecaster(input_dim, history, architecture, width)


def choose_device(device="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return torch.device(device)


@torch.inference_mode()
def probabilities(model, windows, batch_size, device):
    model.eval()
    if hasattr(model, "encode"):
        batch_size = min(batch_size, 32 if device.type == "cuda" else 8)
    loader = torch.utils.data.DataLoader(windows, batch_size=batch_size, pin_memory=device.type == "cuda")
    batches = [model(x.to(device, non_blocking=True)).sigmoid().cpu().numpy() for x, _ in loader]
    if not batches:
        raise ValueError("No usable pose windows. Check pose extraction and the history length.")
    return np.concatenate(batches)


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("task") == "detection":
        from detector import FallDetector

        model = FallDetector(checkpoint["width"])
    else:
        model = build_forecaster(**checkpoint["model"])
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval(), checkpoint

