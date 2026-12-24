import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from forecast import CausalBlock
from motionbert import create_encoder, h36m_input, load_pretrained_encoder


# OmniFall class 1 is the falling motion and class 2 is the resulting fallen state.
NORMAL, FALL, FALLEN = range(3)
STARTUP_FRAMES = 4


def usable_pose(valid, times, sample_hz):
    return (len(valid) >= STARTUP_FRAMES and valid[-min(3, len(valid)):].any()
            and valid.sum() >= math.ceil(0.6 * len(valid))
            and np.max(np.diff(times)) <= 2.1 / sample_hz)


def pose_window(frames, history):
    if len(frames) < history:
        return np.pad(frames, ((history - len(frames), 0), (0, 0)))
    return frames


@dataclass
class DetectionClip:
    clip: dict
    x: np.ndarray
    times: np.ndarray
    ends: np.ndarray
    targets: np.ndarray
    usable: np.ndarray

    @property
    def decision_times(self):
        return self.times[self.ends]


def load_detection_clips(cache, records, history, stride, sample_hz):
    clips = []
    for clip in records:
        with np.load(cache / "poses" / clip["cache"], allow_pickle=False) as data:
            x, t, valid = data["x"], data["t"], data["valid"]
        ends = np.arange(STARTUP_FRAMES - 1, len(t), stride)
        decision_times = t[ends]
        targets = np.full(len(ends), -1, dtype=np.int64)
        # Apply normal labels first. Fall takes precedence for occasional annotation overlaps.
        for start, stop, label in sorted(clip["segments"], key=lambda row: (row[2] == FALL, row[2] == FALLEN)):
            match = (decision_times >= start) & (decision_times < stop)
            targets[match] = label if label in (FALL, FALLEN) else NORMAL
        eligible = []
        for end in ends:
            begin = max(0, end + 1 - history)
            eligible.append(usable_pose(valid[begin:end + 1], t[begin:end + 1], sample_hz))
        clips.append(DetectionClip(clip, x, t, ends, targets, np.asarray(eligible, dtype=bool)))
    return clips


class DetectionWindows(torch.utils.data.Dataset):
    def __init__(self, clips, history, annotated_only):
        self.clips = clips
        self.history = history
        self.indices = []
        for i, clip in enumerate(clips):
            valid = clip.usable & (clip.targets >= 0) if annotated_only else clip.usable
            self.indices.extend((i, j) for j in np.flatnonzero(valid))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i, j = self.indices[index]
        clip = self.clips[i]
        end = clip.ends[j] + 1
        window = pose_window(clip.x[max(0, end - self.history):end], self.history)
        return window, clip.targets[j]


class DetectionHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pose = nn.Sequential(nn.LayerNorm(1536), nn.Dropout(0.25), nn.Linear(1536, width), nn.GELU())
        self.project = nn.Sequential(nn.Linear(237, width), nn.LayerNorm(width), nn.GELU())
        self.temporal = nn.Sequential(*(CausalBlock(width, d) for d in (1, 2, 4)))
        self.classify = nn.Sequential(nn.LayerNorm(3 * width), nn.Dropout(0.2), nn.Linear(3 * width, 3))

    def forward(self, x, embedding):
        temporal = self.temporal(self.project(x).transpose(1, 2))
        physical = torch.cat((temporal[..., -1], temporal.amax(dim=-1)), dim=-1)
        features = torch.cat((self.pose(embedding), physical), dim=-1)
        return self.classify(features)


class FallDetector(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.encoder = create_encoder().requires_grad_(False).eval()
        self.detector = DetectionHead(width)

    def load_pretrained(self, path):
        load_pretrained_encoder(self.encoder, path)

    @torch.no_grad()
    def encode(self, x):
        with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=x.is_cuda):
            motion = self.encoder.get_representation(h36m_input(x)).float()
        span = max(1, motion.shape[1] // 3)
        recent = motion[:, -span:]
        last = recent.mean(dim=(1, 2))
        change = last - motion[:, :span].mean(dim=(1, 2))
        # Keep upper/lower body asymmetry available for falls with occlusion or foreshortening.
        upper_minus_lower = recent[:, :, 7:].mean(dim=(1, 2)) - recent[:, :, 1:7].mean(dim=(1, 2))
        return torch.cat((last, change, upper_minus_lower), dim=-1)

    def forward(self, x):
        return self.detector(x, self.encode(x))


class DetectionAlarm:
    """Use the same state machine in offline scoring and live video."""
    def __init__(self, threshold, step_seconds, consecutive=2):
        self.threshold = threshold
        self.consecutive = consecutive
        self.release = max(1, math.ceil(0.4 / step_seconds))
        self.high = 0
        self.low = 0
        self.active = False

    def step(self, score):
        started = False
        if self.active:
            self.low = self.low + 1 if not np.isfinite(score) or score < 0.8 * self.threshold else 0
            if self.low >= self.release:
                self.active = False
                self.high = 0
        else:
            self.high = self.high + 1 if score >= self.threshold else 0
            if self.high >= self.consecutive:
                self.active = True
                self.low = 0
                started = True
        return self.active, started

