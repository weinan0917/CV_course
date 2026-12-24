import math
import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np


CORE = np.array([11, 12, 23, 24])
BODY = np.arange(11, 33)
FEATURE_DIM = 33 * 7 + 6


class PoseReader:
    def __init__(self, model):
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.4,
            min_pose_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self.detector = mp.tasks.vision.PoseLandmarker.create_from_options(options)

    def read(self, frame, time_s):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        poses = self.detector.detect_for_video(image, round(1000 * time_s)).pose_landmarks
        if not poses:
            return np.zeros((33, 4), dtype=np.float32)
        return np.array([(p.x, p.y, p.z, p.visibility) for p in poses[0]], dtype=np.float32)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.detector.close()


class PoseFeatures:
    """Independent constant-velocity Kalman filters for each landmark coordinate."""

    def __init__(self, kalman=True):
        self.kalman = kalman
        self.position = np.zeros((33, 3), dtype=np.float32)
        self.velocity = np.zeros_like(self.position)
        self.age = np.full(33, np.inf)
        self.p00 = np.full((33, 1), 0.01)
        self.p01 = np.zeros((33, 1))
        self.p11 = np.full((33, 1), 0.25)
        self.last_time = None

    def step(self, pose, time_s, aspect):
        dt = 1 / 15 if self.last_time is None else max(time_s - self.last_time, 0.001)
        self.last_time = time_s
        measurement = np.nan_to_num(pose[:, :3], nan=0.0) * [aspect, 1.0, aspect]
        confidence = np.clip(np.nan_to_num(pose[:, 3], nan=0.0), 0, 1)
        observed = (confidence >= 0.3) & np.isfinite(pose[:, :3]).all(axis=1)
        self.age += dt
        reset = observed & (self.age > 0.4)

        if self.kalman:
            self.position += dt * self.velocity
            p00 = self.p00 + 2 * dt * self.p01 + dt**2 * self.p11 + 10 * dt**4 / 4
            p01 = self.p01 + dt * self.p11 + 10 * dt**3 / 2
            p11 = self.p11 + 10 * dt**2
            noise = (0.012 / np.maximum(confidence, 0.3))[:, None] ** 2
            k0 = np.where(observed[:, None], p00 / (p00 + noise), 0.0)
            k1 = np.where(observed[:, None], p01 / (p00 + noise), 0.0)
            residual = measurement - self.position
            self.position += k0 * residual
            self.velocity += k1 * residual
            self.p00 = (1 - k0) * p00
            self.p01 = (1 - k0) * p01
            self.p11 = p11 - k1 * p01
        else:
            self.velocity.fill(0)
            current = observed & ~reset
            self.velocity[current] = (measurement[current] - self.position[current]) / dt
            self.position[observed] = measurement[observed]

        self.position[reset] = measurement[reset]
        self.velocity[reset] = 0
        self.p00[reset], self.p01[reset], self.p11[reset] = 0.01, 0, 0.25
        self.age[observed] = 0
        tracked = self.age <= 0.24
        usable = bool(observed[CORE].sum() >= 3 and observed[BODY].sum() >= 8 and tracked[CORE].all())
        if not usable:
            return np.zeros(FEATURE_DIM, dtype=np.float32), False

        hip = self.position[23:25].mean(axis=0)
        shoulder = self.position[11:13].mean(axis=0)
        hip_velocity = self.velocity[23:25].mean(axis=0)
        torso = shoulder - hip
        scale = max(np.linalg.norm(torso), 0.025)
        local = (self.position - hip) / scale
        speed = (self.velocity - hip_velocity) / scale
        local[~tracked] = 0
        speed[~tracked] = 0
        values = np.r_[
            np.clip(local.ravel(), -8, 8),
            np.clip(speed.ravel(), -15, 15),
            confidence * observed,
            np.clip(hip_velocity[:2] / scale, -15, 15), torso / scale, hip[1],
        ]
        return values.astype(np.float32), True


def sampled_frames(capture, sample_hz, *, live=False):
    """Yield the first available frame at or after each sampling tick."""
    from time import monotonic

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not live and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("Video FPS is unavailable")
    start = monotonic()
    timestamp = 0.0
    next_tick = 0
    frame_index = 0
    while capture.grab():
        timestamp = monotonic() - start if live else frame_index / fps
        frame_index += 1
        if timestamp + 1e-8 < next_tick / sample_hz:
            continue
        ok, frame = capture.retrieve()
        if not ok:
            raise ValueError(f"Cannot decode frame {frame_index - 1}")
        yield timestamp, frame
        next_tick = math.floor(timestamp * sample_hz + 1e-7) + 1

