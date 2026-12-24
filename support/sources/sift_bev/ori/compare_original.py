"""Direct baseline, using the unmodified PythonSIFT and demo settings."""
from pathlib import Path
import sys
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pysift


def compute(image):
    cv2.setNumThreads(1)
    start = perf_counter()
    keys, desc = pysift.computeKeypointsAndDescriptors(image)
    seconds = perf_counter() - start
    points = np.array([(*k.pt, k.size, k.angle, k.response, k.octave) for k in keys])
    return points, desc, seconds


def load(record):
    points, d, sec = record
    return [cv2.KeyPoint(*p[:5], int(p[5])) for p in points], d, float(sec)


def original_features(views):
    with ProcessPoolExecutor(max_workers=min(4, len(views))) as pool:
        return [load(item) for item in pool.map(compute, [v.image for v in views])]


def original_demo(b, a):
    """Template matching demo with B as template, A as scene. No deduplication."""
    x = y = np.empty((0, 2), np.float32)
    if min(len(b[0]), len(a[0])) >= 2:
        flann = cv2.FlannBasedMatcher(dict(algorithm=0, trees=5), dict(checks=50))
        good = [m for m, n in flann.knnMatch(b[1], a[1], k=2) if m.distance < .7*n.distance]
        x = np.float32([b[0][m.queryIdx].pt for m in good]).reshape(-1, 2)
        y = np.float32([a[0][m.trainIdx].pt for m in good]).reshape(-1, 2)
        if len(good) > 10:
            h, mask = cv2.findHomography(x[:, None], y[:, None], cv2.RANSAC, 5.)
            if h is not None:
                return x, y, h, mask.ravel().astype(bool)
    return x, y, None, np.zeros(len(x), bool)

