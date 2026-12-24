"""Texture-adaptive PythonSIFT. Derived from ../ori/pysift.py (Russell Islam, MIT).

Keep the original pyramid, subpixel fit, Hessian rejection and octave encoding.
Vectorize the neighbourhood scans, orientation and descriptor histogram votes.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ori"))
import pysift as original
from quality import texture_threshold


def candidates(dogs, threshold, border):
    """Same sign and 26-neighbour comparisons as isPixelAnExtremum."""
    for layer in range(1, len(dogs)-1):
        lo, mid, hi = dogs[layer-1:layer+2]
        peak = cv2.dilate(np.maximum(np.maximum(lo, mid), hi), None)
        pit = cv2.erode(np.minimum(np.minimum(lo, mid), hi), None)
        mask = ((mid > threshold) & (mid == peak)) | ((mid < -threshold) & (mid == pit))
        mask[:border] = mask[-border:] = False
        mask[:, :border] = mask[:, -border:] = False
        for y, x in zip(*np.nonzero(mask)):
            yield int(y), int(x), layer


def patch(image, x, y, radius):
    """Offsets and central differences, excluding the one-pixel image border."""
    h, w = image.shape
    x, y = round(x), round(y)
    i, j = np.mgrid[max(1, y-radius):min(h-1, y+radius+1),
                    max(1, x-radius):min(w-1, x+radius+1)]
    dx = image[i, j+1] - image[i, j-1]
    dy = image[i-1, j] - image[i+1, j]
    return i-y, j-x, np.sqrt(dx*dx + dy*dy), np.rad2deg(np.arctan2(dy, dx))


def orient(kp, octave, image):
    scale = 1.5 * kp.size / 2**(octave+1)
    x, y = np.array(kp.pt) / 2**octave
    i, j, mag, theta = patch(image, x, y, round(3*scale))
    weights = mag * np.exp(-.5 * (i*i + j*j) / scale**2)
    hist = np.bincount((np.rint(theta.astype(float) / 10).astype(int) % 36).ravel(),
                       weights.ravel(), minlength=36)
    smooth = sum(a*np.roll(hist, k) for k, a in enumerate([1, 4, 6, 4, 1], -2)) / 16
    left, right = np.roll(smooth, 1), np.roll(smooth, -1)
    peaks = (smooth > left) & (smooth > right) & (smooth >= .8*smooth.max())
    for k in np.flatnonzero(peaks):
        frac = .5 * (left[k]-right[k]) / (left[k]-2*smooth[k]+right[k])
        angle = (-10 * (k+frac)) % 360
        yield cv2.KeyPoint(*kp.pt, kp.size, float(angle), kp.response, kp.octave)


def descriptor(kp, gaussians):
    octave, layer, scale = original.unpackOctave(kp)
    img = gaussians[octave+1, layer]
    width = 1.5 * scale * kp.size
    radius = round(width * np.sqrt(2) * 2.5)
    i, j, mag, theta = patch(img, *(np.array(kp.pt)*scale), radius)
    angle = 360 - kp.angle
    cs, sn = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    row = (i*cs + j*sn) / width
    col = (j*cs - i*sn) / width
    valid = (abs(row) < 2.5) & (abs(col) < 2.5)
    row, col = row[valid], col[valid]
    weight = mag[valid] * np.exp(-.125 * (row*row + col*col))
    bins = np.array([row + 2.5, col + 2.5, (theta[valid].astype(float) - angle)/45])
    base = np.floor(bins).astype(int)
    r, c, t = base
    dr, dc, dt = bins - base
    hist = np.zeros(6*6*8)
    for u, wu in enumerate((1-dr, dr)):
        for v, wv in enumerate((1-dc, dc)):
            for w, ww in enumerate((1-dt, dt)):
                idx = ((r+u)*6 + c+v)*8 + (t+w) % 8
                hist += np.bincount(idx, weight*wu*wv*ww, minlength=hist.size)
    vec = hist.reshape(6, 6, 8)[1:-1, 1:-1].ravel()
    vec = np.minimum(vec, .2 * np.linalg.norm(vec))
    return np.clip(np.rint(512 * vec / max(np.linalg.norm(vec), 1e-7)), 0, 255)


def metric_descriptors(image, keys, resolution, span=10.):
    """SIFT trilinear votes in a common metric frame, 4 cells across span metres."""
    if not keys:
        return np.empty((0, 128), np.float32)
    # 8 samples per spatial bin, plus half-bin interpolation margins.
    side = 40
    axis = (np.arange(side, dtype=np.float32) - (side-1)/2) / 8
    col, row = np.meshgrid(axis, axis)
    width = span/(4*resolution)
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), max(.6, .20/resolution))
    gx = cv2.Sobel(smooth, -1, 1, 0)
    gy = cv2.Sobel(smooth, -1, 0, 1)
    gradients = np.dstack((gx, gy))
    spatial = []
    for u in range(4):
        for v in range(4):
            w = np.maximum(0, 1-abs(row-u+1.5))*np.maximum(0, 1-abs(col-v+1.5))
            spatial.append((w*np.exp(-.125*(row*row+col*col))).ravel())
    spatial = np.array(spatial, np.float32)
    results = []
    for start in range(0, len(keys), 64):
        batch = keys[start:start+64]
        x, y, angle = np.float32([(*k.pt, k.angle) for k in batch]).T[:, :, None, None]
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        mx = x + width*(col*c-row*s)
        my = y + width*(col*s+row*c)
        samples = cv2.remap(gradients, mx.reshape(-1,side), my.reshape(-1,side),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        dx, dy = samples.reshape(len(batch),side,side,2).transpose(3,0,1,2)
        magnitude, degrees = cv2.cartToPolar(dx, dy, angleInDegrees=True)
        idx = ((degrees-angle)/45).ravel()
        lower = np.floor(idx).astype(np.int32)
        fraction = idx-lower
        votes = np.zeros((len(idx),8), np.float32)
        pos = np.arange(len(idx))
        votes[pos, lower%8] = magnitude.ravel()*(1-fraction)
        votes[pos, (lower+1)%8] = magnitude.ravel()*fraction
        hist = (spatial @ votes.reshape(len(batch), -1, 8)).reshape(-1,128)
        hist = np.minimum(hist, .2*np.linalg.norm(hist, axis=1, keepdims=True))
        results.append(hist / np.maximum(np.linalg.norm(hist, axis=1, keepdims=True), 1e-7))
    return np.vstack(results)


def extract(image, adaptive=True, window=31, *, resolution=.15, metric=None):
    """Set adaptive=False to use the original threshold and descriptor by default."""
    if metric is None:
        metric = adaptive
    if image.ndim != 2 or image.dtype != np.uint8 or min(image.shape) < 32:
        raise ValueError("Expected a grayscale uint8 image of at least 32x32")
    levels, sigma, border = 3, 1.6, 5
    field = texture_threshold(image, window) if adaptive else np.full(image.shape, .04, np.float32)
    base = original.generateBaseImage(image.astype(np.float32), sigma, .5)
    gs = original.generateGaussianImages(base, original.computeNumberOfOctaves(base.shape),
                                         original.generateGaussianKernels(sigma, levels))
    dogs = original.generateDoGImages(gs)
    keypoints = []
    for oct_idx, volume in enumerate(dogs):
        h, w = volume[0].shape
        if min(h, w) <= 2*border:
            break
        local = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)
        coarse = np.floor(.5 * local / levels * 255)
        for y, x, layer in candidates(volume, coarse, border):
            # Test the definitive threshold only at the refined extremum.
            result = original.localizeExtremumViaQuadraticFit(
                y, x, layer, oct_idx, levels, volume, sigma, 0., border)
            if result is None:
                continue
            kp, layer = result
            u, v = np.rint(np.array(kp.pt) / 2**oct_idx).astype(int)
            if kp.response * levels >= local[v, u]:
                keypoints.extend(orient(kp, oct_idx, gs[oct_idx, layer]))
    keypoints = original.convertKeypointsToInputImageSize(original.removeDuplicateKeypoints(keypoints))
    if metric:
        desc = metric_descriptors(image, keypoints, resolution)
    else:
        desc = np.array([descriptor(k, gs) for k in keypoints], np.float32).reshape(-1, 128)
    return keypoints, desc, field
