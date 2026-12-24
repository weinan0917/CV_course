"""OPV2V raw PCD -> metric bird's eye view. No pose metadata is used here."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def read_pcd(path):
    """Read XYZ by field name. Ignore packed rgb (not a float intensity)."""
    with Path(path).open("rb") as f:
        header = {}
        for line in f:
            parts = line.decode("ascii").split()
            if not parts or parts[0].startswith("#"):
                continue
            header[parts[0].upper()] = parts[1:]
            if parts[0].upper() == "DATA":
                break
        fields = header["FIELDS"]
        count = list(map(int, header.get("COUNT", ["1"] * len(fields))))
        kind = header["DATA"][0].lower()
        if kind == "ascii":
            offsets = np.cumsum([0] + count[:-1])
            cloud = np.loadtxt(f, dtype=np.float32, ndmin=2,
                               usecols=[offsets[fields.index(k)] for k in "xyz"])
        elif kind == "binary":
            types = {"F": "f", "U": "u", "I": "i"}
            dtype = np.dtype([(k, "<" + types[t] + s, (c,)) for k, t, s, c in
                              zip(fields, header["TYPE"], header["SIZE"], count)])
            buf = np.fromfile(f, dtype=dtype)
            cloud = np.column_stack([buf[k][:, 0] for k in "xyz"]).astype(np.float32)
        else:
            raise ValueError(f"Unsupported PCD DATA {kind} in {path}")
    if "POINTS" in header and len(cloud) != int(header["POINTS"][0]):
        raise ValueError(f"PCD point count mismatch in {path}")
    return cloud[np.isfinite(cloud).all(axis=1)]


@dataclass
class View:
    image: np.ndarray
    cells: np.ndarray
    pixel: np.ndarray  # local metres -> (col, row)
    resolution: float
    points: int


def project(cloud, resolution=0.15, radius=60.0):
    """x forward, y right. Pixel centres on an odd grid, vehicle at the origin."""
    if not (0.05 <= resolution <= 0.5 and 10 <= radius <= 120 and radius / resolution <= 1200):
        raise ValueError("Choose 0.05–0.5 m/px, radius 10–120 m and at most 1200 px per side of origin")
    c = int(round(radius / resolution))
    n = 2 * c + 1
    pixel = np.array([[0, 1/resolution, c], [-1/resolution, 0, c], [0, 0, 1.]])
    x, y, z = cloud.T
    keep = ((np.maximum(abs(x), abs(y)) <= c * resolution) &
            ((abs(x) > 2.8) | (abs(y) > 1.25)) & (z > -1.48) & (z < 4.0))
    col = c + np.rint(y[keep] / resolution).astype(int)
    row = c - np.rint(x[keep] / resolution).astype(int)
    idx = row * n + col
    counts = np.bincount(idx, minlength=n*n).reshape(n, n)
    height = np.zeros((n, n), np.float32)
    np.maximum.at(height, (row, col), np.clip((z[keep] + 1.48) / 3.5, 0, 1))
    density = np.minimum(np.log1p(counts) / np.log(12.), 1.)
    signal = 0.42 * (counts > 0) + 0.33 * density + 0.25 * height
    # Widen sparse returns slightly at the feature scale, retain unblurred cells for support checks.
    signal = cv2.dilate(signal.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    im = np.rint(255 * cv2.GaussianBlur(signal, (0, 0), 1.05)).astype(np.uint8)
    cells = np.column_stack(np.nonzero(counts))[:, ::-1].astype(float)
    return View(im, cells, pixel, resolution, len(cloud))


def stitch(a, b, transform):
    """Warp B onto A with full canvas. Return intensity, colour diagnostic and origin offset."""
    def bounds(im):
        h, w = im.shape
        return np.float64([[0, 0], [0, h-1], [w-1, 0], [w-1, h-1]])
    corners = np.vstack([bounds(a), bounds(b) @ transform[:2, :2].T + transform[:2, 2]])
    start = np.floor(corners.min(0)).astype(int)
    size = np.ceil(corners.max(0)).astype(int) - start + 1
    offset = np.eye(3)
    offset[:2, 2] = -start
    wa = cv2.warpAffine(a, offset[:2], tuple(size))
    wb = cv2.warpAffine(b, (offset @ transform)[:2], tuple(size))
    # Blue/cyan A, orange B, white for co-located returns. Empty cells never darken hits.
    colour = np.dstack([wa, cv2.addWeighted(wa, .70, wb, .30, 0), wb])
    return np.maximum(wa, wb), colour, offset
