"""Registration in pixel coordinates. All transforms map B (source) to A (target)."""
import cv2
import numpy as np



def transform(points, h):
    return points @ h[:2, :2].T + h[:2, 2]


def fit(src, dst, weights=None):
    """Weighted closed form SE(2) fit, without reflection or scale."""
    x = np.average(src, axis=0, weights=weights)
    y = np.average(dst, axis=0, weights=weights)
    a, b = src - x, dst - y
    if weights is not None:
        a = a * weights[:, None]
    angle = np.arctan2(np.sum(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]), np.sum(a*b))
    cs, sn = np.cos(angle), np.sin(angle)
    h = np.array([[cs, -sn, 0], [sn, cs, 0], [0., 0., 1.]])
    h[:2, 2] = y - h[:2, :2] @ x
    return h


def match(source, target, ratio=.90):
    """Symmetric Lowe test in the Hellinger metric, one match per pixel."""
    ks, ds = source[:2]
    kt, dt = target[:2]
    if min(len(ds), len(dt)) < 2:
        empty = (np.empty((0, 2)), np.empty((0, 2)))
        return empty
    ds, dt = [np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-8)) for d in (ds, dt)]
    bf = cv2.BFMatcher(cv2.NORM_L2)
    reverse = bf.knnMatch(dt, ds, k=2)
    candidates = []
    for m, n in bf.knnMatch(ds, dt, k=2):
        r, s = reverse[m.trainIdx]
        if r.trainIdx != m.queryIdx or m.distance >= ratio * min(n.distance, s.distance):
            continue
        a, b = ks[m.queryIdx], kt[m.trainIdx]
        candidates.append((m.distance, a.pt, b.pt))
    # Multiple SIFT orientations at one location must not inflate consensus.
    used_src, used_dst, pairs = set(), set(), []
    for _, a, b in sorted(candidates):
        u, v = tuple(map(round, a)), tuple(map(round, b))
        if u not in used_src and v not in used_dst:
            pairs.append((a, b))
            used_src.add(u)
            used_dst.add(v)
    src, dst = np.array(pairs).reshape(-1, 2, 2).transpose(1, 0, 2)
    return src, dst


def robust_fit(src, dst, resolution, gate_m=.75):
    """Two-point RANSAC with metric baseline and distance consistency tests."""
    n = len(src)
    failed = None, np.zeros(n, bool)
    if n < 5:
        return failed
    gate = gate_m / resolution
    if n <= 500:
        u, v = np.triu_indices(n, 1)
    else:
        u, v = np.random.default_rng(42).integers(n, size=(2, 120000))
    p, q = src[v]-src[u], dst[v]-dst[u]
    dp, dq = np.linalg.norm(p, axis=1), np.linalg.norm(q, axis=1)
    good = (dp > 4 / resolution) & (abs(dp-dq) < 2*gate)
    u, v, p, q = u[good], v[good], p[good], q[good]
    if not len(u):
        return failed
    # Evaluate hypotheses in batches using complex numbers for 2D rotations.
    def complex_xy(x):
        return x[:, 0] + 1j*x[:, 1]
    rot = complex_xy(q) / complex_xy(p)
    rot /= abs(rot)
    x, y = complex_xy(src), complex_xy(dst)
    shift = ((y[u]+y[v]) - rot*(x[u]+x[v])) * .5
    best = 0
    mask = failed[1]
    for k in range(0, len(u), 256):
        error = abs(rot[k:k+256, None] * x + shift[k:k+256, None] - y)
        score = np.sum(np.maximum(0, 1 - (error/gate)**2), axis=1)
        j = score.argmax()
        if score[j] > best:
            best, mask = score[j], error[j] < gate
    for _ in range(4):
        if mask.sum() < 5:
            return failed
        # Robust consensus fit on the SAME SIFT correspondences only.
        a, b = src[mask], dst[mask]
        h = fit(a, b)
        for _ in range(6):
            d = np.linalg.norm(transform(a, h)-b, axis=1)
            h = fit(a, b, 1 / (1 + d*d))
        new = np.linalg.norm(transform(src, h) - dst, axis=1) < gate
        if np.array_equal(mask, new):
            break
        mask = new
    if mask.sum() < 5 or np.linalg.norm(np.ptp(src[mask], axis=0))*resolution < 6:
        return failed
    return h, mask
