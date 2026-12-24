"""Optional independent OPV2V pose evaluation. No registration code reads YAML."""
import numpy as np
import yaml

from scipy.spatial import cKDTree


def support(src, dst, h, resolution, tolerance=.45):
    """Symmetric mean of directional fractions with a nearby occupied cell."""
    if min(len(src), len(dst)) == 0:
        return 0.
    aligned = warp(src, h)
    return float(np.mean([np.mean(cKDTree(a).query(b)[0]*resolution <= tolerance)
                          for a, b in [(aligned, dst), (dst, aligned)]]))



def pose_matrix(path):
    with path.open(encoding="utf-8") as stream:
        data = yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    x, y, _, _, yaw, _ = data["lidar_pose"]
    t = np.deg2rad(float(yaw))
    return np.array([[np.cos(t), -np.sin(t), x], [np.sin(t), np.cos(t), y], [0., 0., 1.]])


def reference(pa, pb):
    a, b = pa.with_suffix(".yaml"), pb.with_suffix(".yaml")
    if not a.exists() or not b.exists():
        return None
    return np.linalg.inv(pose_matrix(a)) @ pose_matrix(b)


def yaw(h):
    return np.rad2deg(np.arctan2(h[1, 0], h[0, 0]))


def metrics(a, b, src, dst, mask, h, gt):
    res = a.resolution
    row = dict(matches=len(src), inliers=int(mask.sum()),
               inlier_rate=float(mask.mean()) if len(mask) else 0.,
               rmse_m=None, support=None, dx_m=None, dy_m=None, yaw_deg=None,
               translation_error_m=None, yaw_error_deg=None, correct_matches=None,
               correct_inliers=None)
    if gt is not None:
        pixel_gt = a.pixel @ gt @ np.linalg.inv(b.pixel)
        correct = np.linalg.norm(warp(src, pixel_gt)-dst, axis=1)*res <= .75
        row.update(correct_matches=int(correct.sum()), correct_inliers=int((correct & mask).sum()))
    if h is not None:
        metric = np.linalg.inv(a.pixel) @ h @ b.pixel
        residual = warp(src[mask], h)-dst[mask]
        row.update(rmse_m=float(res*np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
                   support=support(b.cells, a.cells, h, res), dx_m=metric[0, 2],
                   dy_m=metric[1, 2], yaw_deg=yaw(metric))
        if gt is not None:
            row.update(translation_error_m=float(np.linalg.norm(metric[:2, 2]-gt[:2, 2])),
                       yaw_error_deg=abs((yaw(metric)-yaw(gt)+180) % 360 - 180))
    return row


def warp(points, h):
    pts = np.column_stack((points, np.ones(len(points)))) @ h.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return pts[:, :2] / pts[:, 2:]


def assess(a, b, x, y, mask, h, gt, projective=False):
    """Shared true match and warp errors, also usable with a non-rigid homography."""
    row = metrics(a, b, x, y, mask, None if projective else h, gt)
    row.update(precision=None, median_warp_m=None, p90_warp_m=None)
    if gt is None:
        return row
    ref = a.pixel @ gt @ np.linalg.inv(b.pixel)
    row["precision"] = row["correct_matches"]/len(x) if len(x) else None
    if h is not None:
        target = warp(b.cells, ref)
        inside = ((target >= 0) & (target <= np.array(a.image.shape[::-1])-1)).all(1)
        if inside.any():
            errors = np.linalg.norm(warp(b.cells[inside], h)-target[inside], axis=1)*a.resolution
            if np.isfinite(errors).all():
                row.update(median_warp_m=float(np.median(errors)),
                           p90_warp_m=float(np.percentile(errors, 90)))
    return row


def repeatability(ka, kb, a, b, gt, tolerance=.30):
    """Symmetric repeatability of unique, unoriented locations inside the shared frame."""
    if gt is None or not ka or not kb:
        return None, None
    p, q = [np.unique(np.round([k.pt for k in keys], 3), axis=0) for keys in (ka, kb)]
    h = a.pixel @ gt @ np.linalg.inv(b.pixel)

    def inside(x, view):
        return ((x >= 0) & (x <= np.array(view.image.shape[::-1])-1)).all(1)

    p = p[inside(warp(p, np.linalg.inv(h)), b)]
    q = warp(q, h)
    q = q[inside(q, a)]
    if not len(p) or not len(q):
        return 0, None
    dist, idx = cKDTree(p).query(q)
    mutual = cKDTree(q).query(p)[1][idx] == np.arange(len(q))
    count = int(np.sum(mutual & (dist*a.resolution <= tolerance)))
    return count, 2*count / (len(p) + len(q))
