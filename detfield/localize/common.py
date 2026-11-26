"""Matching and pose estimation shared by the object and scene benchmarks."""
from __future__ import annotations

import numpy as np


def match_2d_to_3d(d3: np.ndarray, d2: np.ndarray, ratio: float, mutual: bool = False):
    """For each query 2D descriptor, the nearest 3D descriptor with Lowe's ratio test.
    Returns (index into d3, index into d2)."""
    if len(d3) == 0 or len(d2) == 0:
        return np.zeros((0,), int), np.zeros((0,), int)
    sim = d2 @ d3.T
    n2 = min(2, sim.shape[1])
    if n2 == 2:
        part = np.argpartition(-sim, 1, axis=1)[:, :2]
        ps = np.take_along_axis(sim, part, 1)
        top = np.take_along_axis(part, np.argsort(-ps, axis=1), 1)
    else:
        top = np.argmax(sim, axis=1)[:, None]
    best = top[:, 0]
    if n2 == 2:
        s1 = sim[np.arange(len(sim)), top[:, 0]]
        s2 = sim[np.arange(len(sim)), top[:, 1]]
        d1 = np.sqrt(np.clip(2 - 2 * s1, 0, None))
        dd2 = np.sqrt(np.clip(2 - 2 * s2, 0, None))
        keep = d1 < ratio * np.maximum(dd2, 1e-12)
    else:
        keep = np.ones(len(sim), bool)
    if mutual:
        keep &= np.argmax(sim, axis=0)[best] == np.arange(len(sim))
    sel = np.nonzero(keep)[0]
    return best[sel], sel


def pnp_ransac(P3: np.ndarray, uv: np.ndarray, Kmat: np.ndarray, reproj: float, iters: int):
    """EPnP inside RANSAC (OpenCV). Returns (ok, rvec, tvec, inliers)."""
    import cv2
    return cv2.solvePnPRansac(P3.astype(np.float64).reshape(-1, 1, 3), uv.astype(np.float64).reshape(-1, 1, 2),
                              Kmat, None, flags=cv2.SOLVEPNP_EPNP, reprojectionError=reproj,
                              confidence=0.999, iterationsCount=iters)


def pose_error(R, t, R_gt, t_gt):
    """Rotation error (degrees) and distance between camera centers."""
    e_R = float(np.degrees(np.arccos(np.clip((np.trace(R @ R_gt.T) - 1) / 2, -1, 1))))
    c, c_gt = -R.T @ t, -R_gt.T @ t_gt
    return e_R, float(np.linalg.norm(c - c_gt))
