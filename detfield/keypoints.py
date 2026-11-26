"""3D keypoint selection and the classical 3D detectors used as baselines."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def radius_nms_3d(pts: np.ndarray, score: np.ndarray, radius: float, k: int) -> np.ndarray:
    """Greedy non-maximum suppression in 3D: indices of at most k points in descending score."""
    order = np.argsort(-score)
    taken, out = np.zeros(len(pts), dtype=bool), []
    r2 = radius * radius
    for i in order:
        if taken[i]:
            continue
        out.append(i)
        if len(out) >= k:
            break
        taken |= ((pts - pts[i]) ** 2).sum(1) < r2
    return np.array(out, dtype=np.int64)


def fps(pts: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    idx = [rng.randint(len(pts))]
    d = ((pts - pts[idx[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        idx.append(j)
        d = np.minimum(d, ((pts - pts[j]) ** 2).sum(1))
    return np.array(idx, dtype=np.int64)


def iss_keypoints(pts: np.ndarray, k: int, scale: float, seed: int = 0) -> np.ndarray:
    """ISS (Open3D) with the salient radius set to `scale` times the median point
    spacing. Open3D returns no saliency, so more than k detections are reduced
    to k by farthest-point sampling."""
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))
    sp = float(np.median(np.asarray(pc.compute_nearest_neighbor_distance())))
    kp = o3d.geometry.keypoint.compute_iss_keypoints(pc, salient_radius=scale * sp,
                                                    non_max_radius=0.5 * scale * sp)
    q = np.asarray(kp.points)
    if len(q) == 0:
        return np.zeros((0,), dtype=np.int64)
    tree = o3d.geometry.KDTreeFlann(pc)
    idx = np.array([tree.search_knn_vector_3d(p, 1)[1][0] for p in q], dtype=np.int64)
    if len(idx) <= k:
        return idx
    return idx[fps(pts[idx], k, seed)]


def iss_saliency(S: np.ndarray, r: float) -> np.ndarray:
    """ISS saliency (smallest covariance eigenvalue) within radius r; -inf where the
    eigenvalue-ratio tests fail. Used on sparse point clouds."""
    t = cKDTree(S)
    sal = np.full(len(S), -np.inf)
    for i, nb in enumerate(t.query_ball_point(S, r)):
        if len(nb) < 5:
            continue
        Q = S[nb] - S[nb].mean(0)
        ev = np.sort(np.linalg.eigvalsh(Q.T @ Q / len(nb)))[::-1]
        if ev[1] / max(ev[0], 1e-12) < 0.975 and ev[2] / max(ev[1], 1e-12) < 0.975:
            sal[i] = ev[2]
    return sal


def _harris_response(fx, fy, fxx, fxy, fyy, k_harris):
    EA = fx * fx + 2 * fxx * fxx + 2 * fxy * fxy
    EB = fy * fy + 2 * fyy * fyy + 2 * fxy * fxy
    EC = fx * fy + 2 * fxx * fxy + 2 * fxy * fyy
    return (EA * EB - EC * EC) - k_harris * (EA + EB) ** 2


def harris3d_scores(pts: np.ndarray, knn: int = 32, k_harris: float = 0.04,
                    max_cand: int = 40000, seed: int = 0) -> np.ndarray:
    """Harris-3D (Sipiran and Bustos, 2011): fit z = f(x, y) to the k nearest
    neighbors in their PCA frame and evaluate the Harris response of the fitted
    quadric. Computed on at most `max_cand` random points; the others get -inf."""
    import open3d as o3d
    n = len(pts)
    rng = np.random.RandomState(seed)
    cand = np.arange(n) if n <= max_cand else rng.choice(n, max_cand, replace=False)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))
    tree = o3d.geometry.KDTreeFlann(pc)
    nb = np.empty((len(cand), knn), dtype=np.int64)
    for i, ci in enumerate(cand):
        _, ids, _ = tree.search_knn_vector_3d(pts[ci], knn)
        ids = list(ids)
        while len(ids) < knn:
            ids.append(int(ci))
        nb[i] = ids[:knn]
    P = pts[nb].astype(np.float64)
    P = P - P.mean(axis=1, keepdims=True)
    _, evec = np.linalg.eigh(np.einsum('mki,mkj->mij', P, P) / knn)
    Q = np.einsum('mki,mij->mkj', P, evec[:, :, ::-1])
    x, y, z = Q[:, :, 0], Q[:, :, 1], Q[:, :, 2]
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)
    AtA = np.einsum('mki,mkj->mij', A, A) + np.eye(6)[None] * 1e-12
    coef = np.linalg.solve(AtA, np.einsum('mki,mk->mi', A, z)[..., None])[..., 0]
    resp = _harris_response(coef[:, 1], coef[:, 2], 2 * coef[:, 3], coef[:, 4], 2 * coef[:, 5], k_harris)
    out = np.full(n, -np.inf, dtype=np.float64)
    out[cand] = np.nan_to_num(resp, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
    return out


def continuous_harris3d(S: np.ndarray, Q: np.ndarray, k: int, k_harris: float = 0.04,
                        B: int = 40000) -> np.ndarray:
    """Continuous Harris-3D: at each query location, fit the quadric to the k
    nearest points of S and evaluate the response at the projection of the query."""
    _, nb = cKDTree(S).query(Q, k, workers=4)
    out = np.empty(len(Q))
    for s in range(0, len(Q), B):
        P = S[nb[s:s + B]]
        mu = P.mean(1, keepdims=True)
        P = P - mu
        _, ev = np.linalg.eigh(np.einsum('mki,mkj->mij', P, P) / k)
        R = ev[:, :, ::-1]
        L = np.einsum('mki,mij->mkj', P, R)
        x, y, z = L[..., 0], L[..., 1], L[..., 2]
        A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
        AtA = np.einsum('mki,mkj->mij', A, A) + np.eye(6)[None] * 1e-12
        a = np.linalg.solve(AtA, np.einsum('mki,mk->mi', A, z)[..., None])[..., 0]
        lq = np.einsum('mi,mij->mj', Q[s:s + B] - mu[:, 0], R)
        xq, yq = lq[:, 0], lq[:, 1]
        fx = a[:, 1] + 2 * a[:, 3] * xq + a[:, 4] * yq
        fy = a[:, 2] + a[:, 4] * xq + 2 * a[:, 5] * yq
        out[s:s + B] = _harris_response(fx, fy, 2 * a[:, 3], a[:, 4], 2 * a[:, 5], k_harris)
    return np.nan_to_num(out, nan=-np.inf)
