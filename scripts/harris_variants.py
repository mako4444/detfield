"""Harris-3D with other neighborhoods, for the tuned baselines of Sections 3.7 and 3.8.

Objects (normalized coordinates): k = 128, 512 nearest neighbors and fixed radii 0.02, 0.04, 0.08,
  on at most 40,000 random points (seed 0) as in the standard arm.
Scenes: k = 16, 64, 128 and fixed radii of 20, 40, 80 mm, on every point.
In the radius mode, the neighbor points are thinned to about 200 per neighborhood,
and points with fewer than 12 neighbors get -inf.
Writes <out>/<tag>/<group>/<name>.npy aligned with pc.npy.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detfield.localize.scenes import load_crop  # noqa: E402

RADIUS_CAP, TARGET_NN = 400, 200


def _decimate_for_radius(pts, radius, seed):
    k = min(9, len(pts))
    sp = float(np.median(cKDTree(pts).query(pts[::max(1, len(pts) // 2000)], k=k)[0][:, -1]))
    sp = max(sp, 1e-9) / max(k - 1, 1) ** 0.5
    expect = np.pi * radius ** 2 / sp ** 2
    if expect <= TARGET_NN:
        return pts
    keep = max(TARGET_NN / expect, 1.0 / len(pts))
    return pts[np.random.RandomState(seed).random_sample(len(pts)) < keep]


def _harris_core(pts, cand, knn, radius, k_harris, min_nn, seed):
    if knn is not None:
        _, nb = cKDTree(pts).query(pts[cand], k=min(knn, len(pts)))
        nb = np.atleast_2d(nb)
        w = np.ones(nb.shape, np.float64)
        src = pts
    else:
        src = _decimate_for_radius(pts, radius, seed)
        dist, nb = cKDTree(src).query(pts[cand], k=min(RADIUS_CAP, len(src)), distance_upper_bound=radius)
        nb = np.atleast_2d(nb)
        w = np.isfinite(np.atleast_2d(dist)).astype(np.float64)
        nb = np.where(w > 0, nb, 0)
    cnt = w.sum(1)
    P = src[nb].astype(np.float64)
    P = P - (P * w[:, :, None]).sum(1, keepdims=True) / np.maximum(cnt, 1)[:, None, None]
    P = P * w[:, :, None]
    _, evec = np.linalg.eigh(np.einsum("mki,mkj->mij", P, P) / np.maximum(cnt, 1)[:, None, None])
    Q = np.einsum("mki,mij->mkj", P, evec[:, :, ::-1])
    x, y, z = Q[:, :, 0], Q[:, :, 1], Q[:, :, 2]
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1) * w[:, :, None]
    AtA = np.einsum("mki,mkj->mij", A, A) + np.eye(6)[None] * 1e-12
    c = np.linalg.solve(AtA, np.einsum("mki,mk->mi", A, z * w)[..., None])[..., 0]
    fx, fy, fxx, fxy, fyy = c[:, 1], c[:, 2], 2 * c[:, 3], c[:, 4], 2 * c[:, 5]
    EA = fx * fx + 2 * fxx * fxx + 2 * fxy * fxy
    EB = fy * fy + 2 * fyy * fyy + 2 * fxy * fxy
    EC = fx * fy + 2 * fxx * fxy + 2 * fxy * fyy
    resp = (EA * EB - EC * EC) - k_harris * (EA + EB) ** 2
    return np.where(cnt >= min_nn, np.nan_to_num(resp, nan=-np.inf, posinf=-np.inf, neginf=-np.inf), -np.inf)


def harris(pts, knn=None, radius=None, max_cand=40000, seed=0, k_harris=0.04, min_nn=12, chunk=40000):
    n = len(pts)
    cand = np.arange(n) if (max_cand <= 0 or n <= max_cand) else np.random.RandomState(seed).choice(
        n, max_cand, replace=False)
    out = np.full(n, -np.inf, np.float64)
    for s in range(0, len(cand), chunk):
        sub = cand[s:s + chunk]
        out[sub] = _harris_core(pts, sub, knn, radius, k_harris, min_nn, seed)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["objects", "scenes"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for g, n in [l.split() for l in open(a.list) if l.strip()]:
        d = Path(a.root) / g / n
        if a.kind == "objects":
            P = np.load(d / "pc.npy").astype(np.float64)
            jobs = [(f"h_knn{k}", dict(knn=k)) for k in (128, 512)] + \
                   [(f"h_r{r:03d}", dict(radius=r / 100.0)) for r in (2, 4, 8)]
            max_cand = 40000
        else:
            P, Pw, _, _ = load_crop(d)
            scale = float(np.linalg.norm(Pw.max(0) - Pw.min(0)) / np.linalg.norm(P.max(0) - P.min(0)))
            jobs = [(f"h_knn{k}", dict(knn=k)) for k in (16, 64, 128)] + \
                   [(f"h_r{r}mm", dict(radius=r / 1000.0 / scale)) for r in (20, 40, 80)]
            max_cand = 0
        for tag, kw in jobs:
            f = Path(a.out) / tag / g / f"{n}.npy"
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, harris(P, max_cand=max_cand, seed=0, **kw).astype(np.float32))
        print(f"{g}/{n}", flush=True)


if __name__ == "__main__":
    main()
