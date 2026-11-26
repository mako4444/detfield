"""Per-point geometric features and the helpers for sparse maps.

All quantities come from the quadric z = f(x, y) fitted to the k nearest
neighbors in their PCA frame (the same fit as Harris-3D):
  fro_k = fxx^2 + 2 fxy^2 + fyy^2        (about k1^2 + k2^2)
  g2_k  = (fxx fyy - fxy^2)^2            (about (k1 k2)^2)
  sv_k  = lambda_min / sum(lambda)       (surface variation)
  h_k   = Harris-3D response             (used only by the ablation)
The model uses fro, g2 and sv at k = 16, 32 and 64.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.spatial import cKDTree

FEATS9 = ['gf_fro16', 'gf_fro32', 'gf_fro64', 'gf_g2_16', 'gf_g2_32', 'gf_g2_64', 'gf_sv16', 'gf_sv32', 'gf_sv64']


def curv(pts: np.ndarray, nb: np.ndarray, B: int = 40000):
    fro = np.empty(len(nb))
    g2 = np.empty(len(nb))
    for s in range(0, len(nb), B):
        P = pts[nb[s:s + B]]
        P = P - P.mean(1, keepdims=True)
        _, evec = np.linalg.eigh(np.einsum('mki,mkj->mij', P, P) / P.shape[1])
        Q = np.einsum('mki,mij->mkj', P, evec[:, :, ::-1])
        x, y, z = Q[..., 0], Q[..., 1], Q[..., 2]
        A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
        AtA = np.einsum('mki,mkj->mij', A, A) + np.eye(6)[None] * 1e-12
        c = np.linalg.solve(AtA, np.einsum('mki,mk->mi', A, z)[..., None])[..., 0]
        fxx, fxy, fyy = 2 * c[:, 3], c[:, 4], 2 * c[:, 5]
        fro[s:s + B] = fxx ** 2 + 2 * fxy ** 2 + fyy ** 2
        g2[s:s + B] = (fxx * fyy - fxy ** 2) ** 2
    f = lambda a: np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return f(fro), f(g2)


def harris_sv(pts: np.ndarray, nb: np.ndarray, k_h: float = 0.04, B: int = 40000):
    h = np.empty(len(nb))
    sv = np.empty(len(nb))
    for s in range(0, len(nb), B):
        P = pts[nb[s:s + B]]
        P = P - P.mean(1, keepdims=True)
        kk = P.shape[1]
        w, evec = np.linalg.eigh(np.einsum('mki,mkj->mij', P, P) / kk)
        sv[s:s + B] = w[:, 0] / np.maximum(w.sum(1), 1e-18)
        Q = np.einsum('mki,mij->mkj', P, evec[:, :, ::-1])
        x, y, z = Q[..., 0], Q[..., 1], Q[..., 2]
        A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
        AtA = np.einsum('mki,mkj->mij', A, A) + np.eye(6)[None] * 1e-12
        c = np.linalg.solve(AtA, np.einsum('mki,mk->mi', A, z)[..., None])[..., 0]
        fx, fy, fxx, fxy, fyy = c[:, 1], c[:, 2], 2 * c[:, 3], c[:, 4], 2 * c[:, 5]
        EA = fx * fx + 2 * fxx * fxx + 2 * fxy * fxy
        EB = fy * fy + 2 * fyy * fyy + 2 * fxy * fxy
        EC = fx * fy + 2 * fxx * fxy + 2 * fxy * fyy
        h[s:s + B] = (EA * EB - EC * EC) - k_h * (EA + EB) ** 2
    return np.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0), sv


def point_features(P: np.ndarray, with_harris: bool = False, workers: int = 4) -> Dict[str, np.ndarray]:
    """The nine features (and optionally gf_h16, gf_h64) of every point of P."""
    k = min(64, len(P))
    _, nb = cKDTree(P).query(P, k, workers=workers)
    out = {}
    for kk in (16, 32, 64):
        out[f'gf_fro{kk}'], out[f'gf_g2_{kk}'] = curv(P, nb[:, :kk])
        h, out[f'gf_sv{kk}'] = harris_sv(P, nb[:, :kk])
        if with_harris and kk != 32:
            out[f'gf_h{kk}'] = h
    return out


def crop_scale(T: np.ndarray) -> float:
    """Scale s of a crop: pc.npy = s * world + t (normalized units per meter)."""
    return float(np.cbrt(abs(np.linalg.det(T[:3, :3]))))


def voxel_subsample(P_norm: np.ndarray, T: np.ndarray, spacing_m: float, seed: int = 0) -> np.ndarray:
    """Keep one random existing point per voxel of side `spacing_m` (meters). Sorted indices."""
    Pw = (P_norm - T[:3, 3]) / crop_scale(T)
    perm = np.random.default_rng(seed).permutation(len(P_norm))
    _, first = np.unique(np.floor(Pw[perm] / spacing_m).astype(np.int64), axis=0, return_index=True)
    return np.sort(perm[first])


def voxel_subsample_norm(P: np.ndarray, vox: float, rng) -> np.ndarray:
    """Same in normalized coordinates, with a given random generator."""
    perm = rng.permutation(len(P))
    _, first = np.unique(np.floor(P[perm] / vox).astype(np.int64), axis=0, return_index=True)
    return np.sort(perm[first])


def normals(P: np.ndarray, k: int = 16):
    _, nb = cKDTree(P).query(P, min(k, len(P)), workers=4)
    Q = P[nb] - P[nb].mean(1, keepdims=True)
    _, ev = np.linalg.eigh(np.einsum('mki,mkj->mij', Q, Q))
    return ev[:, :, 0], ev[:, :, 1], ev[:, :, 2]


def candidates(P: np.ndarray, spacing: float, m: int, rng):
    """Candidate locations between sparse points: the points themselves plus m
    samples per point in the tangent disc of radius 0.75 spacing, offset along
    the normal by up to 0.25 spacing. Returns (locations, owning point index)."""
    n, t1, t2 = normals(P)
    N = len(P)
    r = 0.75 * spacing * np.sqrt(rng.random((N, m)))
    th = 2 * np.pi * rng.random((N, m))
    h = 0.25 * spacing * (2 * rng.random((N, m)) - 1)
    off = (r * np.cos(th))[..., None] * t1[:, None] + (r * np.sin(th))[..., None] * t2[:, None] + h[..., None] * n[:, None]
    C = np.concatenate([P, (P[:, None] + off).reshape(-1, 3)])
    own = np.concatenate([np.arange(N), np.repeat(np.arange(N), m)])
    return C, own
