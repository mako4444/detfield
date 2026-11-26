"""Keypoint scores on sparse real-scene maps (Section 3.9.2).

Each crop is thinned to one point per voxel of side h (world coordinates,
seed 0). Candidate locations between the sparse points come from
detfield.features.candidates (12 per point, seed 0). For every crop and
spacing this writes <out>/<arm>_s<h>/<visit>/<crop>.npz with the keypoint
locations (normalized coordinates) and their scores:

  detfield_cand   the sparse-input model on all candidates (4 rotations, rank-averaged)
  detfield_pts    the same scores restricted to the sparse points
  harris_k{k}     Harris-3D on the sparse points
  charris_k{k}    continuous Harris-3D on the candidates
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detfield.features import FEATS9, candidates, crop_scale, point_features, voxel_subsample  # noqa: E402
from detfield.field import load_model  # noqa: E402
from detfield.keypoints import continuous_harris3d, harris3d_scores  # noqa: E402


@torch.no_grad()
def field_at(model, S, feat, Q, dev, chunk=100000):
    """Encode the sparse points S with their features and decode at Q; each query
    takes the features of its nearest sparse point."""
    _, qn = cKDTree(S).query(Q, workers=4)
    enc = model.encoder(torch.from_numpy(np.concatenate([S, feat], 1)).float().to(dev)[None])
    ft = torch.from_numpy(feat).float().to(dev)
    out = np.empty(len(Q))
    for s in range(0, len(Q), chunk):
        e = min(len(Q), s + chunk)
        q = torch.from_numpy(Q[s:e]).float().to(dev)[None]
        lg = model.sal_decoder(q, enc, qfeat=ft[torch.from_numpy(qn[s:e]).to(dev)][None])
        out[s:e] = torch.sigmoid(lg.reshape(-1)).cpu().numpy()
    return out


def put(out, arm, v, c, xyz, score):
    f = Path(out) / arm / v / f"{c}.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, xyz=xyz.astype(np.float32), score=np.asarray(score, np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops_root", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--spacings", default="50,100", help="voxel sides in millimeters")
    ap.add_argument("--ckpt", required=True, help="sparse-input DetField model")
    ap.add_argument("--harris_k", default="8")
    ap.add_argument("--charris_k", default="8")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model, _, _ = load_model(a.ckpt, dev)
    for v, c in [l.split() for l in open(a.list) if l.strip()]:
        d = Path(a.crops_root) / v / c
        P = np.load(d / "pc.npy").astype(np.float64)
        T = np.loadtxt(d / "transform.txt")
        sc = crop_scale(T)
        for mm in [int(x) for x in a.spacings.split(",")]:
            S = P[voxel_subsample(P, T, mm / 1000.0)]
            f = point_features(S)
            # Features are stored in single precision before ranking.
            feat = np.stack([rankdata(f[k].astype(np.float32).astype(np.float64)) / len(S) for k in FEATS9], 1)
            C, _ = candidates(S, mm / 1000.0 * sc, 12, np.random.default_rng(0))
            acc = np.zeros(len(C))
            for r in range(4):
                if r == 0:
                    Sr, Cr = S, C
                else:
                    R = Rotation.random(random_state=1000 + r).as_matrix()
                    mu = S.mean(0)
                    Sr, Cr = (S - mu) @ R.T + mu, (C - mu) @ R.T + mu
                acc += rankdata(field_at(model, Sr, feat, Cr, dev)) / len(C)
            acc /= 4
            put(a.out, f"detfield_cand_s{mm}", v, c, C, acc)
            put(a.out, f"detfield_pts_s{mm}", v, c, C[:len(S)], acc[:len(S)])
            for k in [int(x) for x in a.harris_k.split(",") if x]:
                put(a.out, f"harris_k{k}_s{mm}", v, c, S, harris3d_scores(S, k, max_cand=len(S), seed=0))
            for k in [int(x) for x in a.charris_k.split(",") if x]:
                put(a.out, f"charris_k{k}_s{mm}", v, c, C, continuous_harris3d(S, C, k))
        print(f"{v}/{c}", flush=True)


if __name__ == "__main__":
    main()
