"""Compute the per-point features of every sample in a list (pc.npy -> gf_*.npy).

--harris also writes the Harris-3D responses at k = 16, 32 and 64
(gf_h16.npy, harris_feat.npy, gf_h64.npy), which only the ablation uses.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detfield.features import point_features  # noqa: E402
from detfield.keypoints import harris3d_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--list", required=True, nargs="+")
    ap.add_argument("--harris", action="store_true")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    si, sn = (int(x) for x in a.shard.split("/"))
    rows = [l.split() for f in a.list for l in open(f) if l.strip()]
    for k, row in enumerate(rows):
        if k % sn != si:
            continue
        d = Path(a.root).joinpath(*row)
        P = np.load(d / "pc.npy").astype(np.float64)
        for name, arr in point_features(P, with_harris=a.harris).items():
            np.save(d / f"{name}.npy", arr.astype(np.float32))
        if a.harris:
            h = harris3d_scores(P, 32, max_cand=len(P), seed=0)
            np.save(d / "harris_feat.npy", h.astype(np.float32))
        print("/".join(row), flush=True)


if __name__ == "__main__":
    main()
