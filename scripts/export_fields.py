"""Evaluate a DetField model on every crop of a list and save the field.

On real scenes, the field is averaged over the input and three random
rotations, each with two random encoder subsets of 20,000 points
(--rots 4 --seeds 2). --rots 1 --seeds 1 gives a single pass.
Writes <out>/<visit>/<crop>.npy aligned with pc.npy.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detfield.field import feature_names, load_model, predict_tta, rank_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops_root", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rots", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--num_points_encoder", type=int, default=20000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model, _, margs = load_model(a.ckpt, dev)
    names = feature_names(margs)
    for v, c in [l.split() for l in open(a.list) if l.strip()]:
        fo = Path(a.out) / v / f"{c}.npy"
        if fo.exists():
            continue
        d = Path(a.crops_root) / v / c
        P = np.load(d / "pc.npy").astype(np.float64)
        f = predict_tta(model, P, rank_features(d, names, len(P)), dev, a.seeds, a.rots, a.num_points_encoder)
        fo.parent.mkdir(parents=True, exist_ok=True)
        np.save(fo, f)
        print(f"{v}/{c}", flush=True)


if __name__ == "__main__":
    main()
