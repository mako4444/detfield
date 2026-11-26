"""Localization benchmark on real SceneFun3D crops (Sections 3.8 and 3.11).

For each crop, the frames of its cluster (extended to --n_frames) serve in turn
as reference and query. For each reference frame, every method selects K
keypoints among the points visible in it. Writes <out>/<visit>_<crop>.csv with
one row per (method, K, reference, query).

Methods: harris3d, iss, fps, random, and per-point scores given with
--scores name=dir (files <dir>/<visit>/<crop>.npy aligned with pc.npy), which
is how DetField fields (scripts/export_fields.py) and the learned baselines enter.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detfield.detectors import load_superpoint  # noqa: E402
from detfield.keypoints import fps, harris3d_scores, iss_keypoints, radius_nms_3d  # noqa: E402
from detfield.localize.scenes import (crop_frames, load_crop, load_frames, localize_pair,  # noqa: E402
                                      read_poses, ts, visible_in_ref)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops_root", required=True, help="processed crops, <dir>/<visit>/<crop>/pc.npy")
    ap.add_argument("--list", required=True, help="crop list (visit crop per line)")
    ap.add_argument("--scenefun3d", required=True, help="SceneFun3D root, <dir>/<visit>/<video>/hires_wide ...")
    ap.add_argument("--methods", required=True, help="e.g. detfield,harris3d,iss,random")
    ap.add_argument("--scores", default="", help="name=dir,... per-point scores")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--K", default="64,80,96")
    ap.add_argument("--n_frames", type=int, default=10)
    ap.add_argument("--superpoint", default="weights/superpoint_v1.pth")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th crop starting at i")
    ap.add_argument("--img_scale", type=float, default=0.5)
    ap.add_argument("--nms_radius_3d", type=float, default=0.02)
    ap.add_argument("--harris_knn", type=int, default=32)
    ap.add_argument("--iss_scale", type=float, default=6.0)
    ap.add_argument("--depth_tol", type=float, default=0.05)
    ap.add_argument("--snap_radius", type=float, default=8.0, help="hit-rate tolerance (pixels)")
    ap.add_argument("--kp2d_nms", type=int, default=4)
    ap.add_argument("--kp2d_thr", type=float, default=0.002)
    ap.add_argument("--kp2d_topk", type=int, default=4096)
    ap.add_argument("--ratio", type=float, default=0.9)
    ap.add_argument("--pnp_reproj", type=float, default=8.0)
    ap.add_argument("--pnp_iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def select(m, sub, P_norm, scores, harris, K, args):
    Pn = P_norm[sub]
    if m in scores:
        return sub[radius_nms_3d(Pn, scores[m][sub], args.nms_radius_3d, K)]
    if m == "harris3d":
        return sub[radius_nms_3d(Pn, harris[sub], args.nms_radius_3d, K)]
    if m == "iss":
        return sub[iss_keypoints(Pn, K, args.iss_scale, args.seed)]
    if m == "fps":
        return sub[fps(Pn, K, args.seed)]
    if m == "random":
        return sub[np.random.RandomState(args.seed).choice(len(Pn), min(K, len(Pn)), replace=False)]
    raise ValueError(m)


def run_crop(v, c, args, sp, dev):
    cd = Path(args.crops_root) / v / c
    P_norm, P_world, _, cr = load_crop(cd)
    d = Path(args.scenefun3d) / v / cr["video"]
    poses = read_poses(d)
    frames = crop_frames(cr, d, poses, args.n_frames)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    score_dirs = dict(x.split("=", 1) for x in args.scores.split(",") if x.strip())
    scores = {}
    for m in methods:
        if m in score_dirs:
            sc = np.load(Path(score_dirs[m]) / v / f"{c}.npy").astype(np.float64).reshape(-1)
            assert len(sc) == len(P_norm), f"{m}: {len(sc)} scores for {len(P_norm)} points"
            scores[m] = sc
    harris = None
    if "harris3d" in methods:
        # Harris-3D on every point of the crop, stored in single precision.
        harris = harris3d_scores(P_norm, args.harris_knn, max_cand=len(P_norm), seed=args.seed)
        harris = harris.astype(np.float32).astype(np.float64)
    depths, dets, descs, Kc, hw = load_frames(frames, d, args.img_scale, "superpoint", sp, "", args.kp2d_topk, dev)
    args.hw = hw
    recs = []
    for K in [int(x) for x in args.K.split(",")]:
        for ref in frames:
            sub = np.where(visible_in_ref(P_world, poses[ts(ref)], Kc, depths[ref], hw, args.depth_tol))[0]
            kp = {m: select(m, sub, P_norm, scores, harris, K, args) for m in methods}
            for qry in frames:
                if qry == ref:
                    continue
                P2 = {ref: poses[ts(ref)], qry: poses[ts(qry)]}
                for m in methods:
                    r = localize_pair(P_world, kp[m], ref, qry, P2, Kc, depths, dets, descs, args, dev)
                    if r is not None:
                        recs.append(dict(crop=f"{v}/{c}", method=m, K=K, ref=ref, qry=qry, **r))
    return pd.DataFrame(recs)


def main():
    args = parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sp = load_superpoint(args.superpoint, dev)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    si, sn = (int(x) for x in args.shard.split("/"))
    rows = [l.split() for l in open(args.list) if l.strip()]
    for j, (v, c) in enumerate(rows):
        f = out / f"{v}_{c}.csv"
        if j % sn != si or f.exists():
            continue
        df = run_crop(v, c, args, sp, dev)
        df.to_csv(f.with_suffix(".tmp"), index=False)
        f.with_suffix(".tmp").rename(f)
        print(f"{v}/{c}: {len(df)} rows", flush=True)


if __name__ == "__main__":
    main()
