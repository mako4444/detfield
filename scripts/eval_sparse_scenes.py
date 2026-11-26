"""Localization on sparse real-scene maps (Section 3.9.2).

Same protocol as scripts/eval_scenes.py, except that every arm brings its own
keypoint locations (scripts/sparse_scene_arms.py). Writes <out>/<visit>_<crop>.csv.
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
from detfield.keypoints import radius_nms_3d  # noqa: E402
from detfield.localize.scenes import (crop_frames, load_crop, load_frames, localize_pair,  # noqa: E402
                                      read_poses, ts, visible_in_ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops_root", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--scenefun3d", required=True)
    ap.add_argument("--arms_root", required=True)
    ap.add_argument("--arms", required=True, help="e.g. detfield_pts_s50,harris_k8_s50,charris_k8_s50")
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", default="64,80,96")
    ap.add_argument("--n_frames", type=int, default=10)
    ap.add_argument("--superpoint", default="weights/superpoint_v1.pth")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    for k, v in dict(img_scale=0.5, nms_radius_3d=0.02, depth_tol=0.05, snap_radius=8.0, kp2d_nms=4,
                     kp2d_thr=0.002, kp2d_topk=4096, ratio=0.9, pnp_reproj=8.0, pnp_iters=2000).items():
        setattr(a, k, v)
    dev = torch.device("cuda")
    sp = load_superpoint(a.superpoint, dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    si, sn = (int(x) for x in a.shard.split("/"))
    for j, (v, c) in enumerate([l.split() for l in open(a.list) if l.strip()]):
        fo = out / f"{v}_{c}.csv"
        if j % sn != si or fo.exists():
            continue
        _, _, T, cr = load_crop(Path(a.crops_root) / v / c)
        to_world = lambda x: (x - T[:3, 3]) @ np.linalg.inv(T[:3, :3]).T
        arms = {}
        for arm in a.arms.split(","):
            z = np.load(Path(a.arms_root) / arm / v / f"{c}.npz")
            xyz = z["xyz"].astype(np.float64)
            arms[arm] = (xyz, to_world(xyz), z["score"].astype(np.float64))
        d = Path(a.scenefun3d) / v / cr["video"]
        poses = read_poses(d)
        frames = crop_frames(cr, d, poses, a.n_frames)
        depths, dets, descs, Kc, hw = load_frames(frames, d, a.img_scale, "superpoint", sp, "", a.kp2d_topk, dev)
        a.hw = hw
        recs = []
        for K in [int(x) for x in a.K.split(",")]:
            for ref in frames:
                sel = {}
                for arm, (xn, xw, sc) in arms.items():
                    sub = np.where(visible_in_ref(xw, poses[ts(ref)], Kc, depths[ref], hw, a.depth_tol))[0]
                    sel[arm] = sub[radius_nms_3d(xn[sub], sc[sub], a.nms_radius_3d, K)]
                for qry in frames:
                    if qry == ref:
                        continue
                    P2 = {ref: poses[ts(ref)], qry: poses[ts(qry)]}
                    for arm, (xn, xw, sc) in arms.items():
                        r = localize_pair(xw, sel[arm], ref, qry, P2, Kc, depths, dets, descs, a, dev)
                        if r is not None:
                            recs.append(dict(crop=f"{v}/{c}", method=arm, K=K, ref=ref, qry=qry, **r))
        pd.DataFrame(recs).to_csv(fo, index=False)
        print(f"{v}/{c}: {len(recs)} rows", flush=True)


if __name__ == "__main__":
    main()
