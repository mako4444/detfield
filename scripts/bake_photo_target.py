"""Photographic target of the training crops (Section 3.4.3).

For each crop, the frames of its video are ranked by the fraction of crop points
they observe, and the first --n_frames are used. Each frame is run through
SuperPoint at half resolution; each point visible in the frame (depth test
against the frame's depth map) takes the maximum detection probability in a 9x9
window around its projection. The target of a point is the mean over the frames
that observe it. Writes <out>/<visit>/<crop>/{sal_rgb.npy, cnt_rgb.npy}.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detfield.detectors import load_superpoint, superpoint_det_desc  # noqa: E402
from detfield.localize.scenes import intr, load_crop, read_poses, ts, visible_mask  # noqa: E402


def pick_frames(d, poses, P_world, n_frames, cov_sub, seed):
    import cv2
    rng = np.random.default_rng(seed)
    sub = P_world[rng.choice(len(P_world), size=min(cov_sub, len(P_world)), replace=False)]
    names = {ts(p.stem): p.stem for p in (d / "hires_wide").glob("*.jpg")}
    scored = []
    for t in sorted(poses):
        nm = names.get(t)
        if nm is None or not (d / "hires_depth" / f"{nm}.png").is_file():
            continue
        W, H, K = intr(d, nm)
        dd = cv2.imread(str(d / "hires_depth" / f"{nm}.png"), -1).astype(np.float32) / 1000.0
        sK = K.copy()
        sK[0] *= dd.shape[1] / W
        sK[1] *= dd.shape[0] / H
        scored.append((float(visible_mask(sub, poses[t], sK, dd, 0.05)[0].mean()), t, nm))
    scored.sort(reverse=True)
    return scored[:n_frames]


def bake(crop_dir, sf3d_root, sp, dev, a):
    import cv2
    _, P_world, _, cr = load_crop(crop_dir)
    d = Path(sf3d_root) / crop_dir.parent.name / cr["video"]
    poses = read_poses(d)
    picked = pick_frames(d, poses, P_world, a.n_frames, a.cov_sub, a.seed)
    N = len(P_world)
    acc, cnt, r = np.zeros(N), np.zeros(N, np.int32), a.win // 2
    for _, t, nm in picked:
        im = cv2.imread(str(d / "hires_wide" / f"{nm}.jpg"))
        im = cv2.resize(im, None, fx=a.img_scale, fy=a.img_scale, interpolation=cv2.INTER_AREA)
        img = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).float().to(dev) / 255.0
        dd = cv2.imread(str(d / "hires_depth" / f"{nm}.png"), -1).astype(np.float32) / 1000.0
        dd = cv2.resize(dd, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        W, H, K = intr(d, nm)
        Ks = K.copy()
        Ks[0] *= img.shape[1] / W
        Ks[1] *= img.shape[0] / H
        det = superpoint_det_desc(sp, img[None], chunk=1)[0][0].cpu().numpy()
        vis, uv, _ = visible_mask(P_world, poses[t], Ks, dd, a.depth_tol)
        if vis.sum() == 0:
            continue
        h, w = det.shape
        u = np.clip(np.round(uv[vis, 0]).astype(int), 0, w - 1)
        v = np.clip(np.round(uv[vis, 1]).astype(int), 0, h - 1)
        pad = np.pad(det, r, mode="constant")
        acc[vis] += np.stack([pad[v + dy, u + dx] for dy in range(a.win) for dx in range(a.win)], 0).max(0)
        cnt[vis] += 1
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0).astype(np.float32), cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops_root", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--scenefun3d", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--superpoint", default="weights/superpoint_v1.pth")
    ap.add_argument("--n_frames", type=int, default=60)
    ap.add_argument("--img_scale", type=float, default=0.5)
    ap.add_argument("--depth_tol", type=float, default=0.05)
    ap.add_argument("--win", type=int, default=9)
    ap.add_argument("--cov_sub", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda")
    sp = load_superpoint(a.superpoint, dev)
    for v, c in [l.split() for l in open(a.list) if l.strip()]:
        sal, cnt = bake(Path(a.crops_root) / v / c, a.scenefun3d, sp, dev, a)
        o = Path(a.out) / v / c
        o.mkdir(parents=True, exist_ok=True)
        np.save(o / "sal_rgb.npy", sal)
        np.save(o / "cnt_rgb.npy", cnt)
        print(f"{v}/{c}: {(cnt > 0).mean():.1%} of the points observed", flush=True)


if __name__ == "__main__":
    main()
