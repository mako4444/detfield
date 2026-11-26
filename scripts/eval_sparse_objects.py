"""Localization on sparse objects (Section 3.9.1).

The dense points of each object are thinned by voxel subsampling with spacing h
(seed 0). DetField is read at the sparse points without retraining. Methods
(--arms): detfield, harris_k{k}, charris_k{k} (continuous Harris-3D), iss_r{r}
(ISS with radius r*h), random. The protocol of the object benchmark is
unchanged: 12 base views with companions at 5, 10 and 20 degrees, 3D NMS
radius 0.05, success within 10 degrees and 0.05.

--source sparse_objects: <objects>/<synset>/<model>/dense.npy (the 130 test objects)
--source objects:        <objects>/<synset>/<model>/{pc.npy, transform.txt} (the held-out objects)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detfield.detectors import load_superpoint, superpoint_det_desc  # noqa: E402
from detfield.features import FEATS9, point_features, voxel_subsample_norm  # noqa: E402
from detfield.field import load_model, predict  # noqa: E402
from detfield.keypoints import continuous_harris3d, harris3d_scores, iss_saliency, radius_nms_3d  # noqa: E402
from detfield.localize.objects import localize_one_pair, paired_dirs, render_views  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["sparse_objects", "objects"])
    ap.add_argument("--objects", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--shapenet_root", required=True)
    ap.add_argument("--ckpt", required=True, help="object model")
    ap.add_argument("--superpoint", default="weights/superpoint_v1.pth")
    ap.add_argument("--spacings", default="0.02,0.03,0.04")
    ap.add_argument("--ks", default="32,64,128,256")
    ap.add_argument("--arms", default="detfield,harris_k8,harris_k16,charris_k8,charris_k16,random")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nms_r", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    # Settings of the object benchmark.
    for k, v in dict(n_base=12, image_h=480, fov_deg=60.0, fill=0.88, nz_weight=0.7, crease_deg=30.0, view_chunk=8,
                     kp2d_nms=4, kp2d_thr=0.005, kp2d_topk=1024, depth_tol=0.03, snap_radius=4.0, ratio=0.9,
                     pnp_reproj=4.0, pnp_iters=2000, acc_rot=10.0, acc_trans=0.05, seed=0).items():
        setattr(a, k, v)
    return a


def sparse_input(X, s, rng, max_enc=20000):
    S = X[voxel_subsample_norm(X, s, rng)][:max_enc]
    f = point_features(S)
    return S, np.stack([rankdata(f[k]) / len(S) for k in FEATS9], 1)


def arm_scores(arm, S, s, model, feat, dev):
    if arm == "detfield":
        g = torch.Generator(device=dev)
        g.manual_seed(0)
        return predict(model, S.astype(np.float32), dev, 8192, 100000, g, feat=feat).astype(np.float64)
    if arm.startswith("charris_k"):
        return continuous_harris3d(S, S, int(arm[9:]))
    if arm.startswith("harris_k"):
        return harris3d_scores(S, int(arm[8:]), seed=0).astype(np.float64)
    if arm.startswith("iss_r"):
        return iss_saliency(S, float(arm[5:]) * s)
    if arm == "random":
        return np.random.default_rng(0).random(len(S))
    raise ValueError(arm)


def main():
    a = parse_args()
    dev = torch.device(a.device)
    sps = [float(x) for x in a.spacings.split(",")]
    ks = [int(x) for x in a.ks.split(",")]
    arms = a.arms.split(",")
    si, sn = (int(x) for x in a.shard.split("/"))
    rows = [l.split() for l in open(a.list) if l.strip()]
    model, _, _ = load_model(a.ckpt, dev)
    sp = load_superpoint(a.superpoint, dev)

    import trimesh
    from pytorch3d.io import load_objs_as_meshes
    from detfield.geometry.mesh_repair import repair_mesh_normals_full

    fo = open(a.out, "w", newline="")
    w = None
    for oi, (syn, mid) in enumerate(rows):
        if oi % sn != si:
            continue
        t0 = time.time()
        obj = Path(a.shapenet_root) / syn / mid / "models" / "model_normalized.obj"
        mesh = load_objs_as_meshes([str(obj)], device=dev, load_textures=False)
        V0 = mesh.verts_packed()
        # Normalize by the bounding box of the raw OBJ vertices (longest side 0.9).
        tv = np.asarray(trimesh.load(str(obj), force="mesh", process=False).vertices)
        lo, hi = tv.min(0), tv.max(0)
        vn = (V0 - torch.from_numpy((lo + hi) / 2).float().to(dev)) / float((hi - lo).max() / 0.9)
        mesh = mesh.update_padded(vn[None])
        Vv, Fr = mesh.verts_packed(), mesh.faces_packed()
        F, cn, fop, _ = repair_mesh_normals_full(Vv, Fr, crease_deg=a.crease_deg)
        dirs, plist = paired_dirs(a.n_base, [5.0, 10.0, 20.0], a.seed + oi, dev)
        img, depth, valid, _, w2v, K, _ = render_views(Vv, F, cn, fop, a, dev, dirs)
        det, desc = superpoint_det_desc(sp, img, chunk=4)

        if a.source == "sparse_objects":
            X = np.load(Path(a.objects) / syn / mid / "dense.npy").astype(np.float64)
        else:
            d = Path(a.objects) / syn / mid
            T = np.loadtxt(d / "transform.txt")
            raw = (np.load(d / "pc.npy").astype(np.float64) - T[:3, 3]) @ np.linalg.inv(T[:3, :3]).T
            X = (raw - (lo + hi) / 2) / ((hi - lo).max() / 0.9)
        sel = {}
        for s in sps:
            S, feat = sparse_input(X, s, np.random.default_rng(0))
            for arm in arms:
                sc = arm_scores(arm, S, s, model, feat, dev)
                sel[(arm, s)] = S[radius_nms_3d(S, sc.astype(np.float32), a.nms_r, max(ks))]

        def one(j):
            s, k, arm, r_, q_, b_ = j
            P = sel[(arm, s)][:k]
            r = (localize_one_pair(np.arange(len(P)), P, r_, q_, det, desc, depth, valid, w2v, K, a, dev)
                 if len(P) >= 4 else None)
            rec = dict(model=f"{syn}/{mid}", obj=oi, s=s, K=k, method=arm, offset=b_, ref=r_, query=q_)
            rec.update(r if r else dict(ok=False, e_R=np.nan, e_t=np.nan, n_kp3d=0, n_snap=0, n_match=0,
                                        n_inlier=0, snap_rate=np.nan))
            return rec

        jobs = [(s, k, arm, r_, q_, b_) for s in sps for k in ks for arm in arms for r_, q_, b_ in plist]
        with ThreadPoolExecutor(a.workers) as ex:
            recs = list(ex.map(one, jobs))
        if w is None:
            w = csv.DictWriter(fo, fieldnames=list(recs[0].keys()))
            w.writeheader()
        w.writerows(recs)
        fo.flush()
        print(f"{oi} {syn}/{mid} {time.time() - t0:.0f}s", flush=True)
        del img, det, desc, depth, valid
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
