"""Localization benchmark on held-out ShapeNet objects (Sections 3.7, 3.10, 3.11.5).

Each object is rendered from 12 base views and from companions at exact angular
offsets. For every keypoint budget K and every method, each (base, companion)
pair is localized. Writes one CSV row per (object, method, K, pair).

Methods: detfield, baked_target, ref_oracle, harris3d, iss, fps, random, and
any precomputed per-point score given with --scores name=dir (files
<dir>/<synset>/<model>.npy aligned with pc.npy).
"""
from __future__ import annotations

import argparse
import csv
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detfield.detectors import d2net_det_desc, load_superpoint, superpoint_det_desc  # noqa: E402
from detfield.field import feature_names, load_model, predict, rank_features  # noqa: E402
from detfield.keypoints import fps, harris3d_scores, iss_keypoints, radius_nms_3d  # noqa: E402
from detfield.localize.objects import localize_one_pair, paired_dirs, render_views  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", required=True, help="processed objects, <dir>/<synset>/<model>/pc.npy")
    ap.add_argument("--list", required=True, help="object list (synset model per line)")
    ap.add_argument("--shapenet_root", required=True, help="ShapeNetCore.v2")
    ap.add_argument("--ckpt", required=True, help="DetField checkpoint")
    ap.add_argument("--superpoint", default="weights/superpoint_v1.pth")
    ap.add_argument("--d2net", default="weights/d2_tf.pth")
    ap.add_argument("--detector", default="superpoint", choices=["superpoint", "d2net"])
    ap.add_argument("--methods", default="detfield,baked_target,ref_oracle,harris3d,iss,fps,random")
    ap.add_argument("--scores", default="", help="name=dir,... precomputed per-point scores")
    ap.add_argument("--out", required=True, help="output CSV")
    ap.add_argument("--n_models", type=int, default=60)
    ap.add_argument("--offsets", default="5,10,20,30", help="angular offsets of the query views (degrees)")
    ap.add_argument("--n_base", type=int, default=12)
    ap.add_argument("--k_list", default="1024,512,256,128,64")
    ap.add_argument("--nms_radius_3d", type=float, default=0.02)
    ap.add_argument("--harris_knn", type=int, default=32)
    ap.add_argument("--iss_scale", type=float, default=6.0)
    ap.add_argument("--image_h", type=int, default=480)
    ap.add_argument("--fov_deg", type=float, default=60.0)
    ap.add_argument("--fill", type=float, default=0.88)
    ap.add_argument("--nz_weight", type=float, default=0.7)
    ap.add_argument("--crease_deg", type=float, default=30.0)
    ap.add_argument("--view_chunk", type=int, default=8)
    ap.add_argument("--kp2d_nms", type=int, default=4)
    ap.add_argument("--kp2d_thr", type=float, default=0.005)
    ap.add_argument("--kp2d_topk", type=int, default=1024)
    ap.add_argument("--depth_tol", type=float, default=0.03)
    ap.add_argument("--snap_radius", type=float, default=4.0, help="hit-rate tolerance (pixels)")
    ap.add_argument("--ratio", type=float, default=0.9)
    ap.add_argument("--pnp_reproj", type=float, default=4.0)
    ap.add_argument("--pnp_iters", type=int, default=2000)
    ap.add_argument("--acc_rot", type=float, default=10.0)
    ap.add_argument("--acc_trans", type=float, default=0.05)
    ap.add_argument("--num_points_encoder", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=8, help="threads for PnP")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def select(name, pc, sal_pred, sal_baked, args, k, model_id):
    if name in args.score_dirs:
        sc = np.load(Path(args.score_dirs[name]) / f"{model_id}.npy").astype(np.float64).reshape(-1)
        assert len(sc) == len(pc), f"{name}: {len(sc)} scores for {len(pc)} points"
        return radius_nms_3d(pc, sc, args.nms_radius_3d, k)
    if name == "detfield":
        return radius_nms_3d(pc, sal_pred, args.nms_radius_3d, k)
    if name == "baked_target":
        return radius_nms_3d(pc, sal_baked, args.nms_radius_3d, k)
    if name == "harris3d":
        r = harris3d_scores(pc, args.harris_knn, seed=args.seed)
        return radius_nms_3d(pc, r.astype(np.float32), args.nms_radius_3d, k)
    if name == "iss":
        return iss_keypoints(pc, k, args.iss_scale, args.seed)
    if name == "fps":
        return fps(pc, k, args.seed)
    if name == "random":
        return np.random.RandomState(args.seed).choice(len(pc), min(k, len(pc)), replace=False)
    raise ValueError(name)


def main():
    args = parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    root = Path(args.objects)
    rows = [l.split() for l in Path(args.list).read_text().splitlines() if l.strip()]
    np.random.RandomState(args.seed).shuffle(rows)
    args.score_dirs = dict(x.split("=", 1) for x in args.scores.split(",") if x.strip())
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    ks = [int(x) for x in args.k_list.split(",")]
    offsets = [float(x) for x in args.offsets.split(",")]

    from pytorch3d.io import load_objs_as_meshes
    from detfield.geometry.cameras import normalize_points_to_unit_cube
    from detfield.geometry.mesh_repair import repair_mesh_normals_full

    sp = load_superpoint(args.superpoint, dev)
    model, _, margs = load_model(args.ckpt, dev)
    fnames = feature_names(margs)

    recs, done = [], 0
    for syn, mid in rows:
        if done >= args.n_models:
            break
        d = root / syn / mid
        obj = Path(args.shapenet_root) / syn / mid / "models" / "model_normalized.obj"
        if not (d / "pc.npy").is_file() or not obj.is_file():
            continue
        try:
            mesh = load_objs_as_meshes([str(obj)], device=dev, load_textures=False)
            vn, _ = normalize_points_to_unit_cube(mesh.verts_packed(), padding=0.1)
            mesh = mesh.update_padded(vn[None])
            Vv, Fr = mesh.verts_packed(), mesh.faces_packed()
            F, cn, fo, _ = repair_mesh_normals_full(Vv, Fr, crease_deg=args.crease_deg)

            pc = np.load(d / "pc.npy").astype(np.float32).astype(np.float64)
            sal_baked = np.load(d / "sal_baked.npy").astype(np.float64) if "baked_target" in methods else None
            ft = rank_features(d, fnames, len(pc))
            g = torch.Generator(device=dev)
            g.manual_seed(args.seed)
            sal_pred = predict(model, pc.astype(np.float32), dev, args.num_points_encoder, 100000, g,
                               feat=ft).astype(np.float64)

            dirs, pairs = paired_dirs(args.n_base, offsets, args.seed + done, dev)
            img, depth, valid, _, w2v, K, _ = render_views(Vv, F, cn, fo, args, dev, dirs)
            det_kp = None
            if args.detector == "d2net":
                det_kp, desc = d2net_det_desc(img, args.d2net, dev, chunk=4, topk=args.kp2d_topk)
                det = None
            else:
                det, desc = superpoint_det_desc(sp, img, chunk=4)

            # Greedy NMS and FPS are prefix-consistent, so the largest budget is
            # selected once and smaller budgets take its first K points.
            kmax = max(ks)
            kp = {m: select(m, pc, sal_pred, sal_baked, args, kmax, f"{syn}/{mid}")
                  for m in methods if m != "ref_oracle"}

            def one(job):
                k, ref, qry, b, m = job
                r = localize_one_pair(kp[m][:k] if m in kp else None, pc, ref, qry, det, desc, depth, valid,
                                      w2v, K, args, dev, oracle_k=(k if m == "ref_oracle" else 0), det_kp=det_kp)
                rec = dict(model=f"{syn}/{mid}", method=m, K=k, offset=b, ref=ref, query=qry)
                rec.update(r if r else dict(ok=False, e_R=np.nan, e_t=np.nan, n_kp3d=0, n_snap=0,
                                            n_match=0, n_inlier=0, snap_rate=np.nan))
                return rec

            jobs = [(k, ref, qry, b, m) for k in ks for ref, qry, b in pairs for m in methods]
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(args.workers) as ex:
                recs += list(ex.map(one, jobs))
            done += 1
            print(f"[{done}/{args.n_models}] {syn}/{mid}", flush=True)
            del img, det, desc, depth, valid
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            print(f"skipped {syn}/{mid}: {exc}", flush=True)
            torch.cuda.empty_cache()

    cols = ["model", "method", "K", "offset", "ref", "query", "ok", "e_R", "e_t", "snap_rate",
            "n_kp3d", "n_snap", "n_match", "n_inlier"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
