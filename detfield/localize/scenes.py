"""Localization with real photographs on SceneFun3D crops.

A crop stores the laser-scan points normalized to the unit cube (pc.npy), the
transform back to world coordinates (transform.txt) and the frames of its
cluster (meta.json). The frames of a crop serve in turn as reference and query.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..detectors import d2net_det_desc, nms_2d, sample_desc, superpoint_det_desc
from .common import match_2d_to_3d, pnp_ransac, pose_error


def aa2R(a):
    th = float(np.linalg.norm(a))
    if th < 1e-12:
        return np.eye(3)
    k = a / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def read_poses(d: Path) -> dict:
    """Camera-to-world poses of a SceneFun3D video (hires_poses.traj stores world-to-camera)."""
    poses = {}
    for l in open(d / "hires_poses.traj"):
        t = l.split()
        E = np.eye(4)
        E[:3, :3] = aa2R(np.array(list(map(float, t[1:4]))))
        E[:3, 3] = list(map(float, t[4:7]))
        poses[round(float(t[0]), 3)] = np.linalg.inv(E)
    return poses


def intr(d: Path, name: str):
    W, H, fx, fy, cx, cy = map(float, (d / "hires_wide_intrinsics" / f"{name}.pincam").read_text().split())
    return int(W), int(H), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)


def ts(name: str) -> float:
    return round(float(name.split("_")[1]), 3)


def load_crop(crop_dir: Path):
    """Returns (points normalized, points in world coordinates, transform, crop metadata)."""
    T = np.loadtxt(crop_dir / "transform.txt")
    P_norm = np.load(crop_dir / "pc.npy").astype(np.float64)
    P_world = (P_norm - T[:3, 3]) @ np.linalg.inv(T[:3, :3]).T
    return P_norm, P_world, T, json.load(open(crop_dir / "meta.json"))["crop"]


def crop_frames(cr: dict, d: Path, poses: dict, n_frames: int):
    """The cluster frames of the crop, extended to n_frames with other frames of
    the same video that satisfy the cluster criterion (rotation and distance
    to the seed frame), taken uniformly in time."""
    frames = [f for f in cr["cluster_frames"] if ts(f) in poses]
    if n_frames > len(frames):
        Ts = poses[ts(cr["seed_frame"])]
        cands = []
        for fp in sorted((d / "hires_wide").glob("*.jpg")):
            f = fp.stem
            if f in frames or ts(f) not in poses or not (d / "hires_depth" / f"{f}.png").exists():
                continue
            Tf = poses[ts(f)]
            a = np.degrees(np.arccos(np.clip((np.trace(Ts[:3, :3].T @ Tf[:3, :3]) - 1) / 2, -1, 1)))
            if a < cr["cluster_ang"] and np.linalg.norm(Ts[:3, 3] - Tf[:3, 3]) < cr["cluster_dist"]:
                cands.append(f)
        need = n_frames - len(frames)
        if cands:
            pick = np.unique(np.linspace(0, len(cands) - 1, min(need, len(cands))).round().astype(int))
            frames = frames + [cands[i] for i in pick]
    return frames


def load_frames(frames, d: Path, img_scale: float, detector: str, sp, d2net_ckpt: str, topk: int, dev):
    """Images at `img_scale`, depth maps, detection maps and descriptor maps of the frames."""
    import cv2
    depths, dets, descs, Ks, hw = {}, {}, {}, None, None
    for f in frames:
        _, _, K = intr(d, f)
        if Ks is None:
            Ks = K.copy()
            Ks[:2] *= img_scale
        im = cv2.resize(cv2.imread(str(d / "hires_wide" / f"{f}.jpg")), None, fx=img_scale, fy=img_scale,
                        interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).float().to(dev) / 255.0
        dd = cv2.imread(str(d / "hires_depth" / f"{f}.png"), -1).astype(np.float32) / 1000.0
        depths[f] = cv2.resize(dd, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST)
        if detector == "d2net":
            kp, desc = d2net_det_desc(t[None], d2net_ckpt, dev, chunk=1, topk=topk)
            det = torch.zeros(t.shape[:2], device=dev)
            if len(kp[0]):
                k = torch.from_numpy(kp[0]).to(dev)
                xi = k[:, 0].round().long().clamp(0, t.shape[1] - 1)
                yi = k[:, 1].round().long().clamp(0, t.shape[0] - 1)
                det.index_put_((yi, xi), torch.ones(len(k), device=dev), accumulate=False)
            dets[f], descs[f] = det, desc[0]
        else:
            a, b = superpoint_det_desc(sp, t[None], chunk=1)
            dets[f], descs[f] = a[0], b[0]
        hw = (t.shape[0], t.shape[1])
    return depths, dets, descs, Ks, hw


def project(P: np.ndarray, T_c2w: np.ndarray, K: np.ndarray):
    w2c = np.linalg.inv(T_c2w)
    Xc = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    ok = z > 1e-6
    u = K[0, 0] * Xc[:, 0] / np.where(ok, z, 1) + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / np.where(ok, z, 1) + K[1, 2]
    return np.stack([u, v], 1), z


def visible_mask(P, T_c2w, K, depth, tol):
    """Points whose depth agrees with the depth map of the frame within `tol` meters."""
    uv, z = project(P, T_c2w, K)
    H, W = depth.shape
    u = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
    v = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
    inb = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    dz = depth[v, u]
    return inb & (dz > 0) & (np.abs(z - dz) < tol), uv, z


def visible_in_ref(P_world, T_ref, K, depth, hw, tol):
    vm = visible_mask(P_world, T_ref, K, depth, tol)[0]
    uvc = project(P_world, T_ref, K)[0]
    return vm & (uvc[:, 0] >= 0) & (uvc[:, 0] < hw[1]) & (uvc[:, 1] >= 0) & (uvc[:, 1] < hw[0])


def localize_pair(P_world, idx3d, ref, qry, poses, K, depths, dets, descs, args, dev):
    """Localize frame `qry` from the 3D keypoints P_world[idx3d] seen in frame `ref`.
    Returns None when fewer than four keypoints are usable."""
    Tr, Tq = poses[ref], poses[qry]
    Hc, Wc = args.hw
    P3 = P_world[idx3d]
    vis, _, _ = visible_mask(P3, Tr, K, depths[ref], args.depth_tol)
    uvc, _ = project(P3, Tr, K)
    vis &= (uvc[:, 0] >= 0) & (uvc[:, 0] < Wc) & (uvc[:, 1] >= 0) & (uvc[:, 1] < Hc)
    if vis.sum() < 4:
        return None
    P3, uv_v = P3[vis], uvc[vis]
    rkn = nms_2d(dets[ref], args.kp2d_nms, args.kp2d_thr, args.kp2d_topk)[0].cpu().numpy()
    if len(rkn) >= 1:
        # Hit rate: keypoints within snap_radius pixels of a detection, divided by K.
        d = np.sqrt(((uv_v[:, None, :] - rkn[None, :, :]) ** 2).sum(-1).min(1))
        snap_rate = float((d < args.snap_radius).sum()) / max(len(idx3d), 1)
    else:
        snap_rate = float("nan")
    d3 = sample_desc(descs[ref], torch.from_numpy(uv_v).float().to(dev), Hc, Wc).cpu().numpy()
    uv_q = nms_2d(dets[qry], args.kp2d_nms, args.kp2d_thr, args.kp2d_topk)[0]
    if len(uv_q) < 4:
        return None
    d2 = sample_desc(descs[qry], uv_q, Hc, Wc).cpu().numpy()
    i3, i2 = match_2d_to_3d(d3, d2, args.ratio)
    out = dict(n_kp3d=int(len(P3)), n_match=int(len(i3)), n_inlier=0, e_R=np.nan, e_t=np.nan,
               snap_rate=snap_rate)
    if len(i3) < 4:
        return out
    import cv2
    Kmat = np.array([[K[0, 0], 0, K[0, 2]], [0, K[1, 1], K[1, 2]], [0, 0, 1]], np.float64)
    good, rvec, tvec, inl = pnp_ransac(P3[i3], uv_q.cpu().numpy()[i2], Kmat, args.pnp_reproj, args.pnp_iters)
    if not good or inl is None or len(inl) < 4:
        return out
    R, _ = cv2.Rodrigues(rvec)
    eR, et = pose_error(R, tvec.reshape(3), Tq[:3, :3].T, -Tq[:3, :3].T @ Tq[:3, 3])
    out.update(n_inlier=int(len(inl)), e_R=eR, e_t=et)
    return out
