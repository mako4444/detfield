"""Localization on rendered objects.

For one pair of views, the 3D keypoints visible in the reference view are
projected into it, a descriptor is read at each projection, the query
detections are matched to them, and the query pose is estimated with EPnP and
RANSAC. Only the source of the 3D keypoints differs between methods.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as Fn

from ..detectors import nms_2d, sample_desc
from ..geometry.cameras import ViewConfig, create_cameras, fibonacci_sphere_dirs, fit_camera_distance
from ..geometry.raster import make_raster_settings, rasterize, safe_settings_for
from .common import match_2d_to_3d, pnp_ransac, pose_error


def w2v_to_opencv(w2v: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """PyTorch3D row-vector world-to-view matrix -> OpenCV (R, t)."""
    M = w2v.detach().cpu().numpy().T
    flip = np.diag([-1.0, -1.0, 1.0])
    return (flip @ M[:3, :3]).astype(np.float64), (flip @ M[:3, 3]).astype(np.float64)


def project_opencv(pts: np.ndarray, R: np.ndarray, t: np.ndarray, K: dict):
    Xc = pts @ R.T + t
    z = Xc[:, 2]
    ok = z > 1e-6
    u = K["cx"] + K["fx"] * Xc[:, 0] / np.where(ok, z, 1.0)
    v = K["cy"] + K["fy"] * Xc[:, 1] / np.where(ok, z, 1.0)
    return np.stack([u, v], 1), z


@torch.no_grad()
def render_views(V, F, cnorm, face_open, args, dev, dirs):
    """Render the geometry-only encoding 0.7 nz + 0.3 d01 from the directions
    `dirs`, each camera at the distance where the object fills `args.fill` of the image.
    Returns (images, depth, valid, cameras, w2v, intrinsics, camera centers)."""
    from pytorch3d.renderer.mesh.utils import interpolate_face_attributes
    from pytorch3d.structures import Meshes

    H = int(args.image_h)
    W = int(round(H * 4 / 3))
    dirs = dirs.to(dev).float()
    dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-20)
    n_views = int(dirs.shape[0])
    ds = [fit_camera_distance(V, dirs[i], args.fov_deg, W / H, fill=args.fill, d_init=2.0)[0]
          for i in range(n_views)]
    C = dirs * torch.tensor(ds, device=dev, dtype=torch.float32)[:, None]
    cfg = ViewConfig(num_views=n_views, cam_dist=2.0, image_w=W, image_h=H, fov_deg=args.fov_deg)
    cams, w2v, K = create_cameras(cfg=cfg, device=dev, override_C=C)

    fv = V[F]
    fgeo = torch.cross(fv[:, 1] - fv[:, 0], fv[:, 2] - fv[:, 0], dim=1)
    fgeo = fgeo / fgeo.norm(dim=1, keepdim=True).clamp_min(1e-20)
    ctr = fv.mean(1)
    Vh = torch.cat([V, torch.ones((len(V), 1), device=dev)], 1)
    radius = float((V.max(0).values - V.min(0).values).norm() * 0.5)

    rs = make_raster_settings((H, W))
    rs, _ = safe_settings_for(rs, Meshes(verts=[V], faces=[F]), cams[0], int(F.shape[0]))
    img = torch.zeros((n_views, H, W, 3), device=dev)
    depth = torch.zeros((n_views, H, W), device=dev)
    valid = torch.zeros((n_views, H, W), dtype=torch.bool, device=dev)
    for s in range(0, n_views, args.view_chunk):
        e = min(n_views, s + args.view_chunk)
        sub = cams[list(range(s, e))]
        fr = rasterize(Meshes(verts=[V], faces=[F]).extend(e - s), sub, rs)
        p2f, bary = fr.pix_to_face, fr.bary_coords
        vm = p2f[..., 0] >= 0
        attrs, dattrs = [], []
        for i in range(s, e):
            vc = C[i][None, :] - ctr
            vc = vc / vc.norm(dim=1, keepdim=True).clamp_min(1e-20)
            need = ((fgeo * vc).sum(1) < 0) & face_open      # open shells face the camera
            attrs.append(cnorm * torch.where(need, -1.0, 1.0)[:, None, None])
            dattrs.append((Vh @ w2v[i])[:, 2:3][F])
        nw = interpolate_face_attributes(p2f, bary, torch.cat(attrs, 0).contiguous()).squeeze(3)
        nw = nw / nw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        nv = torch.einsum("vhwc,vcq->vhwq", nw, sub.R)
        dz = interpolate_face_attributes(p2f, bary, torch.cat(dattrs, 0).contiguous()).squeeze(3)[..., 0]
        dz = torch.where(vm, dz, torch.zeros_like(dz))
        d01 = ((dz - (C[s:e].norm(dim=1)[:, None, None] - radius)) / (2 * radius)).clamp(0, 1)
        nz = (1 - nv[..., 0] ** 2 - nv[..., 1] ** 2).clamp_min(0).sqrt()
        enc = torch.where(vm, args.nz_weight * nz + (1 - args.nz_weight) * d01, torch.zeros_like(d01))
        img[s:e] = enc[..., None].expand(-1, -1, -1, 3)
        depth[s:e], valid[s:e] = dz, vm
        del fr, p2f, bary, nw, nv
    return img, depth, valid, cams, w2v, K, C


def paired_dirs(n_base: int, offsets, seed: int, dev):
    """n_base Fibonacci directions plus, for each offset theta, a companion
    direction exactly theta degrees away. Returns (dirs, [(ref, query, theta)])."""
    base = fibonacci_sphere_dirs(n_base, device=dev)
    rng = np.random.RandomState(seed)
    dirs, pairs = [base], []
    for k, th in enumerate(offsets):
        t = np.radians(th)
        e = torch.from_numpy(rng.randn(n_base, 3)).float().to(dev)
        e = e - (e * base).sum(1, keepdim=True) * base
        e = e / e.norm(dim=1, keepdim=True).clamp_min(1e-20)
        dirs.append(float(np.cos(t)) * base + float(np.sin(t)) * e)
        pairs += [(i, n_base * (k + 1) + i, float(th)) for i in range(n_base)]
    return torch.cat(dirs, 0), pairs


def _fail(n_proj=0, n_snap=0, snap_rate=np.nan):
    return dict(n_kp3d=n_proj, n_snap=n_snap, n_match=0, n_inlier=0, e_R=np.nan, e_t=np.nan, ok=False,
                snap_rate=snap_rate)


@torch.no_grad()
def localize_one_pair(idx3d, pc, ref, qry, det, desc, depth, valid, w2v, K, args, dev,
                      oracle_k=0, det_kp=None):
    """Localize the query view `qry` from the keypoints `pc[idx3d]` seen in `ref`.

    `oracle_k` > 0 replaces the 3D keypoints by the back-projected detections of
    the reference view (reference oracle). `det_kp` gives the keypoints of a
    detector without a dense detection map (D2-Net). Returns None when fewer
    than four keypoints are usable in the reference view.
    """
    H, W = int(K["H"]), int(K["W"])
    Rr, tr = w2v_to_opencv(w2v[ref])
    if oracle_k > 0:
        uv_r = (torch.from_numpy(det_kp[ref][:oracle_k]).float().to(dev) if det_kp is not None
                else nms_2d(det[ref], args.kp2d_nms, args.kp2d_thr, oracle_k)[0])
        if len(uv_r) < 4:
            return None
        u = uv_r[:, 0].long().clamp(0, W - 1)
        v = uv_r[:, 1].long().clamp(0, H - 1)
        dz, vl = depth[ref][v, u], valid[ref][v, u]
        m = vl & (dz > 0)
        if m.sum() < 4:
            return None
        uv_r, dz = uv_r[m], dz[m]
        uvn, dzn = uv_r.cpu().numpy(), dz.cpu().numpy()
        Xc = np.stack([(uvn[:, 0] - K["cx"]) / K["fx"] * dzn, (uvn[:, 1] - K["cy"]) / K["fy"] * dzn, dzn], 1)
        P3 = (Xc - tr) @ Rr
        d3 = sample_desc(desc[ref], uv_r, H, W).cpu().numpy()
        n_proj, snap_rate = int(len(P3)), 1.0
    else:
        P3 = pc[idx3d]
        uv, z = project_opencv(P3, Rr, tr, K)
        u = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
        v = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
        inb = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        gg = torch.from_numpy(uv).float().to(dev)
        gg[:, 0] = gg[:, 0] / (W - 1) * 2 - 1
        gg[:, 1] = gg[:, 1] / (H - 1) * 2 - 1
        dr = Fn.grid_sample(depth[ref][None, None], gg[None, :, None, :], mode="bilinear",
                            align_corners=True)[0, 0, :, 0].cpu().numpy()
        vl = valid[ref].cpu().numpy()[v, u]
        vis = inb & vl & (dr > 0) & (np.abs(z - dr) < args.depth_tol)
        if vis.sum() < 4:
            return None
        P3, uv_v = P3[vis], uv[vis]
        rk = det_kp[ref] if det_kp is not None else nms_2d(det[ref], args.kp2d_nms, args.kp2d_thr,
                                                            args.kp2d_topk)[0].cpu().numpy()
        if len(rk) < 4:
            return None
        # Hit rate: fraction of visible keypoints within snap_radius pixels of a detection.
        snap = np.sqrt(((uv_v[:, None, :] - rk[None, :, :]) ** 2).sum(-1).min(1)) < args.snap_radius
        n_proj, snap_rate = int(len(P3)), float(snap.mean())
        d3 = sample_desc(desc[ref], torch.from_numpy(uv_v).float().to(dev), H, W).cpu().numpy()

    uv_q = (torch.from_numpy(det_kp[qry]).float().to(dev) if det_kp is not None
            else nms_2d(det[qry], args.kp2d_nms, args.kp2d_thr, args.kp2d_topk)[0])
    if len(uv_q) < 4:
        return None
    d2 = sample_desc(desc[qry], uv_q, H, W).cpu().numpy()
    out = _fail(n_proj, int(len(P3)), snap_rate)
    i3, i2 = match_2d_to_3d(d3, d2, args.ratio)
    out["n_match"] = int(len(i3))
    if len(i3) < 4:
        return out
    Kmat = np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1]], np.float64)
    ok, rvec, tvec, inl = pnp_ransac(P3[i3], uv_q.cpu().numpy()[i2], Kmat, args.pnp_reproj, args.pnp_iters)
    if not ok or inl is None or len(inl) < 4:
        return out
    import cv2
    R, _ = cv2.Rodrigues(rvec)
    Rg, tg = w2v_to_opencv(w2v[qry])
    eR, et = pose_error(R, tvec.reshape(3), Rg, tg)
    out.update(n_inlier=int(len(inl)), e_R=eR, e_t=et, ok=bool(eR < args.acc_rot and et < args.acc_trans))
    return out
