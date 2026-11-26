"""Cameras around a normalized object: Fibonacci directions, look-at poses and
the camera distance at which the object fills a fixed fraction of the image."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch


@dataclass(frozen=True)
class ViewConfig:
    num_views: int = 64
    cam_dist: float = 2.0
    image_w: int = 640
    image_h: int = 480
    fov_deg: float = 60.0  # vertical field of view


def normalize_points_to_unit_cube(points: torch.Tensor, padding: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Center the bounding box and scale its longest side to 1 - padding.
    Returns the points and the 4x4 transform X_norm = T (X, 1)."""
    mins, maxs = points.min(dim=0).values, points.max(dim=0).values
    center = (mins + maxs) * 0.5
    scale = (maxs - mins).max() / (1.0 - float(padding))
    pn = (points - center[None, :]) / scale
    T = torch.eye(4, device=points.device, dtype=torch.float32)
    T[:3, :3] = torch.eye(3, device=points.device, dtype=torch.float32) / scale
    T[:3, 3] = -center / scale
    return pn, T


def fibonacci_sphere_dirs(n: int, device: torch.device) -> torch.Tensor:
    if n <= 1:
        return torch.tensor([[0.0, 0.0, 1.0]], device=device, dtype=torch.float32)
    i = torch.arange(n, device=device, dtype=torch.float32)
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    golden_angle = 2.0 * math.pi * (1.0 - 1.0 / phi)
    y = 1.0 - 2.0 * (i + 0.5) / n
    r = torch.sqrt(torch.clamp(1.0 - y * y, min=0.0))
    theta = golden_angle * i
    dirs = torch.stack([r * torch.cos(theta), y, r * torch.sin(theta)], dim=1)
    return dirs / torch.norm(dirs, dim=1, keepdim=True).clamp_min(1e-6)


def _look_at(C: torch.Tensor, device):
    from pytorch3d.renderer.cameras import look_at_view_transform
    n = C.shape[0]
    at = torch.zeros_like(C)
    up0 = torch.tensor([0.0, 1.0, 0.0], device=device)[None, :].repeat(n, 1)
    alt = torch.tensor([0.0, 0.0, 1.0], device=device)[None, :].repeat(n, 1)
    vd = at - C
    vd = vd / torch.norm(vd, dim=1, keepdim=True).clamp_min(1e-6)
    up = torch.where(torch.abs((vd * up0).sum(dim=1, keepdim=True)) > 0.95, alt, up0)
    return look_at_view_transform(eye=C, at=at, up=up, device=device)


def create_cameras(cfg: ViewConfig, device: torch.device,
                   override_C: Optional[torch.Tensor] = None) -> Tuple[Any, torch.Tensor, Dict[str, Any]]:
    """Perspective cameras looking at the origin from `override_C` (or from
    Fibonacci directions at `cfg.cam_dist`). Returns (cameras, row-vector
    world-to-view matrices (V,4,4), intrinsics)."""
    from pytorch3d.renderer import PerspectiveCameras
    V, H, W = int(cfg.num_views), int(cfg.image_h), int(cfg.image_w)
    if override_C is not None:
        C = override_C.to(device=device, dtype=torch.float32).view(V, 3)
    else:
        C = fibonacci_sphere_dirs(V, device=device) * float(cfg.cam_dist)
    R, T = _look_at(C, device)
    cx, cy = 0.5 * (W - 1), 0.5 * (H - 1)
    fy = 0.5 * (H - 1) / math.tan(0.5 * math.radians(float(cfg.fov_deg)))
    fx = fy
    cameras = PerspectiveCameras(
        R=R, T=T,
        focal_length=torch.tensor([[fx, fy]], device=device, dtype=torch.float32).repeat(V, 1),
        principal_point=torch.tensor([[cx, cy]], device=device, dtype=torch.float32).repeat(V, 1),
        image_size=torch.tensor([[H, W]], device=device, dtype=torch.float32).repeat(V, 1),
        in_ndc=False, device=device)
    K = {"fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy), "H": H, "W": W, "num_views": V}
    return cameras, cameras.get_world_to_view_transform().get_matrix(), K


def _project_ndc(verts: torch.Tensor, C: torch.Tensor, fov_deg: float, aspect_wh: float) -> torch.Tensor:
    from pytorch3d.renderer.cameras import look_at_view_transform
    device = verts.device
    C = C.to(device=device, dtype=torch.float32).view(1, 3)
    at = torch.zeros_like(C)
    up0 = torch.tensor([[0.0, 1.0, 0.0]], device=device)
    alt = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    vd = at - C
    vd = vd / vd.norm(dim=1, keepdim=True).clamp_min(1e-6)
    up = alt if float((vd * up0).sum().abs()) > 0.95 else up0
    R, T = look_at_view_transform(eye=C, at=at, up=up, device=device)
    Xv = verts @ R[0] + T[0]
    z = Xv[:, 2].clamp_min(1e-6)
    half_v = math.tan(0.5 * math.radians(float(fov_deg)))
    half_h = half_v * float(aspect_wh)
    return torch.stack([(Xv[:, 0] / z) / half_h, (Xv[:, 1] / z) / half_v], dim=-1)


def fit_camera_distance(verts: torch.Tensor, direction: torch.Tensor, fov_deg: float, aspect_wh: float,
                        fill: float = 0.85, d_init: float = 2.0, iters: int = 6,
                        d_min_margin: float = 1.05) -> Tuple[float, float]:
    """Camera distance along `direction` at which the projected object fills
    `fill` of the image (bisection). Returns (distance, achieved fill)."""
    dirn = direction.to(device=verts.device, dtype=torch.float32).view(3)
    dirn = dirn / dirn.norm().clamp_min(1e-9)
    lo = float(verts.norm(dim=1).max()) * float(d_min_margin)

    def occupancy(dist: float) -> float:
        return float(_project_ndc(verts, dirn * dist, fov_deg, aspect_wh).abs().max())

    if occupancy(lo) <= float(fill):
        return lo, occupancy(lo)
    hi = max(lo * 2.0, float(d_init))
    for _ in range(40):
        if occupancy(hi) <= float(fill):
            break
        hi *= 2.0
    for _ in range(int(max(iters, 40))):
        mid = 0.5 * (lo + hi)
        if occupancy(mid) > float(fill):
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-6:
            break
    return hi, occupancy(hi)
