"""2D detectors and descriptors used by the localization pipeline and by the
supervision: SuperPoint (pretrained weights of the authors) and D2-Net
(the VGG16 feature extractor of the released `d2_tf.pth`)."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn


class SuperPoint(nn.Module):
    """SuperPoint network. Load `superpoint_v1.pth` with `load_state_dict`."""

    def __init__(self, n_cell_size: int = 8, dim_desc: int = 256):
        super().__init__()
        self.n_cell_size = n_cell_size
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5 = 64, 64, 128, 128, 256
        self.conv1a = nn.Conv2d(1, c1, 3, 1, 1)
        self.conv1b = nn.Conv2d(c1, c1, 3, 1, 1)
        self.conv2a = nn.Conv2d(c1, c2, 3, 1, 1)
        self.conv2b = nn.Conv2d(c2, c2, 3, 1, 1)
        self.conv3a = nn.Conv2d(c2, c3, 3, 1, 1)
        self.conv3b = nn.Conv2d(c3, c3, 3, 1, 1)
        self.conv4a = nn.Conv2d(c3, c4, 3, 1, 1)
        self.conv4b = nn.Conv2d(c4, c4, 3, 1, 1)
        self.convPa = nn.Conv2d(c4, c5, 3, 1, 1)
        self.convPb = nn.Conv2d(c5, 65, 1, 1, 0)
        self.convDa = nn.Conv2d(c4, c5, 3, 1, 1)
        self.convDb = nn.Conv2d(c5, dim_desc, 1, 1, 0)
        self.softmax = nn.Softmax(dim=1)

    def backbone(self, x: torch.Tensor) -> torch.Tensor:
        """x (B,H,W,3) in [0,1] -> shared features at 1/8 resolution."""
        from torchvision.transforms.functional import rgb_to_grayscale
        z = rgb_to_grayscale(x.permute(0, 3, 1, 2), num_output_channels=1)
        z = self.relu(self.conv1a(z)); z = self.relu(self.conv1b(z)); z = self.pool(z)
        z = self.relu(self.conv2a(z)); z = self.relu(self.conv2b(z)); z = self.pool(z)
        z = self.relu(self.conv3a(z)); z = self.relu(self.conv3b(z)); z = self.pool(z)
        z = self.relu(self.conv4a(z)); z = self.relu(self.conv4b(z))
        return z

    def detection(self, z: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """Per-pixel detection probability (B,H,W), cells unshuffled."""
        cs = self.n_cell_size
        prob = self.softmax(self.convPb(self.relu(self.convPa(z))))
        nodust = prob[:, :-1].permute(0, 2, 3, 1)
        det = nodust.reshape(z.shape[0], H // cs, W // cs, cs, cs)
        return det.permute(0, 1, 3, 2, 4).reshape(z.shape[0], (H // cs) * cs, (W // cs) * cs)

    def descriptor(self, z: torch.Tensor) -> torch.Tensor:
        d = self.convDb(self.relu(self.convDa(z)))
        return d / d.norm(p=2, dim=1, keepdim=True).clamp_min(1e-6)


def load_superpoint(path: str, dev: torch.device) -> SuperPoint:
    sp = SuperPoint().to(dev).eval()
    sp.load_state_dict(torch.load(path, map_location="cpu"))
    return sp


@torch.no_grad()
def superpoint_det_desc(sp: SuperPoint, imgs: torch.Tensor, chunk: int = 4):
    """imgs (V,H,W,3) -> (detection map at full resolution, descriptors at 1/8 resolution)."""
    dets, descs = [], []
    for s in range(0, imgs.shape[0], chunk):
        x = imgs[s:s + chunk]
        z = sp.backbone(x)
        dets.append(sp.detection(z, x.shape[1], x.shape[2]))
        descs.append(sp.descriptor(z))
    return torch.cat(dets), torch.cat(descs)


@torch.no_grad()
def superpoint_det(sp: SuperPoint, imgs: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """Detection map only (used for baking the supervision)."""
    out = []
    for s in range(0, imgs.shape[0], chunk):
        x = imgs[s:s + chunk]
        out.append(sp.detection(sp.backbone(x), x.shape[1], x.shape[2]))
    return torch.cat(out)


def sample_desc(desc: torch.Tensor, uv: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Bilinear sample of a descriptor map (C,h,w) at pixel positions uv (N,2), re-normalized."""
    g = uv.clone()
    g[:, 0] = g[:, 0] / (W - 1) * 2 - 1
    g[:, 1] = g[:, 1] / (H - 1) * 2 - 1
    out = Fn.grid_sample(desc[None], g[None, :, None, :], mode="bilinear", align_corners=True)[0, :, :, 0].T
    return out / out.norm(dim=1, keepdim=True).clamp_min(1e-6)


def nms_2d(det: torch.Tensor, radius: int, thr: float, topk: int):
    """Local maxima of a detection map above `thr`, at most `topk`. Returns (uv (N,2), score)."""
    mx = Fn.max_pool2d(det[None, None], radius * 2 + 1, 1, radius)[0, 0]
    idx = ((det >= mx) & (det > thr)).nonzero(as_tuple=False)
    if idx.numel() == 0:
        return torch.zeros((0, 2), device=det.device), torch.zeros((0,), device=det.device)
    sc = det[idx[:, 0], idx[:, 1]]
    if topk and len(sc) > topk:
        sel = torch.topk(sc, topk).indices
        idx, sc = idx[sel], sc[sel]
    return torch.stack([idx[:, 1].float(), idx[:, 0].float()], 1), sc


_D2NET = None


def _d2net(ckpt: str, dev):
    """D2-Net dense features: VGG16 features up to conv4_3 (stride 8, 512 channels)."""
    global _D2NET
    if _D2NET is None:
        import torchvision
        net = torch.nn.Sequential(*list(torchvision.models.vgg16().features.children())[:23]).to(dev).eval()
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
        sd = {k.replace("dense_feature_extraction.model.", ""): v
              for k, v in sd.items() if k.startswith("dense_feature_extraction.model.")}
        net.load_state_dict(sd, strict=False)
        _D2NET = net
    return _D2NET


@torch.no_grad()
def d2net_det_desc(imgs: torch.Tensor, ckpt: str, dev, chunk: int = 4, edge_threshold: float = 5.0,
                   topk: int = 2048) -> Tuple[List[np.ndarray], torch.Tensor]:
    """Single-scale D2-Net detection as in the authors' `process_multiscale`:
    channel and spatial maxima with an edge test on the feature map, sub-pixel
    refinement, and mapping to image coordinates. Returns (keypoints per image, dense descriptors)."""
    net = _d2net(ckpt, dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    H, W = imgs.shape[1], imgs.shape[2]
    kps, descs = [], []
    for s0 in range(0, imgs.shape[0], chunk):
        x = imgs[s0:s0 + chunk].permute(0, 3, 1, 2)
        f = net((x - mean) / std)
        b = f.shape[0]
        descs.append(f)
        e = torch.exp(f - f.amax(dim=1, keepdim=True))
        alpha = e / e.sum(dim=1, keepdim=True)
        lmax = Fn.max_pool2d(f, 3, stride=1, padding=1)
        soft = alpha * (f / lmax.clamp_min(1e-6))
        dii = f[:, :, :-2, 1:-1] - 2 * f[:, :, 1:-1, 1:-1] + f[:, :, 2:, 1:-1]
        djj = f[:, :, 1:-1, :-2] - 2 * f[:, :, 1:-1, 1:-1] + f[:, :, 1:-1, 2:]
        dij = 0.25 * (f[:, :, 2:, 2:] - f[:, :, 2:, :-2] - f[:, :, :-2, 2:] + f[:, :, :-2, :-2])
        det_h = dii * djj - dij * dij
        tr = dii + djj
        thr_e = (edge_threshold + 1) ** 2 / edge_threshold
        ok = (det_h > 0) & (tr * tr / det_h.clamp_min(1e-12) <= thr_e)
        keep = torch.zeros_like(f, dtype=torch.bool)
        keep[:, :, 1:-1, 1:-1] = ok
        keep &= (f == f.amax(dim=1, keepdim=True)) & (f == lmax)
        di = torch.zeros_like(f); dj = torch.zeros_like(f)
        di[:, :, 1:-1, 1:-1] = 0.5 * (f[:, :, 2:, 1:-1] - f[:, :, :-2, 1:-1])
        dj[:, :, 1:-1, 1:-1] = 0.5 * (f[:, :, 1:-1, 2:] - f[:, :, 1:-1, :-2])
        Hii = torch.zeros_like(f); Hjj = torch.zeros_like(f); Hij = torch.zeros_like(f)
        Hii[:, :, 1:-1, 1:-1] = dii; Hjj[:, :, 1:-1, 1:-1] = djj; Hij[:, :, 1:-1, 1:-1] = dij
        dH = Hii * Hjj - Hij * Hij
        inv = torch.where(dH.abs() > 1e-12, 1.0 / dH, torch.zeros_like(dH))
        si = (-inv * (Hjj * di - Hij * dj)).clamp(-0.5, 0.5)
        sj = (-inv * (-Hij * di + Hii * dj)).clamp(-0.5, 0.5)
        for bi in range(b):
            idx = keep[bi].nonzero(as_tuple=False)
            if len(idx) == 0:
                kps.append(np.zeros((0, 2), np.float32))
                continue
            cc, ii, jj = idx[:, 0], idx[:, 1], idx[:, 2]
            sc = soft[bi, cc, ii, jj]
            if len(sc) > topk:
                sel = torch.topk(sc, topk).indices
                cc, ii, jj = cc[sel], ii[sel], jj[sel]
            fi = ii.float() + si[bi, cc, ii, jj]
            fj = jj.float() + sj[bi, cc, ii, jj]
            yi = (fi * 8 + 3.5).clamp(0, H - 1)
            xj = (fj * 8 + 3.5).clamp(0, W - 1)
            kps.append(torch.stack([xj, yi], 1).cpu().numpy().astype(np.float32))
    return kps, torch.cat(descs)
