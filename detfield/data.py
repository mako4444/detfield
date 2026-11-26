"""Training samples: a point cloud with a baked target and a visibility count per point.

Layout: <root>/<list file> with one "<group> <name>" per line, and per sample
<root>/<group>/<name>/{pc.npy, vis_cnt.npy, <target>.npy, <feature>.npy ...}.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.stats import rankdata
from torch.utils.data import Dataset


def read_list(path: Path) -> List[tuple]:
    return [tuple(l.split()) for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith("#")]


def _axis_angle_to_R(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    x, y, z = axis[0], axis[1], axis[2]
    c, s = torch.cos(angle), torch.sin(angle)
    C = 1.0 - c
    return torch.stack([
        torch.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s]),
        torch.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s]),
        torch.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C]),
    ], dim=0).to(dtype=axis.dtype)


class FieldDataset(Dataset):
    """Training split: random subsampling, a random rigid motion, point noise and
    removal of points outside the unit cube. Other splits are not augmented."""

    def __init__(self, root, list_file: str, target: str, features=(), augment: bool = False,
                 downsample_min_ratio: float = 1.0, noise_std: float = 0.0, rot_deg: float = 0.0,
                 trans: float = 0.0) -> None:
        self.root = Path(root)
        self.items = read_list(self.root / list_file)
        self.target = target
        self.features = tuple(features)
        self.augment = augment
        self.downsample_min_ratio = float(downsample_min_ratio)
        self.noise_std = float(noise_std)
        self.rot_deg = float(rot_deg)
        self.trans = float(trans)

    def __len__(self) -> int:
        return len(self.items)

    def _downsample(self, pc, sal, cnt, feat):
        rmin = max(min(self.downsample_min_ratio, 1.0), 0.0)
        if not self.augment or rmin >= 1.0 or pc.shape[0] <= 1:
            return pc, sal, cnt, feat
        r = float((rmin + (1.0 - rmin) * torch.rand(())).item())
        idx = torch.randperm(pc.shape[0])[:max(1, int(pc.shape[0] * r))]
        return pc[idx], sal[idx], cnt[idx], (None if feat is None else feat[idx])

    def _random_motion(self):
        R, t = torch.eye(3), torch.zeros(3)
        if self.rot_deg > 0.0:
            axis = torch.randn(3)
            axis = axis / axis.norm(p=2).clamp_min(1e-12)
            angle = (2.0 * torch.rand(()) - 1.0) * float(self.rot_deg * np.pi / 180.0)
            R = _axis_angle_to_R(axis, angle)
        if self.trans > 0.0:
            t = (2.0 * torch.rand(3) - 1.0) * float(self.trans)
        return R, t

    def _move_and_crop(self, pc, sal, cnt, feat):
        """Apply a random motion and noise, keep the points inside the unit cube;
        retry up to five times if fewer than 2000 points remain."""
        if not self.augment or (self.rot_deg <= 0.0 and self.trans <= 0.0 and self.noise_std <= 0.0):
            return pc, sal, cnt, feat
        for _ in range(5):
            R, t = self._random_motion()
            pc2 = pc @ R.T + t
            if self.noise_std > 0.0:
                pc2 = pc2 + torch.randn_like(pc2) * self.noise_std
            m = (pc2.abs() <= 0.5).all(dim=1)
            if int(m.sum()) >= 2000:
                return pc2[m], sal[m], cnt[m], (None if feat is None else feat[m])
        return pc, sal, cnt, feat

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        d = self.root.joinpath(*self.items[idx])
        pc = torch.from_numpy(np.load(d / "pc.npy").astype(np.float32))
        n = pc.shape[0]
        sal = torch.from_numpy(np.load(d / self.target).astype(np.float32))
        cnt = torch.from_numpy(np.load(d / "vis_cnt.npy").astype(np.float32))
        assert sal.shape == (n,) and cnt.shape == (n,), d
        feat = None
        if self.features:
            cols = [rankdata(np.load(d / f).astype(np.float64).reshape(-1)) / n for f in self.features]
            feat = torch.from_numpy(np.stack(cols, 1).astype(np.float32))
        pc, sal, cnt, feat = self._downsample(pc, sal, cnt, feat)
        pc, sal, cnt, feat = self._move_and_crop(pc.float(), sal.float(), cnt.float(), feat)
        out = {"pc": pc, "sal": sal, "vis_cnt": cnt}
        if feat is not None:
            out["feat"] = feat
        return out


def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Keep variable-size samples as lists."""
    return {k: [b[k] for b in batch] for k in batch[0]}
