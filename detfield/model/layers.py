"""Point encoder and implicit decoder of DetField.

The encoder is a local-pooling PointNet that scatters per-point features into
voxel grids at several resolutions, each refined by a 3D U-Net. The decoder
samples the grids at a query location (trilinear) and maps the features,
together with the position of the query inside its finest voxel and optional
per-query features, to a logit.
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet3d import UNet3D


def normalize_3d_coordinate(p: torch.Tensor, padding: float = 0.1,
                            z_max: float = 0.5, z_min: float = -0.5) -> torch.Tensor:
    """Map coordinates of the padded unit cube to [0, 1)."""
    p_n = p / (1.0 + padding + 1e-8)
    xy = p_n[..., 0:2] + 0.5
    z = torch.clamp(p_n[..., 2], z_min, z_max)
    z = (z - z_min) / (z_max - z_min + 1e-8)
    out = torch.cat([xy, z.unsqueeze(-1)], dim=-1)
    return torch.clamp(out, 0.0, 1.0 - 1e-6)


def coordinate2index(x: torch.Tensor, reso: int) -> torch.Tensor:
    ijk = torch.clamp((x * reso).long(), 0, reso - 1)
    i, j, k = ijk[..., 0], ijk[..., 1], ijk[..., 2]
    return (i + reso * (j + reso * k)).long()


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """src (B,C,N), index (B,N) -> (B,C,dim_size)."""
    B, C, N = src.shape
    out = torch.zeros((B, C, dim_size), device=src.device, dtype=src.dtype)
    cnt = torch.zeros((B, 1, dim_size), device=src.device, dtype=src.dtype)
    out.scatter_add_(dim=2, index=index.unsqueeze(1).expand(-1, C, -1), src=src)
    ones = torch.ones((B, 1, N), device=src.device, dtype=src.dtype)
    cnt.scatter_add_(dim=2, index=index.unsqueeze(1), src=ones)
    return out / (cnt + 1e-6)


class ResnetBlockFC(nn.Module):
    def __init__(self, size_in: int, size_out: int | None = None, size_h: int | None = None) -> None:
        super().__init__()
        size_out = size_in if size_out is None else size_out
        size_h = min(size_in, size_out) if size_h is None else size_h
        self.fc_0 = nn.Linear(size_in, size_h)
        self.fc_1 = nn.Linear(size_h, size_out)
        self.actvn = nn.ReLU()
        self.shortcut = None if size_in == size_out else nn.Linear(size_in, size_out, bias=False)
        nn.init.zeros_(self.fc_1.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        net = self.fc_0(self.actvn(x))
        dx = self.fc_1(self.actvn(net))
        x_s = x if self.shortcut is None else self.shortcut(x)
        return x_s + dx


class PointEncoder(nn.Module):
    """Input (B,N,3+F): coordinates followed by F per-point features.

    The features enter only the first layer; voxel indices use the coordinates.
    `extra_grids` lists further (resolution, channels) grids next to the main one.
    """

    def __init__(self, c_dim: int = 128, dim: int = 3, hidden_dim: int = 256,
                 grid_resolution: int = 32, padding: float = 0.1, n_blocks: int = 5,
                 extra_grids: tuple = ()) -> None:
        super().__init__()
        self.reso_grid = grid_resolution
        self.padding = padding
        self.fc_pos = nn.Linear(dim, 2 * hidden_dim)
        self.blocks = nn.ModuleList([ResnetBlockFC(2 * hidden_dim, hidden_dim) for _ in range(n_blocks)])
        self.fc_c = nn.Linear(hidden_dim, c_dim)
        self.unet3d = UNet3D(in_channels=c_dim, out_channels=c_dim, f_maps=max(16, c_dim // 4),
                             num_levels=3, layer_order="cr")
        self.extra_grids = tuple((int(r), int(c)) for r, c in extra_grids)
        if self.extra_grids:
            self.extra_fc_c = nn.ModuleList([nn.Linear(hidden_dim, c) for _, c in self.extra_grids])
            self.extra_unet3d = nn.ModuleList(
                [UNet3D(in_channels=c, out_channels=c, f_maps=max(8, c // 4), num_levels=3, layer_order="cr")
                 for _, c in self.extra_grids])

    def _pool_local(self, index: torch.Tensor, net: torch.Tensor) -> torch.Tensor:
        B, N, H = net.shape
        fea = scatter_mean(net.permute(0, 2, 1), index, dim_size=self.reso_grid ** 3)
        return fea.gather(dim=2, index=index.unsqueeze(1).expand(-1, H, -1)).permute(0, 2, 1)

    def _to_grid(self, p: torch.Tensor, c: torch.Tensor, reso: int, unet: nn.Module) -> torch.Tensor:
        index = coordinate2index(normalize_3d_coordinate(p.clone(), padding=self.padding), reso)
        grid = scatter_mean(c.permute(0, 2, 1), index, dim_size=reso ** 3)
        return unet(grid.reshape(p.size(0), int(c.shape[-1]), reso, reso, reso))

    def forward(self, p: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        p_xyz = p[..., :3]
        idx = coordinate2index(normalize_3d_coordinate(p_xyz.clone(), padding=self.padding), self.reso_grid)
        net = self.blocks[0](self.fc_pos(p))
        for block in self.blocks[1:]:
            net = block(torch.cat([net, self._pool_local(idx, net)], dim=2))
        grids = [self._to_grid(p_xyz, self.fc_c(net), self.reso_grid, self.unet3d)]
        for k, (reso, _) in enumerate(self.extra_grids):
            grids.append(self._to_grid(p_xyz, self.extra_fc_c[k](net), reso, self.extra_unet3d[k]))
        return {"grids": grids}


class FieldDecoder(nn.Module):
    """Decode one value per query from the feature grids.

    `feat_dim` > 0 appends per-query features to the in-voxel coordinate.
    """

    def __init__(self, dim: int = 3, c_dim: int = 128, out_dim: int = 1, feat_dim: int = 0,
                 hidden_size: int = 256, n_blocks: int = 5, padding: float = 0.1,
                 extra_grids: tuple = ()) -> None:
        super().__init__()
        self.n_blocks = n_blocks
        self.padding = padding
        total_c = c_dim + sum(int(c) for _, c in extra_grids)
        self.fc_c = nn.ModuleList([nn.Linear(total_c, hidden_size) for _ in range(n_blocks)])
        self.feat_dim = int(feat_dim)
        self.fc_p = nn.Linear(dim + self.feat_dim, hidden_size)
        self.blocks = nn.ModuleList([ResnetBlockFC(hidden_size) for _ in range(n_blocks)])
        self.fc_out = nn.Linear(hidden_size, out_dim)

    def _sample(self, p: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        p_nor = normalize_3d_coordinate(p.clone().contiguous(), padding=self.padding)
        vgrid = 2.0 * p_nor[:, :, None, None].float() - 1.0
        feat = F.grid_sample(grid, vgrid, padding_mode="border", align_corners=True, mode="bilinear")
        return feat.squeeze(-1).squeeze(-1).transpose(1, 2)

    def _local_coordinate(self, p: torch.Tensor, reso: int) -> torch.Tensor:
        p_nor = normalize_3d_coordinate(p.clone(), padding=self.padding)
        return ((p_nor * reso) % 1.0) * 2.0 - 1.0

    def forward(self, p: torch.Tensor, enc: Dict[str, List[torch.Tensor]],
                qfeat: torch.Tensor | None = None) -> torch.Tensor:
        grids = enc["grids"]
        feats = [self._sample(p[:, :, :3], g) for g in grids]
        c = torch.cat(feats, dim=2) if len(feats) > 1 else feats[0]
        p_in = self._local_coordinate(p[:, :, :3], max(g.shape[-1] for g in grids))
        if qfeat is not None:
            p_in = torch.cat([p_in.float(), qfeat.float()], dim=-1)
        net = self.fc_p(p_in.float())
        for i in range(self.n_blocks):
            net = self.blocks[i](net + self.fc_c[i](c))
        return self.fc_out(F.relu(net))
