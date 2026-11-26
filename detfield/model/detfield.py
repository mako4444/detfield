"""DetField: a continuous field of image detectability over a point cloud."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import FieldDecoder, PointEncoder


@dataclass
class LossCfg:
    sigma_shell: float = 0.01   # width of the target shell around the surface
    c0: float = 6.0             # visibility count at which a target gets full weight


class DetField(nn.Module):
    """encoder(points[, per-point features]) -> feature grids; decoder(query) -> logit.

    `feat_dim` per-point features are appended to the encoder input, and with
    `qfeat_dim` > 0 the same features of the nearest point are given to the
    decoder at each query.
    """

    def __init__(self, c_dim: int = 128, hidden_dim: int = 256, grid_reso: int = 32,
                 padding: float = 0.1, n_blocks_enc: int = 5, n_blocks_dec: int = 5,
                 extra_grids: tuple = (), feat_dim: int = 0, qfeat_dim: int = 0) -> None:
        super().__init__()
        self.extra_grids = tuple((int(r), int(c)) for r, c in extra_grids)
        self.feat_dim = int(feat_dim)
        self.qfeat_dim = int(qfeat_dim)
        self.encoder = PointEncoder(c_dim=c_dim, dim=3 + self.feat_dim, hidden_dim=hidden_dim,
                                    grid_resolution=grid_reso, padding=padding, n_blocks=n_blocks_enc,
                                    extra_grids=self.extra_grids)
        dec = dict(c_dim=c_dim, hidden_size=hidden_dim, n_blocks=n_blocks_dec, padding=padding,
                   extra_grids=self.extra_grids)
        self.sal_decoder = FieldDecoder(out_dim=1, feat_dim=self.qfeat_dim, **dec)
        # Two auxiliary heads that the method does not use. They are part of the
        # released checkpoints, and their initialization is part of the seeded
        # training run, so they are kept.
        self.occ_decoder = FieldDecoder(out_dim=1, **dec)
        self.desc_decoder = FieldDecoder(out_dim=256, **dec)

    def forward(self, pc: torch.Tensor, q: torch.Tensor, feat: torch.Tensor | None = None,
                qfeat: torch.Tensor | None = None) -> torch.Tensor:
        """pc (B,N,3), q (B,M,3), feat (B,N,F), qfeat (B,M,F) -> logits (B,M)."""
        enc = self.encoder(pc if feat is None else torch.cat([pc, feat], dim=-1))
        return self.sal_decoder(q, enc, qfeat=qfeat).squeeze(-1)


def dense_loss(logit: torch.Tensor, q: torch.Tensor, pc: torch.Tensor, pc_sal: torch.Tensor,
               pc_vis_cnt: torch.Tensor, cfg: LossCfg) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Weighted BCE against the shell target of the nearest anchor point.

    t(q) = s(nn(q)) * exp(-d^2 / (2 sigma^2)), weight min(cnt(nn(q)) / c0, 1),
    and queries farther than 2 sigma from every anchor are masked out.
    """
    d = torch.cdist(q, pc, p=2)
    dmin, idx = d.min(dim=2)
    nn_sal = torch.gather(pc_sal, 1, idx)
    nn_cnt = torch.gather(pc_vis_cnt, 1, idx)
    sigma = float(cfg.sigma_shell)
    target = (nn_sal * torch.exp(-(dmin * dmin) / (2.0 * sigma * sigma))).clamp(0.0, 1.0).detach()
    weight = (nn_cnt / max(cfg.c0, 1e-6)).clamp(0.0, 1.0)
    weight = (weight * (dmin <= 2.0 * sigma).float()).detach()
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    loss = (weight * bce).sum() / weight.sum().clamp_min(1e-6)
    return loss, {"loss": float(loss.detach().cpu())}
