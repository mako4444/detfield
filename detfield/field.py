"""Loading a trained DetField and evaluating it on a point cloud."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata

from .model import DetField


def parse_extra_grids(spec) -> tuple:
    """'64:64,128:32' -> ((64, 64), (128, 32))."""
    if not isinstance(spec, str):
        return tuple(tuple(int(v) for v in x) for x in (spec or ()))
    return tuple((int(a), int(b)) for a, b in (x.split(":") for x in spec.split(",") if x.strip()))


def load_model(ckpt_path: str | Path, dev: torch.device) -> Tuple[DetField, int, dict]:
    """Build the model from the arguments stored in the checkpoint. Returns (model, epoch, args)."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    a = ckpt.get("args", {}) or {}
    model = DetField(
        extra_grids=parse_extra_grids(a.get("extra_grids", "")),
        c_dim=int(a.get("c_dim", 128)), hidden_dim=int(a.get("hidden_dim", 256)),
        grid_reso=int(a.get("grid_reso", 32)), padding=float(a.get("padding", 0.1)),
        n_blocks_enc=int(a.get("n_blocks_enc", 5)), n_blocks_dec=int(a.get("n_blocks_dec", 5)),
        feat_dim=int(a.get("feat_dim", 0) or 0), qfeat_dim=int(a.get("qfeat_dim", 0) or 0),
    ).to(dev)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, int(ckpt.get("epoch", -1)), a


def feature_names(args: dict) -> list:
    return [f.strip() for f in str(args.get("feat_names", "") or "").split(",") if f.strip()]


def rank_features(sample_dir: Path, names: Sequence[str], n: int) -> np.ndarray | None:
    """Load per-point feature files and normalize each by its rank to (0, 1]."""
    if not names:
        return None
    cols = []
    for fn in names:
        a = np.load(Path(sample_dir) / fn).astype(np.float64).reshape(-1)
        if len(a) != n:
            raise ValueError(f"{sample_dir}/{fn}: {len(a)} values for {n} points")
        cols.append(rankdata(a) / len(a))
    return np.stack(cols, 1)


@torch.no_grad()
def predict(model: DetField, pc: np.ndarray, dev: torch.device, num_points_encoder: int,
            chunk: int, gen: torch.Generator, feat: np.ndarray | None = None) -> np.ndarray:
    """Field value at every point of `pc`. The encoder sees a random subset of
    at most `num_points_encoder` points; the decoder runs on all points."""
    pc_t = torch.from_numpy(pc).float().to(dev)
    ft_t = None if feat is None else torch.from_numpy(
        np.asarray(feat, dtype=np.float32).reshape(len(pc), -1)).to(dev)
    n = pc_t.shape[0]
    if n > num_points_encoder:
        idx = torch.randperm(n, device=dev, generator=gen)[:num_points_encoder]
        enc_pc, enc_ft = pc_t[idx], (None if ft_t is None else ft_t[idx])
    else:
        enc_pc, enc_ft = pc_t, ft_t
    enc_in = enc_pc if enc_ft is None else torch.cat([enc_pc, enc_ft], dim=-1)
    enc = model.encoder(enc_in[None, ...])
    out = torch.zeros((n,), device=dev)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        qf = None if (ft_t is None or not model.qfeat_dim) else ft_t[None, s:e, :]
        logit = model.sal_decoder(pc_t[None, s:e, :], enc, qfeat=qf)
        out[s:e] = torch.sigmoid(logit.squeeze(-1).squeeze(0))
    return out.cpu().numpy()


def predict_tta(model: DetField, P: np.ndarray, feat: np.ndarray | None, dev: torch.device,
                seeds: int, rots: int, num_points_encoder: int, chunk: int = 200000) -> np.ndarray:
    """Test-time averaging over `rots` poses (the input and rots-1 random rotations
    about the centroid) and `seeds` encoder subsets each. With more than one pass,
    each pass is rank-normalized before averaging."""
    acc = np.zeros(len(P))
    n = 0
    for r in range(rots):
        if r == 0:
            Pr = P
        else:
            R = Rotation.random(random_state=1000 + r).as_matrix()
            mu = P.mean(0)
            Pr = (P - mu) @ R.T + mu
        for s in range(seeds):
            g = torch.Generator(device=dev)
            g.manual_seed(s)
            o = np.asarray(predict(model, Pr, dev, num_points_encoder, chunk, g, feat=feat), dtype=np.float64)
            acc += rankdata(o) / len(o) if seeds * rots > 1 else o
            n += 1
    return (acc / n).astype(np.float32)
