"""Train DetField on dense targets (objects and real-scene crops).

Each step takes `num_points` points of every sample as encoder input and as
target anchors, draws 75% of the queries near these points and 25% uniformly
in the cube, and minimizes the weighted BCE of `detfield.model.dense_loss`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detfield.data import FieldDataset, collate  # noqa: E402
from detfield.field import parse_extra_grids  # noqa: E402
from detfield.model import DetField, LossCfg, dense_loss  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--target", required=True, help="per-point target file, e.g. sal_target.npy")
    ap.add_argument("--features", default="", help="comma-separated per-point feature files")
    ap.add_argument("--qfeat", action="store_true", help="also give the features to the decoder at each query")
    ap.add_argument("--train_list", default="train.txt")
    ap.add_argument("--val_list", default="val.txt")
    ap.add_argument("--init_from", default=None, help="initialize the weights from this checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_points", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_min", type=float, default=1e-6)
    ap.add_argument("--rot_deg", type=float, default=0.0, help="random rotation, maximum angle")
    ap.add_argument("--trans", type=float, default=0.0, help="random translation per axis")
    ap.add_argument("--noise", type=float, default=0.0, help="Gaussian point noise")
    ap.add_argument("--downsample_min", type=float, default=1.0, help="keep a random fraction in [min, 1]")
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (0: full run)")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


# Fixed settings of all models in the thesis.
GRID_RESO, EXTRA_GRIDS, C_DIM, HIDDEN_DIM, N_BLOCKS, PADDING = 32, "64:64,128:32", 128, 256, 5, 0.1
NUM_QUERIES, Q_NEAR_RATIO, Q_UNIFORM_RATIO = 8192, 0.6, 0.2
Q_NEAR_STD, Q_NEAR_GAMMA, Q_VOXEL = 0.01, 2.0, 0.03


def sample_points(pcs, sals, cnts, num_points, feats=None):
    """Draw num_points points per sample (with repetition if needed)."""
    dev, dt, B = pcs[0].device, pcs[0].dtype, len(pcs)
    out_pc = torch.zeros((B, num_points, 3), device=dev, dtype=dt)
    out_sal = torch.zeros((B, num_points), device=dev, dtype=dt)
    out_cnt = torch.zeros((B, num_points), device=dev, dtype=dt)
    out_ft = None if feats is None else torch.zeros((B, num_points, feats[0].shape[1]), device=dev, dtype=dt)
    for b, (pc, sal, cnt) in enumerate(zip(pcs, sals, cnts)):
        n = int(pc.shape[0])
        if n <= 0:
            continue
        if n >= num_points:
            idx = torch.randperm(n, device=dev)[:num_points]
        else:
            idx = torch.cat([torch.arange(n, device=dev), torch.randint(0, n, (num_points - n,), device=dev)])
        out_pc[b], out_sal[b], out_cnt[b] = pc[idx], sal[idx], cnt[idx]
        if out_ft is not None:
            out_ft[b] = feats[b][idx]
    return out_pc, out_sal, out_cnt, out_ft


def _voxel_uniform(pc_b: torch.Tensor, m: int, voxel_size: float, q_min=-0.5, q_max=0.5) -> torch.Tensor:
    """m points of pc_b, drawn so that every occupied voxel is equally likely."""
    dev, dt, N = pc_b.device, pc_b.dtype, int(pc_b.shape[0])
    vs = max(float(voxel_size), 1e-6)
    g = max(int(torch.ceil(torch.tensor((q_max - q_min) / vs, device=dev)).item()) + 1, 2)
    v = torch.clamp(torch.floor((pc_b - q_min) / vs).to(torch.int64), min=0, max=g - 1)
    uniq, inv = torch.unique(v[:, 0] + v[:, 1] * g + v[:, 2] * (g * g), return_inverse=True)
    V = int(uniq.shape[0])
    perm = torch.argsort(inv)
    counts = torch.bincount(inv, minlength=V)
    starts = torch.cumsum(counts, dim=0) - counts
    vid = torch.randint(0, V, (m,), device=dev)
    r = (torch.rand((m,), device=dev) * counts[vid].clamp_min(1).to(dt)).to(torch.int64)
    return pc_b[perm[torch.clamp(starts[vid] + r, min=0, max=N - 1)]]


def sample_queries(pc: torch.Tensor, num_queries: int, q_min=-0.5, q_max=0.5) -> torch.Tensor:
    B, _, _ = pc.shape
    s = max(Q_NEAR_RATIO + 0.0 + Q_UNIFORM_RATIO, 1e-8)
    m_near = int(num_queries * (Q_NEAR_RATIO / s))
    m_uni = num_queries - m_near - int(num_queries * (0.0 / s))
    q_near = torch.zeros((B, m_near, 3), device=pc.device, dtype=pc.dtype)
    for b in range(B):
        base = _voxel_uniform(pc[b], m_near, Q_VOXEL)
        scale = torch.rand((m_near, 1), device=pc.device, dtype=pc.dtype).pow(Q_NEAR_GAMMA)
        q_near[b] = base + torch.randn_like(base) * (Q_NEAR_STD * scale)
    q_uni = (q_max - q_min) * torch.rand((B, m_uni, 3), device=pc.device, dtype=pc.dtype) + q_min
    return torch.clamp(torch.cat([q_near, q_uni], dim=1), q_min, q_max)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    feats: List[str] = [f.strip() for f in args.features.split(",") if f.strip()]

    train_ds = FieldDataset(args.data_root, args.train_list, args.target, feats, augment=True,
                            downsample_min_ratio=args.downsample_min, noise_std=args.noise,
                            rot_deg=args.rot_deg, trans=args.trans)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                          pin_memory=True, collate_fn=collate, drop_last=False)
    val_dl = None
    if args.val_every > 0 and (Path(args.data_root) / args.val_list).exists():
        val_ds = FieldDataset(args.data_root, args.val_list, args.target, feats, augment=False)
        val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                            pin_memory=True, collate_fn=collate, drop_last=False)

    feat_dim = len(feats)
    qfeat_dim = feat_dim if args.qfeat else 0
    model = DetField(c_dim=C_DIM, hidden_dim=HIDDEN_DIM, grid_reso=GRID_RESO, padding=PADDING,
                     n_blocks_enc=N_BLOCKS, n_blocks_dec=N_BLOCKS, extra_grids=parse_extra_grids(EXTRA_GRIDS),
                     feat_dim=feat_dim, qfeat_dim=qfeat_dim).to(dev)
    if args.init_from:
        sd = torch.load(args.init_from, map_location="cpu", weights_only=False)["model"]
        cur = model.state_dict()
        # The first encoder layer changes shape when features are added; it is re-initialized.
        sd = {k: v for k, v in sd.items() if not (k in cur and tuple(cur[k].shape) != tuple(v.shape))}
        model.load_state_dict(sd, strict=False)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs, eta_min=args.lr_min)
    cfg = LossCfg()
    saved_args = dict(extra_grids=EXTRA_GRIDS, c_dim=C_DIM, hidden_dim=HIDDEN_DIM, grid_reso=GRID_RESO,
                      padding=PADDING, n_blocks_enc=N_BLOCKS, n_blocks_dec=N_BLOCKS, feat_dim=feat_dim,
                      qfeat_dim=qfeat_dim, feat_names=",".join(feats), target=args.target)

    def run_batch(batch):
        pc, sal, cnt, feat = sample_points(batch["pc"], batch["sal"], batch["vis_cnt"], args.num_points,
                                           feats=batch.get("feat"))
        q = sample_queries(pc, NUM_QUERIES)
        qfeat = None
        if feat is not None and qfeat_dim:
            with torch.no_grad():
                nn_idx = torch.cdist(q, pc, p=2).min(dim=2).indices
                qfeat = torch.gather(feat, 1, nn_idx.unsqueeze(-1).expand(-1, -1, feat.shape[-1]))
        return dense_loss(model(pc, q, feat=feat, qfeat=qfeat), q, pc, sal, cnt, cfg)

    def to_dev(batch):
        return {k: [x.to(dev, non_blocking=True) for x in v] for k, v in batch.items()}

    model.train()
    step = 0
    for ep in range(1, args.epochs + 1):
        tot, n = 0.0, 0
        for batch in train_dl:
            optim.zero_grad(set_to_none=True)
            loss, logs = run_batch(to_dev(batch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optim.step()
            tot, n, step = tot + logs["loss"], n + 1, step + 1
            if args.log_every > 0 and step % args.log_every == 0:
                print(f"ep={ep} step={step} loss={logs['loss']:.6f}", flush=True)
            if args.max_steps and step >= args.max_steps:
                return
        print(f"epoch={ep} train_loss={tot / max(n, 1):.6f}", flush=True)
        if val_dl is not None and ep % args.val_every == 0:
            model.eval()
            vt, vn = 0.0, 0
            with torch.no_grad():
                for batch in val_dl:
                    vt, vn = vt + run_batch(to_dev(batch))[1]["loss"], vn + 1
            print(f"epoch={ep} val_loss={vt / max(vn, 1):.6f}", flush=True)
            model.train()
        sched.step()
        if args.save_every > 0 and ep % args.save_every == 0:
            torch.save({"epoch": ep, "model": model.state_dict(), "optim": optim.state_dict(), "args": saved_args},
                       out / f"detfield_ep{ep:03d}.pth")


if __name__ == "__main__":
    main()
