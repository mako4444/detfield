"""Fine-tune the scene model on sparse inputs (Section 3.9.2).

Each sample is rotated about its centroid by a uniform random rotation, moved by
a small translation, and thinned by voxel subsampling with a random spacing in
[s_lo, s_hi] millimeters. The encoder sees all sparse points with their nine
features, computed and rank-normalized on the sparse points. The target is
anchored on the dense points: t(q) = s(nn(q)) exp(-d^2 / 2 sigma^2) with sigma = 1 cm.
Queries: 40% dense points, 40% candidate locations between the sparse points,
20% dense points with Gaussian offsets. Queries farther than 3 sigma from the
surface are negatives with weight 1; closer ones are weighted by min(cnt/c0, 1).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detfield.features import FEATS9, candidates, crop_scale, point_features, voxel_subsample_norm  # noqa: E402
from detfield.field import load_model  # noqa: E402


class SparseDataset(Dataset):
    def __init__(self, rows, a, seed):
        self.rows, self.a, self.seed = rows, a, seed
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        a = self.a
        rng = np.random.default_rng((self.seed, self.epoch, i))
        v, c = self.rows[i]
        D = Path(a.data_root) / v / c
        P = np.load(D / "pc.npy").astype(np.float64)
        t = np.load(D / a.target).astype(np.float64)
        cnt = np.load(D / "vis_cnt.npy").astype(np.float64)
        sc = crop_scale(np.loadtxt(D / "transform.txt"))
        R = Rotation.random(random_state=int(rng.integers(1 << 31))).as_matrix()
        mu = P.mean(0)
        P = (P - mu) @ R.T + mu + rng.uniform(-a.trans, a.trans, 3)
        keep = np.all(np.abs(P) <= 0.5, 1)
        P, t, cnt = P[keep], t[keep], cnt[keep]
        s_mm = rng.uniform(a.s_lo, a.s_hi)
        vox = s_mm / 1000.0 * sc
        idx = voxel_subsample_norm(P, vox, rng)
        if len(idx) > a.max_enc:
            idx = np.sort(rng.choice(idx, a.max_enc, replace=False))
        S = P[idx]
        f = point_features(S, workers=4)
        feat = np.stack([rankdata(f[k]) / len(S) for k in FEATS9], 1)
        sig = a.sigma_cm / 100.0 * sc
        M = a.num_queries
        m1 = int(0.4 * M); m2 = int(0.4 * M); m3 = M - m1 - m2
        q1 = P[rng.integers(0, len(P), m1)]
        C, _ = candidates(S, vox, 6, rng)
        q2 = C[rng.integers(0, len(C), m2)]
        q3 = P[rng.integers(0, len(P), m3)] + rng.normal(0, 2 * sig, (m3, 3))
        q = np.clip(np.concatenate([q1, q2, q3]), -0.5, 0.5)
        d, nn = cKDTree(P).query(q, workers=2)
        tgt = t[nn] * np.exp(-d * d / (2 * sig * sig))
        w = np.where(d < 3 * sig, np.minimum(cnt[nn] / a.c0, 1.0), 1.0)
        _, qn = cKDTree(S).query(q, workers=2)
        return dict(pc=S.astype(np.float32), feat=feat.astype(np.float32), q=q.astype(np.float32),
                    qfeat=feat[qn].astype(np.float32), tgt=tgt.astype(np.float32), w=w.astype(np.float32))


def first(b):
    return b[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--init_from", required=True, help="the scene model")
    ap.add_argument("--target", default="sal_target.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_min", type=float, default=1e-6)
    ap.add_argument("--accum", type=int, default=4, help="samples per optimizer step")
    ap.add_argument("--num_queries", type=int, default=8192)
    ap.add_argument("--s_lo", type=float, default=10.0)
    ap.add_argument("--s_hi", type=float, default=120.0)
    ap.add_argument("--sigma_cm", type=float, default=1.0)
    ap.add_argument("--c0", type=float, default=6.0)
    ap.add_argument("--trans", type=float, default=0.05)
    ap.add_argument("--max_enc", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--save_every", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (0: full run)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    model, _, margs = load_model(a.init_from, dev)
    assert margs.get("feat_names", "").replace(".npy", "").split(",") == FEATS9 and margs.get("qfeat_dim") == 9
    model.train()
    rows = [l.split() for l in open(Path(a.data_root) / "train.txt") if l.strip()]
    ds = SparseDataset(rows, a, a.seed)
    dl = DataLoader(ds, batch_size=1, shuffle=True, num_workers=a.workers, collate_fn=first)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr_min)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    step = 0
    for ep in range(1, a.epochs + 1):
        ds.epoch = ep
        t0, run = time.time(), []
        opt.zero_grad(set_to_none=True)
        for k, b in enumerate(dl):
            T = lambda x: torch.from_numpy(x).to(dev)[None]
            logit = model(T(b["pc"]), T(b["q"]), feat=T(b["feat"]), qfeat=T(b["qfeat"]))
            w = T(b["w"])
            loss = (w * F.binary_cross_entropy_with_logits(logit, T(b["tgt"]), reduction="none")).sum() \
                / w.sum().clamp_min(1e-6)
            (loss / a.accum).backward()
            run.append(float(loss.detach()))
            if (k + 1) % a.accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if a.max_steps and step >= a.max_steps:
                    print(f"step {step} loss {np.mean(run):.6f}", flush=True)
                    return
        opt.step()
        opt.zero_grad(set_to_none=True)
        sch.step()
        print(f"epoch {ep} loss {np.mean(run):.4f} {time.time() - t0:.0f}s", flush=True)
        if ep % a.save_every == 0 or ep == a.epochs:
            torch.save(dict(model=model.state_dict(), epoch=ep, args=margs), out / f"detfield_sparse_ep{ep:03d}.pth")


if __name__ == "__main__":
    main()
