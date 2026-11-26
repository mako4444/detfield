"""Train SC3K on our objects or crops with a fixed number of keypoints."""
import argparse, os, sys, time
import numpy as np
import torch

REPO = os.environ.get('SC3K_REPO',
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external', 'sc3k'))
sys.path.insert(0, REPO)


LISTS = {}

def rand_rot(rng):
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q.astype(np.float32)


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, data_root, split, n_points, seed=0):
        rows = [l.split() for l in
                open(os.path.join(data_root, LISTS.get(split, split + '.txt'))).read().splitlines() if l.strip()]
        self.items = []
        for syn, mid in rows:
            f = os.path.join(data_root, syn, mid, 'pc.npy')
            if os.path.isfile(f):
                self.items.append((f, '%s/%s' % (syn, mid)))
        self.n = n_points
        self.seed = seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, name = self.items[i]
        pc = np.load(f).astype(np.float32)
        rng = np.random.RandomState((self.seed * 1000003 + i) % (2 ** 31))
        sel = rng.choice(len(pc), self.n, replace=len(pc) < self.n)
        p = pc[sel]
        p = p - p.mean(0, keepdims=True)
        p = p / max(float(np.linalg.norm(p, axis=1).max()), 1e-9)
        R1, R2 = rand_rot(rng), rand_rot(rng)
        return (p @ R1.T).astype(np.float32), R1, (p @ R2.T).astype(np.float32), R2, name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_list', default='train.txt')
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--n_kp', type=int, default=32)
    ap.add_argument('--n_points', type=int, default=2048)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    LISTS['train'] = args.train_list
    args.data_root = os.path.abspath(args.data_root)
    args.out_dir = os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    os.chdir(REPO)

    from omegaconf import OmegaConf
    import network, utils as fb

    cfg = OmegaConf.load(os.path.join(REPO, 'config', 'config.yaml'))
    cfg.key_points = args.n_kp
    cfg.task = 'generic'
    cfg.split = 'train'
    cfg.batch_size = args.batch_size
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tr = PairDataset(args.data_root, 'train', args.n_points, 0)
    va = PairDataset(args.data_root, 'val', args.n_points, 1)
    trl = torch.utils.data.DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                                      num_workers=args.workers, drop_last=True)
    val = torch.utils.data.DataLoader(va, batch_size=args.batch_size, shuffle=False,
                                      num_workers=args.workers, drop_last=True)

    model = network.sc3k(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    class _NullWriter:
        def add_scalar(self, *a, **k): pass
    w = _NullWriter()

    best = 1e18
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot = n = 0
        for data in trl:
            kp1, kp2 = model(data)
            loss = fb.compute_loss(kp1, kp2, data, w, 0, cfg, split='train')
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(data[0]); n += len(data[0])
        tr_loss = tot / max(n, 1)

        model.eval(); tot = n = 0
        with torch.no_grad():
            for data in val:
                kp1, kp2 = model(data)
                loss = fb.compute_loss(kp1, kp2, data, w, 0, cfg, split='val')
                tot += float(loss) * len(data[0]); n += len(data[0])
        v_loss = tot / max(n, 1)
        with torch.no_grad():
            d = next(iter(val)); k = model(d)[0] if cfg.task == 'generic' else model(d)
            k0 = (k[0] if isinstance(k, tuple) else k)[0].cpu().numpy()
            spread = float(np.ptp(k0, axis=0).mean() / max(np.ptp(d[0][0].numpy(), axis=0).mean(), 1e-9))
        sys.stdout.flush()
        if v_loss < best:
            best = v_loss
            torch.save(model.state_dict(), os.path.join(args.out_dir, 'best.pth'))
            sys.stdout.flush()


if __name__ == '__main__':
    main()
