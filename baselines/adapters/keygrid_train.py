"""Train Key-Grid on our objects or crops with a fixed number of keypoints."""
import argparse, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '_shims'))
REPO = os.environ.get('KEYGRID_REPO',
                      os.path.join(os.path.dirname(os.path.dirname(HERE)), 'external', 'keygrid'))
sys.path.insert(0, REPO)


LISTS = {}

def load_clouds(data_root, split, n_points, seed=0):
    rows = [l.split() for l in
            open(os.path.join(data_root, LISTS.get(split, split + '.txt'))).read().splitlines() if l.strip()]
    rng = np.random.RandomState(seed)
    out = []
    for syn, mid in rows:
        f = os.path.join(data_root, syn, mid, 'pc.npy')
        if not os.path.isfile(f):
            continue
        pc = np.load(f).astype(np.float32)
        sel = rng.choice(len(pc), n_points, replace=len(pc) < n_points)
        p = pc[sel]
        p = p - p.mean(0, keepdims=True)
        p = p / max(float(np.linalg.norm(p, axis=1).max()), 1e-9)
        out.append(p.astype(np.float32))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_list', default='train.txt')
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--n_kp', type=int, default=32)
    ap.add_argument('--n_points', type=int, default=2048)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--keynumber', type=int, default=0)
    ap.add_argument('--chamfer', type=int, default=20)
    ap.add_argument('--lambda_init_points', type=float, default=1.0)
    ap.add_argument('--lambda_chamfer', type=float, default=1.0)
    args = ap.parse_args()
    LISTS['train'] = args.train_list
    args.data_root = os.path.abspath(args.data_root)
    args.out_dir = os.path.abspath(args.out_dir)
    if args.keynumber <= 0:
        args.keynumber = args.n_kp
    os.makedirs(args.out_dir, exist_ok=True)
    os.chdir(REPO)

    from merger.merger_net import Net
    from merger.composed_chamfer import loss_all

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    xtr = load_clouds(args.data_root, 'train', args.n_points, 0)
    xva = load_clouds(args.data_root, 'val', args.n_points, 1)

    net = Net(args.n_points, args.n_kp).to(dev)
    opt = torch.optim.Adadelta(net.parameters(), lr=args.lr, eps=1e-2)

    def run(x, epoch, train):
        net.train(train)
        order = np.random.permutation(len(x)) if train else np.arange(len(x))
        tot, nb = 0.0, 0
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for i in range(len(x) // args.batch):
                bx = torch.from_numpy(x[order[i*args.batch:(i+1)*args.batch]]).to(dev)
                if train:
                    opt.zero_grad()
                kp, rec = net(bx, 'True')
                d = loss_all(bx, kp, rec, epoch, args)
                loss = sum(d.values())
                if train:
                    loss.backward(); opt.step()
                tot += float(loss); nb += 1
        return tot / max(nb, 1)

    best = 1e18
    t0 = time.time()
    for ep in range(args.epochs):
        tr = run(xtr, ep, True)
        va = run(xva, ep, False)
        with torch.no_grad():
            net.eval()
            bx = torch.from_numpy(xva[:args.batch]).to(dev)
            kp, _ = net(bx, 'False')
            k0 = kp[0].cpu().numpy()
            spread = float(np.ptp(k0, 0).mean() / max(np.ptp(xva[0], 0).mean(), 1e-9))
            uniq = len(np.unique(np.round(k0, 5), axis=0))
        sys.stdout.flush()
        if va < best:
            best = va
            torch.save({'epoch': ep, 'model_state_dict': net.state_dict()},
                       os.path.join(args.out_dir, 'best.pt'))
            sys.stdout.flush()


if __name__ == '__main__':
    main()
