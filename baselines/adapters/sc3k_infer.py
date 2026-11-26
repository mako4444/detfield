"""SC3K keypoints, each mapped to its nearest point with score 0; other points get -inf."""
import argparse, os, sys, time
import numpy as np
import torch

REPO = os.environ.get('SC3K_REPO',
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external', 'sc3k'))
sys.path.insert(0, REPO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--lists', default='val.txt')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--n_kp', type=int, default=32)
    ap.add_argument('--input_pc_num', type=int, default=2048)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    args.data_root = os.path.abspath(args.data_root)
    args.out_dir = os.path.abspath(args.out_dir)
    if args.ckpt:
        args.ckpt = os.path.abspath(args.ckpt)
    os.chdir(REPO)

    import open3d as o3d
    from omegaconf import OmegaConf
    from network import sc3k

    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    cfg = OmegaConf.create({'key_points': args.n_kp, 'task': 'canonical', 'split': 'test'})
    model = sc3k(cfg).to(dev).eval()
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location='cpu')
        model.load_state_dict(sd.get('state_dict', sd), strict=False)

    rows = []
    for ln in args.lists.split(','):
        p = os.path.join(args.data_root, ln.strip())
        if os.path.isfile(p):
            rows += [l.split() for l in open(p).read().splitlines() if l.strip()]
    np.random.RandomState(args.seed).shuffle(rows)
    if args.limit:
        rows = rows[:args.limit]

    rng = np.random.RandomState(args.seed)
    t0 = time.time()
    for i, (syn, mid) in enumerate(rows):
        od = os.path.join(args.out_dir, syn)
        of = os.path.join(od, mid + '.npy')
        if os.path.isfile(of):
            continue
        f = os.path.join(args.data_root, syn, mid, 'pc.npy')
        if not os.path.isfile(f):
            continue
        pc_full = np.load(f).astype(np.float32)
        sel = rng.choice(len(pc_full), min(args.input_pc_num, len(pc_full)), replace=False)
        pc = pc_full[sel]

        with torch.no_grad():
            kp = model([torch.from_numpy(pc).unsqueeze(0).to(dev)])
        kp = kp[0].detach().cpu().numpy()                     # n_kp x 3

        tree = o3d.geometry.KDTreeFlann(
            o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc_full.astype(np.float64))))
        score = np.full(len(pc_full), -np.inf, dtype=np.float32)
        for m in range(len(kp)):
            score[tree.search_knn_vector_3d(kp[m].astype(np.float64), 1)[1][0]] = 0.0

        os.makedirs(od, exist_ok=True)
        np.save(of, score)
        spread = float(np.ptp(kp, axis=0).mean() / max(np.ptp(pc_full, axis=0).mean(), 1e-9))
        sys.stdout.flush()


if __name__ == '__main__':
    main()
