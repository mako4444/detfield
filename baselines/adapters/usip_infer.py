"""Per-point scores from USIP: each keypoint gives -sigma to its nearest point; other points get -inf."""
import argparse, os, sys, time
import numpy as np
import torch

REPO = os.environ.get('USIP_REPO',
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external', 'usip'))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'models', 'index_max_ext'))
sys.path.insert(0, os.path.join(REPO, 'models', 'ball_query_ext'))


def build_opt(args, dev):
    import modelnet.options_detector as od
    inst = od.Options()
    saved = sys.argv
    sys.argv = [saved[0], '--gpu_ids', '0' if dev.type == 'cuda' else '-1']
    try:
        o = inst.parse()
    finally:
        sys.argv = saved
    o.batch_size = 1
    o.input_pc_num = args.input_pc_num
    o.node_num = args.node_num
    o.device = dev
    return o


def fps(pts, k, seed=0):
    n = len(pts)
    if k >= n:
        return np.arange(n)
    idx = [int(np.random.RandomState(seed).randint(n))]
    d = ((pts - pts[idx[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        j = int(np.argmax(d)); idx.append(j)
        d = np.minimum(d, ((pts - pts[j]) ** 2).sum(1))
    return np.array(idx, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--lists', default='val.txt')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--input_pc_num', type=int, default=5000)
    ap.add_argument('--node_num', type=int, default=512)
    ap.add_argument('--normal_knn', type=int, default=16)
    ap.add_argument('--normalize', choices=['unit_sphere', 'none'], default='unit_sphere')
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
    from models.keypoint_detector import ModelDetector

    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    opt = build_opt(args, dev)
    model = ModelDetector(opt)
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location='cpu')
        model.detector.load_state_dict(sd.get('state_dict', sd), strict=False)


    rowlist = []
    for ln in args.lists.split(','):
        p = os.path.join(args.data_root, ln.strip())
        if os.path.isfile(p):
            rowlist += [l.split() for l in open(p).read().splitlines() if l.strip()]
    np.random.RandomState(args.seed).shuffle(rowlist)
    if args.limit:
        rowlist = rowlist[:args.limit]

    rng = np.random.RandomState(args.seed)
    t0 = time.time()
    for i, (syn, mid) in enumerate(rowlist):
        od_ = os.path.join(args.out_dir, syn)
        of = os.path.join(od_, mid + '.npy')
        if os.path.isfile(of):
            continue
        f = os.path.join(args.data_root, syn, mid, 'pc.npy')
        if not os.path.isfile(f):
            continue
        pc_raw = np.load(f).astype(np.float32)
        if args.normalize == 'unit_sphere':
            c = (pc_raw.min(0) + pc_raw.max(0)) * 0.5
            q = pc_raw - c
            pc_full = (q / max(float(np.linalg.norm(q, axis=1).max()), 1e-9)).astype(np.float32)
        else:
            pc_full = pc_raw
        sel = rng.choice(len(pc_full), min(args.input_pc_num, len(pc_full)), replace=False)
        pc = pc_full[sel]

        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc.astype(np.float64)))
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=args.normal_knn))
        sn = np.asarray(pcd.normals, dtype=np.float32)

        pc_t = torch.from_numpy(pc.T).unsqueeze(0).to(dev)        # 1x3xN
        sn_t = torch.from_numpy(sn.T).unsqueeze(0).to(dev)        # 1x3xN
        cand = pc[rng.choice(len(pc), max(args.node_num, len(pc) // 4), replace=False)]
        node_np = cand[fps(cand, args.node_num, args.seed)]
        node_t = torch.from_numpy(node_np.T.astype(np.float32)).unsqueeze(0).to(dev)

        kps, sig = model.run_model(pc_t, sn_t, node_t)
        kps = kps[0].permute(1, 0).detach().cpu().numpy()         # Mx3
        sig = sig[0].detach().cpu().numpy().reshape(-1)           # M

        tree = o3d.geometry.KDTreeFlann(
            o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc_full.astype(np.float64))))
        score = np.full(len(pc_full), -np.inf, dtype=np.float32)
        for m in range(len(kps)):
            j = tree.search_knn_vector_3d(kps[m].astype(np.float64), 1)[1][0]
            score[j] = max(score[j], -float(sig[m]))

        os.makedirs(od_, exist_ok=True)
        np.save(of, score)
        n_cand = int(np.isfinite(score).sum())
        sys.stdout.flush()


if __name__ == '__main__':
    main()
