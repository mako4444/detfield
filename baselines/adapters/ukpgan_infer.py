"""Per-point UKPGAN saliency with the released universal weights."""
import argparse, os, sys, time
import numpy as np

REPO = os.environ.get('UKPGAN_TF_REPO',
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external', 'ukpgan_tf'))
HERE = REPO
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'sdv_src', 'build'))


def to_shapenet_frame(pc):
    mins, maxs = pc.min(0), pc.max(0)
    center = (mins + maxs) * 0.5
    diag = float(np.linalg.norm(maxs - mins))
    return (pc - center) / max(diag, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--lists', default='val.txt')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--ckpt', default=os.path.join(HERE, 'outputs/universal/tflogs/model'))
    ap.add_argument('--n_score', type=int, default=8192)
    ap.add_argument('--voxel', type=float, default=0.01)
    ap.add_argument('--sdv_radius', type=float, default=0.15)
    ap.add_argument('--max_points', type=int, default=0)
    ap.add_argument('--block', type=int, default=2048)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    import sdv
    import open3d as o3d
    from omegaconf import OmegaConf
    from tensorpack.predict import OfflinePredictor, PredictConfig
    from tensorpack.tfutils import SaverRestore
    from model import Model

    cfg = OmegaConf.load(os.path.join(HERE, 'config/config.yaml'))
    predictor = OfflinePredictor(config=PredictConfig(
        model=Model(cfg), input_names=['pc', 'pc_feature'],
        output_names=['encoder/z'], session_init=SaverRestore(args.ckpt)))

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
        pc_raw = np.load(f).astype(np.float32)
        pc_full = to_shapenet_frame(pc_raw).astype(np.float32)
        if args.max_points and len(pc_full) > args.max_points:
            keep = np.sort(rng.choice(len(pc_full), args.max_points, replace=False))
            pc = pc_full[keep]
        else:
            pc = pc_full

        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc.astype(np.float64)))
        _, trace, _ = pcd.voxel_down_sample_and_trace(
            args.voxel, pcd.get_min_bound(), pcd.get_max_bound(), False)
        idx = np.array([t[0] for t in trace if len(t) > 0], dtype=np.int64)
        idx = idx[idx >= 0]
        if len(idx) > args.n_score:
            idx = np.sort(rng.choice(idx, args.n_score, replace=False))
        if len(idx) < 16:
            idx = np.sort(rng.choice(len(pc), min(len(pc), 256), replace=False))

        feat = np.asarray(sdv.compute(pc, args.sdv_radius, 16, 1.75,
                                      idx.tolist())).astype(np.float32)
        sub = pc[idx]
        zs = []
        for s in range(0, len(sub), args.block):
            e = min(len(sub), s + args.block)
            zs.append(predictor(sub[s:e][None], feat[s:e][None])[0][0])
        z_sub = np.concatenate(zs).astype(np.float32)

        from scipy.spatial import cKDTree
        tr = cKDTree(sub)
        try:
            nn = tr.query(pc_full, k=1, workers=-1)[1]
        except TypeError:
            nn = tr.query(pc_full, k=1, n_jobs=-1)[1]
        z_full = z_sub[nn].astype(np.float32)

        if not os.path.isdir(od):
            os.makedirs(od)
        np.save(of, z_full)
        el = time.time() - t0
        sys.stdout.flush()


if __name__ == '__main__':
    main()
