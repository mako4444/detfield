"""Per-point D3Feat detection scores."""
import argparse, os, sys, time
import numpy as np
import torch

REPO = os.environ.get('D3FEAT_REPO',
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external', 'd3feat'))
HERE = REPO
sys.path.insert(0, HERE)


def build_config(args):
    from easydict import EasyDict
    c = EasyDict()
    c.num_layers = args.num_layers
    c.first_features_dim = 128
    c.first_subsampling_dl = args.voxel
    c.in_features_dim = 1
    c.conv_radius = 2.5
    c.deform_radius = 5.0
    c.num_kernel_points = 15
    c.KP_extent = 2.0
    c.KP_influence = 'linear'
    c.aggregation_mode = 'sum'
    c.fixed_kernel_points = 'center'
    c.use_batch_norm = True
    c.batch_norm_momentum = 0.02
    c.deformable = False
    c.modulated = False
    c.final_feats_dim = 32
    c.in_points_dim = 3
    c.num_classes = 32
    c.deform_fitting_mode = 'point2point'
    c.deform_fitting_power = 1.0
    c.deform_lr_factor = 0.1
    c.repulse_extent = 1.2
    c.architecture = ['simple', 'resnetb']
    for _ in range(c.num_layers - 1):
        c.architecture += ['resnetb_strided', 'resnetb', 'resnetb']
    for _ in range(c.num_layers - 2):
        c.architecture += ['nearest_upsample', 'unary']
    c.architecture += ['nearest_upsample', 'last_unary']
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--lists', default='val.txt')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--voxel', type=float, default=0.02)
    ap.add_argument('--num_layers', type=int, default=5)
    ap.add_argument('--nb_limit', type=int, default=64)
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
    from models.architectures import KPFCNN
    from datasets.dataloader import collate_fn_descriptor

    cfg = build_config(args)
    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    cfg.device = dev
    model = KPFCNN(cfg).to(dev).eval()
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location='cpu')
        sd = sd.get('state_dict', sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
    nb_limits = [args.nb_limit] * cfg.num_layers

    rows = []
    for ln in args.lists.split(','):
        p = os.path.join(args.data_root, ln.strip())
        if os.path.isfile(p):
            rows += [l.split() for l in open(p).read().splitlines() if l.strip()]
    np.random.RandomState(args.seed).shuffle(rows)
    if args.limit:
        rows = rows[:args.limit]

    t0 = time.time()
    for i, (syn, mid) in enumerate(rows):
        od = os.path.join(args.out_dir, syn)
        of = os.path.join(od, mid + '.npy')
        if os.path.isfile(of):
            continue
        f = os.path.join(args.data_root, syn, mid, 'pc.npy')
        if not os.path.isfile(f):
            continue
        pc = np.load(f).astype(np.float32)

        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc.astype(np.float64)))
        ds = pcd.voxel_down_sample(args.voxel)
        sub = np.asarray(ds.points, dtype=np.float32)
        feat = np.ones((len(sub), 1), dtype=np.float32)

        dummy_corr = np.zeros((1, 2), dtype=np.int64)
        dummy_dist = np.zeros((1, 1), dtype=np.float32)
        batch = collate_fn_descriptor(
            [(sub, sub, feat, feat, dummy_corr, dummy_dist)], cfg, nb_limits)
        for k, v in batch.items():
            if isinstance(v, list):
                batch[k] = [x.to(dev) for x in v]
            else:
                batch[k] = v.to(dev)
        with torch.no_grad():
            _, scores = model(batch)
        s = scores.detach().cpu().numpy().reshape(-1)[:len(sub)].astype(np.float32)

        tree = o3d.geometry.KDTreeFlann(
            o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sub.astype(np.float64))))
        full = np.empty(len(pc), dtype=np.float32)
        for j, p in enumerate(pc.astype(np.float64)):
            full[j] = s[tree.search_knn_vector_3d(p, 1)[1][0]]

        os.makedirs(od, exist_ok=True)
        np.save(of, full)
        sys.stdout.flush()


if __name__ == '__main__':
    main()
