"""Write the training set of USIP: one N x 6 array (points and normals) per object."""
import argparse, os, sys
import numpy as np

REPO = os.environ.get('USIP_REPO',
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external', 'usip'))


LISTS = {}

def normalize(pc, mode):
    if mode == 'none':
        return pc
    c = (pc.min(0) + pc.max(0)) * 0.5
    q = pc - c
    r = float(np.linalg.norm(q, axis=1).max())
    return (q / max(r, 1e-9)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_list', default='train.txt')
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--out_root', required=True)
    ap.add_argument('--normalize', choices=['unit_sphere', 'none'], default='unit_sphere')
    ap.add_argument('--n_points', type=int, default=20000)
    ap.add_argument('--normal_knn', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    LISTS['train'] = args.train_list

    import open3d as o3d
    rng = np.random.RandomState(args.seed)
    os.makedirs(args.out_root, exist_ok=True)

    for split in ['train', 'val']:
        lst = os.path.join(args.data_root, LISTS.get(split, split + '.txt'))
        if not os.path.isfile(lst):
            continue
        rows = [l.split() for l in open(lst).read().splitlines() if l.strip()]
        out_lines = []
        for i, (syn, mid) in enumerate(rows):
            f = os.path.join(args.data_root, syn, mid, 'pc.npy')
            if not os.path.isfile(f):
                continue
            pc = np.load(f).astype(np.float32)
            if len(pc) > args.n_points:
                pc = pc[rng.choice(len(pc), args.n_points, replace=False)]
            pc = normalize(pc, args.normalize)
            pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc.astype(np.float64)))
            pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=args.normal_knn))
            sn = np.asarray(pcd.normals, dtype=np.float32)
            arr = np.concatenate([pc, sn], 1).astype(np.float32)   # Nx6

            od = os.path.join(args.out_root, split, syn)
            os.makedirs(od, exist_ok=True)
            of = os.path.join(od, mid + '.npy')
            np.save(of, arr)
            out_lines.append('%s/%s' % (syn, mid))
            if (i + 1) % 50 == 0:
                print('  %s %d/%d' % (split, i + 1, len(rows))); sys.stdout.flush()
        with open(os.path.join(args.out_root, LISTS.get(split, split + '.txt')), 'w') as fh:
            fh.write('\n'.join(out_lines) + '\n')


if __name__ == '__main__':
    main()
