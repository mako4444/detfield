"""Train D3Feat on our objects or crops in its self-augmentation mode (each cloud paired with a randomly moved copy of itself)."""
import argparse, os, sys, time
import numpy as np

REPO = os.environ.get('D3FEAT_REPO',
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external', 'd3feat'))
sys.path.insert(0, REPO)


LISTS = {}

def build_config(args):
    from easydict import EasyDict
    import torch
    c = EasyDict()
    c.num_layers = 5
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
    c.dist_type = 'euclidean'
    c.desc_loss = 'circle'
    c.pos_margin = 0.1
    c.neg_margin = 1.4
    c.m = 0.1
    c.log_scale = 10
    c.safe_radius = args.safe_radius
    c.det_loss = 'score'
    c.desc_loss_weight = 1.0
    c.det_loss_weight = 1.0
    c.optimizer_name = 'SGD'
    c.lr = args.lr
    c.momentum = 0.98
    c.weight_decay = 1e-6
    c.scheduler_gamma = 0.99
    c.scheduler_interval = 1
    c.grad_clip_norm = 100.0
    c.max_epoch = args.epochs
    c.training_max_iter = args.train_iter
    c.val_max_iter = args.val_iter
    c.snapshot_interval = args.epochs + 1
    c.verbose = True
    c.pretrain = args.pretrain
    c.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    c.save_dir = os.path.join(args.out_dir, 'models'); os.makedirs(c.save_dir, exist_ok=True)
    c.tboard_dir = os.path.join(args.out_dir, 'tboard'); os.makedirs(c.tboard_dir, exist_ok=True)
    c.num_node = args.num_node
    c.downsample = args.voxel
    c.self_augment = True
    c.augment_noise = args.augment_noise
    c.augment_axis = 3
    c.augment_rotation = 1.0
    c.augment_translation = args.augment_translation
    c.batch_size = 1
    c.num_workers = args.workers
    return c


def make_dataset_cls():
    import open3d as o3d
    import torch.utils.data as data
    from datasets.ThreeDMatch import ThreeDMatchDataset

    class OurDataset(ThreeDMatchDataset):
        def __init__(self, data_root, split, cfg):
            data.Dataset.__init__(self)
            self.split = split
            self.num_node = cfg.num_node
            self.downsample = cfg.downsample
            self.self_augment = True
            self.augment_noise = cfg.augment_noise
            self.augment_axis = cfg.augment_axis
            self.augment_rotation = cfg.augment_rotation
            self.augment_translation = cfg.augment_translation
            self.config = cfg
            rows = [l.split() for l in
                    open(os.path.join(data_root, LISTS.get(split, split + '.txt'))).read().splitlines() if l.strip()]
            self.points, self.ids_list = [], []
            for syn, mid in rows:
                f = os.path.join(data_root, syn, mid, 'pc.npy')
                if not os.path.isfile(f):
                    continue
                pc = np.load(f).astype(np.float32)
                pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc.astype(np.float64)))
                sub = np.asarray(pcd.voxel_down_sample(self.downsample).points, dtype=np.float32)
                self.points.append(sub)
                self.ids_list.append('%s/%s' % (syn, mid))
            self.src_to_tgt = {k: [k] for k in self.ids_list}

    return OurDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_list', default='train.txt')
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--voxel', type=float, default=0.02)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--num_node', type=int, default=128)
    ap.add_argument('--safe_radius', type=float, default=0.05)
    ap.add_argument('--augment_noise', type=float, default=0.002)
    ap.add_argument('--augment_translation', type=float, default=0.05)
    ap.add_argument('--train_iter', type=int, default=400)
    ap.add_argument('--val_iter', type=int, default=60)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--pretrain', default='')
    args = ap.parse_args()
    LISTS['train'] = args.train_list
    args.data_root = os.path.abspath(args.data_root)
    args.out_dir = os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    os.chdir(REPO)

    import torch
    import torch.optim as optim
    from models.architectures import KPFCNN
    from utils.loss import ContrastiveLoss, CircleLoss, DetLoss
    from datasets.dataloader import get_dataloader
    from trainer import Trainer

    cfg = build_config(args)
    cfg.model = KPFCNN(cfg)
    cfg.optimizer = optim.SGD(cfg.model.parameters(), lr=cfg.lr,
                              momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    cfg.scheduler = optim.lr_scheduler.ExponentialLR(cfg.optimizer, gamma=cfg.scheduler_gamma)

    DS = make_dataset_cls()
    train_set = DS(args.data_root, 'train', cfg)
    val_set = DS(args.data_root, 'val', cfg)
    cfg.train_loader, nb = get_dataloader(dataset=train_set, batch_size=cfg.batch_size,
                                          shuffle=True, num_workers=cfg.num_workers)
    cfg.val_loader, _ = get_dataloader(dataset=val_set, batch_size=cfg.batch_size,
                                       shuffle=False, num_workers=cfg.num_workers,
                                       neighborhood_limits=nb)

    cfg.evaluation_metric = {
        'desc_loss': CircleLoss(dist_type=cfg.dist_type, log_scale=cfg.log_scale,
                                safe_radius=cfg.safe_radius, pos_margin=cfg.pos_margin,
                                neg_margin=cfg.neg_margin),
        'det_loss': DetLoss(metric='euclidean'),
    }
    cfg.metric_weight = {'desc_loss': cfg.desc_loss_weight, 'det_loss': cfg.det_loss_weight}

    t0 = time.time()
    Trainer(cfg).train()


if __name__ == '__main__':
    main()
