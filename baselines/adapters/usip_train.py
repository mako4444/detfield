"""Train the USIP detector on our objects or crops (self-supervised, as in the official trainer)."""
import argparse, os, sys, time
import numpy as np

REPO = os.environ.get('USIP_REPO',
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external', 'usip'))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'models', 'index_max_ext'))
sys.path.insert(0, os.path.join(REPO, 'models', 'ball_query_ext'))


def make_loader_cls():
    import numpy as np
    import torch.utils.data as data
    from data.modelnet_shrec_loader import ModelNet_Shrec_Loader, FarthestSampler

    class OurLoader(ModelNet_Shrec_Loader):
        def __init__(self, root, split, opt):
            data.Dataset.__init__(self)
            names = [l.strip() for l in
                     open(os.path.join(root, split + '.txt')).read().splitlines() if l.strip()]
            self.dataset = [(os.path.join(root, split, n + '.npy'), 0) for n in names]
            self.mode = 'train' if split == 'train' else 'test'
            self.opt = opt
            self.fathest_sampler = FarthestSampler()

        def __len__(self):
            return len(self.dataset)

        def get_instance_unaugmented_np(self, index):
            path, cid = self.dataset[index]
            d = np.load(path)                                  # Nx6
            sel = np.random.choice(d.shape[0], self.opt.input_pc_num,
                                   replace=d.shape[0] < self.opt.input_pc_num)
            pc_np, sn_np = d[sel, 0:3], d[sel, 3:6]
            node_np = self.fathest_sampler.sample(
                pc_np[np.random.choice(pc_np.shape[0],
                                       int(self.opt.input_pc_num / 4), replace=False)],
                self.opt.node_num)
            return pc_np, sn_np, node_np, cid

    return OurLoader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', required=True)
    ap.add_argument('--ckpt_dir', required=True)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--input_pc_num', type=int, default=5000)
    ap.add_argument('--node_num', type=int, default=512)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--lr_decay_every', type=int, default=40)
    args = ap.parse_args()
    args.ckpt_dir = os.path.abspath(args.ckpt_dir)
    args.dataset_root = os.path.abspath(args.dataset_root)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.chdir(REPO)

    import torch
    import modelnet.options_detector as od
    inst = od.Options()
    saved = sys.argv
    sys.argv = [saved[0], '--gpu_ids', '0']
    try:
        opt = inst.parse()
    finally:
        sys.argv = saved
    opt.batch_size = args.batch_size
    opt.input_pc_num = args.input_pc_num
    opt.node_num = args.node_num
    opt.lr = args.lr
    opt.nThreads = args.workers
    opt.checkpoints_dir = args.ckpt_dir
    opt.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    from models.keypoint_detector import ModelDetector
    Loader = make_loader_cls()
    trainset = Loader(args.dataset_root, 'train', opt)
    valset = Loader(args.dataset_root, 'val', opt)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=opt.batch_size, shuffle=True,
                                              num_workers=opt.nThreads, drop_last=True)
    valloader = torch.utils.data.DataLoader(valset, batch_size=opt.batch_size, shuffle=False,
                                            num_workers=opt.nThreads)

    model = ModelDetector(opt)
    best = 1e18
    t0 = time.time()
    for epoch in range(args.epochs):
        for data in trainloader:
            model.set_input(*data)
            model.optimize(epoch=epoch)

        tot, n = 0.0, 0
        for data in valloader:
            model.set_input(*data)
            model.test_model()
            b = data[0].size(0)
            tot += float(model.loss.detach()) * b; n += b
        vloss = tot / max(n, 1)
        s = model.src_sigmas
        sys.stdout.flush()

        if vloss < best:
            best = vloss
            model.save_network(model.detector, 'detector', 'best', opt.gpu_ids[0])
        if args.lr_decay_every > 0 and (epoch + 1) % args.lr_decay_every == 0:
            model.update_learning_rate(0.5)


if __name__ == '__main__':
    main()
