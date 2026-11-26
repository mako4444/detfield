import torch


def chamfer_distance(x, y, **kwargs):
    """Squared-distance Chamfer loss with mean reductions, as pytorch3d.loss.chamfer_distance(x, y)[0]."""
    d = torch.cdist(x, y) ** 2
    return (d.min(dim=2).values.mean(dim=1) + d.min(dim=1).values.mean(dim=1)).mean(), None
