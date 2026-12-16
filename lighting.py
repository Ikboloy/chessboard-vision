"""Rotate RGB crops in the image plane, then change exposure and contrast."""
import torch
from torch.nn import functional as F


def transform(x, degrees, brightness, contrast):
    n, _, h, w = x.shape
    angle = torch.as_tensor(degrees, device=x.device, dtype=x.dtype).expand(n).deg2rad()
    c, s = angle.cos(), angle.sin()
    z = torch.zeros_like(c)
    matrix = torch.stack([c, -s*h/w, z, s*w/h, c, z], dim=1).view(n, 2, 3)
    grid = F.affine_grid(matrix, x.shape, align_corners=False)
    rgb = (F.grid_sample(x, grid, padding_mode='reflection', align_corners=False)+1)/2
    mean = rgb.mean((2,3), keepdim=True)
    return ((rgb-mean)*contrast+mean).mul(brightness).clamp(0,1)*2-1


def augment(x):
    n = len(x)
    angle = torch.empty(n).uniform_(-12,12)
    brightness = torch.empty(n,1,1,1).uniform_(.65,1.35)
    contrast = torch.empty(n,1,1,1).uniform_(.65,1.35)
    changed = transform(x, angle, brightness, contrast)
    return torch.where(torch.rand(n,1,1,1)<.65, changed, x)
