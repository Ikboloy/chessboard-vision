"""Projective sampling and random rectangular occlusion for normalized RGB."""
import torch
from torch.nn import functional as F


def augment(batch):
    n, _, h, w = batch.shape
    def random():
        return torch.rand(n, 1, 1, device=batch.device)

    y, x = torch.meshgrid(torch.linspace(-1,1,h,device=batch.device),
                          torch.linspace(-1,1,w,device=batch.device), indexing='ij')
    # Inverse homography in normalized coordinates. Denominator >= 0.74.
    warp = random() < .5
    scale = 1 + warp * ((random()-.5)*.26*x + (random()-.5)*.26*y)
    grid = torch.stack((x/scale, y/scale), dim=-1)
    out = F.grid_sample(batch, grid, padding_mode='reflection', align_corners=True)

    # Hide a patch, keeping the rest of the piece visible.
    width = .18 + .26*random()
    height = .18 + .26*random()
    cx = (2*random()-1)*(1-width)
    cy = (2*random()-1)*(1-height)
    mask = ((random()<.4) & ((x-cx).abs()<width) & ((y-cy).abs()<height))
    fill = torch.rand(n,3,1,1,device=batch.device)*2-1
    return torch.where(mask[:,None], fill, out)
