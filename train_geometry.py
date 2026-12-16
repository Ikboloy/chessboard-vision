"""Fine-tune the lighting checkpoint with perspective and occlusion."""
import geometry
from lighting import augment
from itertools import product
import torch
from torch import nn
from pieces import dataset, net, load_weights, save_weights

offsets = list(product(range(-2,3), repeat=2))
torch.manual_seed(104)
load_weights('lighting.b64')
net.train()
X, y, _ = dataset('train.parquet', set(), offsets)
print('Training:', X.shape, flush=True)
opt = torch.optim.Adam(net.parameters(), lr=.00025)
loss_fn = nn.CrossEntropyLoss(weight=y.bincount().float().rsqrt())
for epoch in range(16):
    for ids in torch.randperm(len(y)).split(64):
        variants = torch.randint(len(offsets), (len(ids),))
        variants[torch.rand(len(ids)) < .25] = offsets.index((0,0))
        batch = X[ids, variants]
        flip = torch.rand(len(ids)) < .5
        batch[flip] = batch[flip].flip(3)
        loss = loss_fn(net(geometry.augment(augment(batch))), y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
save_weights("pieces.b64")
