"""Train on rendered positions; export a tiny network for browser inference."""
import json
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageDraw, ImageFilter


def dataset(seed, count):
    rng = np.random.default_rng(seed)
    boards, labels = [], []
    for _ in range(count):
        mask = rng.choice(64, rng.integers(10, 33), replace=False)
        y = np.zeros(64)
        y[mask] = 1
        bg = np.where(np.indices((8, 8)).sum(0) % 2,
                      rng.integers(65, 145), rng.integers(165, 235))
        img = Image.fromarray(bg.astype('uint8')).resize((128, 128), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(img)
        tilt = rng.uniform(0, 19)
        for i in sorted(mask):
            x, z = int(i%8*16+8+rng.integers(-2,3)), int(i//8*16+8+rng.integers(-2,3))
            c = int(rng.choice([rng.integers(20,90), rng.integers(180,250)]))
            r = int(rng.integers(3,7))
            draw.ellipse((x-r,z-r,x+r,z+r), c, outline=c-20)
            h = int(tilt*rng.uniform(.5,1.6))
            draw.line((x,z,x+h//2,z-h),c,4)
            x, z = x+h//2, z-h
            draw.ellipse((x-3,z-3,x+3,z+3), min(255,c+8), outline=c-18)
        a = np.asarray(img.filter(ImageFilter.GaussianBlur(rng.uniform(.3,1.3))))
        boards.append(a + rng.normal(0, rng.uniform(1,8), a.shape))
        labels.extend(y)
    tiles = np.array(boards).reshape(-1,8,16,8,16).transpose(0,1,3,2,4).reshape(-1,16,16)
    blocks = tiles.reshape(-1,4,4,4,4).std((2,4)).reshape(-1,16)
    features = np.column_stack([tiles.std((1,2)), blocks])/32
    return torch.Tensor(features), torch.Tensor(labels)


torch.manual_seed(12)
torch.set_num_threads(1)
X, y = dataset(12, 240)
T, actual = dataset(13, 60)
net = nn.Sequential(nn.Linear(17,12), nn.ReLU(), nn.Linear(12,1))
opt = torch.optim.Adam(net.parameters(), lr=.01)
for epoch in range(20):
    for idx in torch.randperm(len(y)).split(256):
        loss = nn.functional.binary_cross_entropy_with_logits(net(X[idx]).flatten(), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()


def score(pred, truth):
    return float(((pred[truth==1]).float().mean() + (~pred[truth==0]).float().mean())/2)


threshold = max(range(1,100), key=lambda v: score(X[:,0]*32>v,y))
print('threshold', threshold, 'baseline', score(T[:,0]*32>threshold, actual),
      'MLP', score(net(T).flatten()>0, actual))
with open('weights.json','w') as f:
    json.dump([p.detach().tolist() for p in net.parameters()], f)
