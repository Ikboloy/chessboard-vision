"""Paired PIL homographies and fixed occlusions, without training randomness."""
from itertools import product
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
from pieces import load_weights, net, dataset, tensor


def variant(x, tilt, patch):
    rgb = ((x+1)*127.5).round().byte().permute(1,2,0).numpy()
    if tilt:
        # Express a centered projective warp in PIL pixel coordinates.
        center = np.array([[12,0,12],[0,16,16],[0,0,1]])
        H = center @ np.array([[1,0,0],[0,1,0],[*tilt,1]]) @ np.linalg.inv(center)
        H /= H[2,2]
        image = Image.fromarray(rgb).transform((24,32),Image.Transform.PERSPECTIVE,
            H.flatten()[:8], Image.Resampling.BILINEAR, fillcolor=(128,128,128))
        rgb = np.array(image)
    if patch:
        col, row, gray = patch
        rgb[row:row+10,col:col+8] = gray
    return tensor(Image.fromarray(rgb))


groups = {tuple(sorted(r['objects']['category'])) for r in
          pq.read_table('train.parquet', columns=['objects']).to_pylist()}
X, y, _ = dataset('test.parquet', groups)
tilts = [(.12,0),(-.12,0),(0,.12),(0,-.12)]
patches = [(8,3,40),(8,12,210),(3,18,40),(13,18,210)]
with torch.no_grad():
    for name, variants in [('perspective',product(tilts,[None])),
                           ('occlusion',product([None],patches)),
                           ('both',product(tilts,patches))]:
        items = list(variants)
        data = torch.stack([variant(x,t,p) for t,p in items for x in X])
        target = y.repeat(len(items))
        counts = []
        for path in ('lighting.b64','pieces.b64'):
            load_weights(path)
            pred = torch.cat([net(b).argmax(1) for b in data.split(128)])
            counts.append((pred==target).sum().item())
        print(name,len(target),counts)
