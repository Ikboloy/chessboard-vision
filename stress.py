"""Paired stress test on held-out crops, independent PIL transforms."""
import torch
from PIL import Image, ImageEnhance
import pyarrow.parquet as pq
from pieces import dataset, tensor, net, load_weights


def variant(x, angle=0, brightness=1, contrast=1):
    img = Image.fromarray(((x+1)*127.5).round().byte().permute(1,2,0).numpy())
    if angle:
        img = img.rotate(angle, Image.Resampling.BILINEAR, fillcolor=(128,128,128))
    img = ImageEnhance.Contrast(img).enhance(contrast)
    return tensor(ImageEnhance.Brightness(img).enhance(brightness))


groups = {tuple(sorted(row['objects']['category'])) for row in
          pq.read_table('train.parquet', columns=['objects']).to_pylist()}
X,y,_ = dataset('test.parquet',groups)
cases = {
    'original': [()],
    'rotation': [(-10,), (10,)],
    'brightness': [(0,.7), (0,1.3)],
    'contrast': [(0,1,.7), (0,1,1.3)],
    'combined': [(a,b,c) for a in (-10,10) for b in (.7,1.3) for c in (.7,1.3)]
}
with torch.no_grad():
    for name, configs in cases.items():
        batch = torch.stack([variant(x,*args) for args in configs for x in X])
        target = y.repeat(len(configs))
        counts = []
        for file in ('translated.b64','pieces.b64'):
            load_weights(file)
            pred = torch.cat([net(chunk).argmax(1) for chunk in batch.split(128)])
            counts.append((pred==target).sum().item())
        print(name,len(target),counts)
