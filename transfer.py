"""Frozen ImageNet encoders vs the deployed CNN on identical piece crops."""
import json
import statistics
import time
from pathlib import Path
import torch
from torch import nn
from torchvision import models, transforms
from pieces import dataset, load_weights, net, names


def transfer(encoder, x, y):
    encoder.eval().requires_grad_(False)
    features = torch.cat([encoder(batch) for batch in x.split(32)])
    scale = nn.functional.normalize(features)
    torch.manual_seed(42)
    head = nn.Linear(features.size(1), 12)
    opt = torch.optim.AdamW(head.parameters(), lr=.02)
    loss = nn.CrossEntropyLoss(weight=y.bincount().float().rsqrt())
    for _ in range(35):
        for idx in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            loss(head(scale[idx]), y[idx]).backward()
            opt.step()
    return nn.Sequential(encoder, Normalize(), head).eval()


class Normalize(nn.Module):
    def forward(self, x):
        return nn.functional.normalize(x)


@torch.inference_mode()
def evaluate(model, x, y):
    pred = torch.cat([model(b) for b in x.split(32)]).argmax(1)
    matrix = (y*12+pred).bincount(minlength=144).reshape(12,12)
    f1 = 2*matrix.diag()/(matrix.sum(0)+matrix.sum(1)).clamp_min(1)
    item = x[:1]
    for _ in range(10):
        model(item)
    times = []
    for _ in range(100):
        start = time.perf_counter_ns()
        model(item)
        times.append((time.perf_counter_ns()-start)/1e6)
    return dict(correct=int((pred==y).sum()), macro_f1=round(f1.mean().item(),4),
                parameters=sum(p.numel() for p in model.parameters()),
                median_ms=round(statistics.median(times),4), confusion=matrix.tolist())


def main():
    X,y,groups = dataset('train.parquet',set())
    T,t,test_groups = dataset('test.parquet',groups)
    assert not groups.intersection(test_groups) and len(y)==2107 and len(t)==107
    load_weights('pieces.b64')
    results = {}
    for name in ('CNN','ResNet18','MobileNetV3-Small'):
        model = net
        if name != 'CNN':
            if name == 'ResNet18':
                base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
                base.fc = nn.Identity()
            else:
                base = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
                base.classifier = nn.Identity()
            # ImageNet mean and standard deviation expressed in the input range [-1,1].
            encoder = nn.Sequential(nn.Upsample(size=(128,128), mode='bilinear',align_corners=False),
                                    transforms.Normalize([-.03,-.088,-.188],[.458,.448,.45]),base)
            model = transfer(encoder,X,y)
        results[name] = evaluate(model,T,t)
        print(name,{k:v for k,v in results[name].items() if k!='confusion'},flush=True)
    Path('transfer_results.json').write_text(json.dumps(dict(classes=names,train=len(y),test=len(t),
                                                        models=results),indent=2)+'\n')


if __name__ == '__main__':
    main()
