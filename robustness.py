"""Compare joint color/type accuracy and label changes at ±1 source pixel."""
from itertools import product
import pyarrow.parquet as pq
from PIL import Image
import torch
from pieces import dataset, load_weights, names, net, tensor

offsets = [(0,0)] + [p for p in product(range(-1,2), repeat=2) if p != (0,0)]
groups = {tuple(sorted(row['objects']['category'])) for row in
          pq.read_table('train.parquet', columns=['objects']).to_pylist()}
X,y,_ = dataset('test.parquet',groups,offsets)
photo = Image.open('sample.jpg')
rook = torch.stack([tensor(photo.crop((321+x,201+y,344+x,241+y))) for x,y in offsets])
with torch.no_grad():
    for path in ['baseline.b64','translated.b64','pieces.b64']:
        load_weights(path)
        labels = net(X.flatten(0,1)).argmax(1).reshape(len(y),len(offsets))
        correct = labels == y[:,None]
        print(path, 'center', correct[:,0].sum().item(), '/',len(y),
              'shifted', correct[:,1:].sum().item(),'/',correct[:,1:].numel(),
              'changes', (labels[:,1:] != labels[:,:1]).sum().item(),
              'all correct', correct.all(1).sum().item())
        scores = net(rook).softmax(1)
        print('sample rook correct', (scores.argmax(1)==5).sum().item(),'/ 9')
        for shift in [(0,0),(0,-1)]:
            row = scores[offsets.index(shift)]
            print(shift, names[row.argmax()], 'rook', round(row[5].item(),4))
