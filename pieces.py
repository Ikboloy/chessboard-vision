"""Train: python pieces.py train. Serve: python pieces.py serve."""
import base64
import io
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn

names = [color+' '+piece for color in ('black','white')
         for piece in ('bishop','king','knight','pawn','queen','rook')]
torch.manual_seed(42)
torch.set_num_threads(2)
net = nn.Sequential(
    nn.Conv2d(3, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(12, 20, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(20, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(24*4*3, 12))


def tensor(photo):
    rgb = photo.convert('RGB').resize((24,32), Image.Resampling.BILINEAR)
    return torch.tensor(np.array(rgb)).permute(2,0,1).float()/127.5-1


def dataset(path, exclude, offsets=None):
    import pyarrow.parquet as pq
    xs, ys, groups = [], [], set()
    for row in pq.read_table(path).to_pylist():
        objs = row['objects']
        group = tuple(sorted(objs['category']))
        if group in exclude:
            continue
        groups.add(group)
        img = Image.open(io.BytesIO(row['image']['bytes']))
        for (x,y,w,h), label in zip(objs['bbox'],objs['category']):
            if 2 <= label <= 13:
                if offsets is None:
                    xs.append(tensor(img.crop((x,y,x+w,y+h))))
                else:
                    # Translate the box before resizing: use real neighboring pixels.
                    xs.append(torch.stack([
                        tensor(img.crop((x+dx,y+dy,x+w+dx,y+h+dy)))
                        for dx,dy in offsets]))
                ys.append(label-2)
    return torch.stack(xs), torch.tensor(ys), groups


def train():
    X,y,groups = dataset('train.parquet',set())
    T,t,test_groups = dataset('test.parquet',groups)
    print(len(groups),len(test_groups),len(X),len(T),t.bincount(minlength=12),flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    criterion = nn.CrossEntropyLoss(weight=y.bincount().float().rsqrt())
    for epoch in range(22):
        for ids in torch.randperm(len(y)).split(64):
            batch = X[ids].clone()
            flip = torch.rand(len(ids)) < .5
            batch[flip] = batch[flip].flip(3)
            loss = criterion(net(batch),y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    save_weights()
    with torch.no_grad():
        pred = net.eval()(T).argmax(1)
        print('joint, type, color, majority',*[int(m.sum()) for m in
              (pred==t,pred%6==t%6,pred//6==t//6,t==y.mode().values)])
        print('per class correct', t[pred==t].bincount(minlength=12))


def save_weights(path='pieces.b64'):
    data = torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy()
    Path(path).write_text(base64.b64encode(data.astype('<f4').tobytes()).decode())


def load_weights(path):
    data = np.frombuffer(base64.b64decode(Path(path).read_bytes()),dtype='<f4')
    torch.nn.utils.vector_to_parameters(torch.tensor(data),net.parameters())
    net.eval()


def serve():
    from http.server import SimpleHTTPRequestHandler, HTTPServer
    load_weights('pieces.b64')

    class Handler(SimpleHTTPRequestHandler):
        @torch.no_grad()
        def do_POST(self):
            if self.path != '/piece' or self.headers.get('Content-Type') != 'image/png':
                return self.send_error(400)
            try:
                n = int(self.headers.get('Content-Length',0))
                if not 0 < n <= 4000000:
                    return self.send_error(413)
                img = Image.open(io.BytesIO(self.rfile.read(n)),formats=['PNG'])
                if img.width*img.height > 4000000:
                    return self.send_error(413)
                result = names[net(tensor(img)[None]).argmax().item()].encode()
            except (ValueError,OSError,Image.DecompressionBombError):
                return self.send_error(400)
            self.send_response(200)
            self.send_header('Content-Type','text/plain')
            self.end_headers()
            self.wfile.write(result)

    HTTPServer(('127.0.0.1',8000), Handler).serve_forever()


if __name__ == '__main__':
    if sys.argv[1:] == ['train']:
        train()
    elif sys.argv[1:] == ['serve']:
        serve()
    else:
        sys.exit('Use train or serve')
