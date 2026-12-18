"""Exploratory real-photo pilot: Black bishop vs black pawn. Run python photo_bishop.py from repo root.
Linux: numpy, pillow, librsvg2 and gdk-pixbuf. Credit: Elucidation/ChessboardDetect.
Source: https://github.com/Elucidation/ChessboardDetect (see pinned URL below).
Manual labels inferred from appearance and board position; small and occluded
pieces are uncertain. No full-board detection. Original training overlap unknown.
Each fold holds one entire photo out of centroid fitting. Four photos were
used for method selection, so these are development results, not a blind test.

Method                       bishops found /7   false bishops /24   correct /31
Original CNN (12 labels)            2                  2                 5
Original CNN (bB vs bP)             6                 18                12
Centroids                           5                  3                26
Balanced ridge                      3                  7                20
Mirror-averaged centroids           6                  3                27

This script reproduces both baselines and the final candidate. Predictions
are in BOXES order. The saved experimental head uses all photos after scoring.
Use predict(PIL_crop) only for known black bishop/pawn candidates.
Keep the deployed 12-class CNN unchanged.
"""
from pathlib import Path
from urllib.request import urlopen
import json
import hashlib
import numpy as np
from PIL import Image
from bishop_lab import forward, LABELS

URL = "https://raw.githubusercontent.com/Elucidation/ChessboardDetect/87fe5c6d9529ac3b5c5e369c1ba64958cdf81d07/"
# xyxy boxes by photo: bishops first, then pawns
BOXES = {"2":[[[500,232,515,259]],[[370,223,381,242],[402,222,413,241],[463,230,474,249],[511,252,523,273],[418,227,430,247]]],"3":[[[151,74,166,102],[208,92,222,121]],[[92,95,105,115],[123,89,135,108],[142,95,154,115],[162,101,174,122],[222,123,233,144],[241,131,253,151]]],"7":[[[186,175,199,199],[211,145,224,169]],[[185,207,198,227],[195,195,207,214],[204,185,216,204],[212,174,224,193],[221,164,233,183],[229,152,240,171],[243,133,254,151]]],"9":[[[130,198,158,244],[234,197,260,244]],[[71,174,94,208],[105,173,128,206],[142,173,159,205],[175,173,191,204],[240,173,256,204],[303,172,323,204]]]}

def encode(images):
    x = np.stack([np.asarray(im.convert("RGB").resize((24,32), Image.Resampling.BILINEAR))
                  for im in images]).transpose(0,3,1,2).astype("f") / 127.5 - 1
    if len({a.tobytes() for a in x}) != len(x):
        raise ValueError("Duplicate inputs")
    f, logits = forward(x)
    mirror,_ = forward(x[:,:,:,::-1])
    return (f.astype(float)+mirror)/2, logits

def fit(f,y):
    return np.stack([f[y==k].mean(0) for k in (0,3)])

def classify(f, centers):
    return 3*((f[:,None]-centers)**2).sum(2).argmin(1)

def predict(crop):
    f,_ = encode([crop])
    return LABELS[classify(f,np.load("photo_head.npy"))[0]]

def run():
    images, groups, labels, hashes = [], [], [], {}
    for photo, sets in BOXES.items():
        path = Path(photo+".jpg")
        if not path.exists():
            with urlopen(URL+path.name,timeout=30) as response:
                path.write_bytes(response.read())
        hashes[photo] = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as im:
            for label, boxes in zip((0,3),sets):
                for box in boxes:
                    images.append(im.crop(box))
                    groups.append(photo)
                    labels.append(label)
    if hashes != {"2":"90ebcf9779ccd58403b19febd01b021de00aabb2cccfb8b96a9d08332f4fabf2","3":"343eab4924617b7a55cac55bcbe304956e60d1763db42ec0b491451153db9f61","7":"3c968ad73e5b42bc0a9b7e4c534a1f36aeabb54b157d14d6c2201270f1b1e8d9","9":"536110c154147eda80e583f4561fa3f780dfccdeba6ceee95ee43d63bbde7bda"}:
        raise ValueError("Unexpected photo content")
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Duplicate photos")
    f, logits = encode(images)
    g,y = np.array(groups),np.array(labels)
    out = np.empty_like(y)
    for photo in BOXES:
        test = g==photo
        out[test] = classify(f[test],fit(f[~test],y[~test]))
    result = {"sha256":hashes,"photo":groups,"truth":[LABELS[i] for i in y]}
    for name,p in [("cnn12",logits.argmax(1)),("cnn_pair",3*logits[:,[0,3]].argmax(1)),("centroids",out)]:
        result[name] = [LABELS[i] for i in p]
        print(name,"TP FP correct",sum((p==0)&(y==0)),sum((p==0)&(y==3)),sum(p==y))
    Path("photo_predictions.json").write_text(json.dumps(result,indent=2))
    np.save("photo_head.npy",fit(f,y))

if __name__=="__main__":
    run()
