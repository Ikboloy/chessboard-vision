"""External illustration benchmark: python bishop_lab.py [directory with set/bB.svg etc.].
Requires numpy, pillow, librsvg2 and gdk-pixbuf on Linux. No PyTorch needed.
"""
import base64
import ctypes as ct
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

STYLES = "cburnett merida alpha pirouetti chessnut california cardinal maestro fresca staunty governor dubrovny".split()
LABELS = [c+p for c in "bw" for p in "BKNPQR"]
ROOT = Path(sys.argv[1] if len(sys.argv)>1 else "piece")
P = ct.c_void_p
I = ct.c_int
svg = ct.CDLL("librsvg-2.so.2")
pix = ct.CDLL("libgdk_pixbuf-2.0.so.0")
def call(lib, name, result, types, *args):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = result
    return fn(*args)

def render(data):
    handle = call(svg,"rsvg_handle_new_from_data",P,[ct.c_char_p,ct.c_size_t,P],data,len(data),None)
    if not handle:
        raise ValueError("Invalid SVG")
    buf = call(svg,"rsvg_handle_get_pixbuf",P,[P],handle)
    if not buf:
        raise ValueError("Render failed")
    try:
        w,h,stride,n = [call(pix,"gdk_pixbuf_get_"+k,I,[P],buf) for k in ("width","height","rowstride","n_channels")]
        if n != 4:
            raise ValueError("Expected RGBA")
        ptr = call(pix,"gdk_pixbuf_get_pixels",P,[P],buf)
        im = Image.frombytes("RGBA",(w,h),ct.string_at(ptr,stride*(h-1)+4*w),"raw","RGBA",stride)
        return im.crop(im.getbbox())
    finally:
        for obj in (buf,handle):
            call(svg,"g_object_unref",None,[P],obj)

def forward(a):
    weights = np.frombuffer(base64.b64decode(Path("pieces.b64").read_bytes()),"<f4")
    for k in (12,20,24):
        b,c,h,w = a.shape
        n = k*c*9
        x = np.lib.stride_tricks.sliding_window_view(np.pad(a,((0,0),(0,0),(1,1),(1,1))),(3,3),(2,3))
        a = np.einsum("bchwuv,kcuv->bkhw",x,weights[:n].reshape(k,c,3,3),optimize=True)+weights[n:n+k,None,None]
        a = a.clip(0).reshape(b,k,h//2,2,w//2,2).max((3,5))
        weights = weights[n+k:]
    features = a.reshape(b,-1)
    return features,features@weights[:-12].reshape(12,-1).T+weights[-12:]

def run():
    images, hashes = [], {}
    for style in STYLES:
        for label in LABELS:
            key = style+"/"+label+".svg"
            raw = (ROOT/key).read_bytes()
            hashes[key] = hashlib.sha256(raw).hexdigest()
            im = render(raw)
            for bg in ("#f0d9b5","#b58863"):
                canvas = Image.new("RGB",im.size,bg)
                canvas.paste(im,mask=im.getchannel("A"))
                images.append(np.asarray(canvas.resize((24,32),Image.Resampling.BILINEAR)))
    x = np.stack(images).transpose(0,3,1,2).astype("f")/127.5-1
    y = np.tile(np.repeat(np.arange(12),2),len(STYLES))
    split = 6*24
    if set(list(hashes.values())[:72]) & set(list(hashes.values())[72:]):
        raise ValueError("Duplicate source files")
    if {a.tobytes() for a in x[:split]} & {a.tobytes() for a in x[split:]}:
        raise ValueError("Duplicate rendered inputs")
    f,logits = forward(x)
    # Fit a separate ridge classifier on frozen features from six styles.
    f = f.astype(float)
    mean = f[:split].mean(0)
    f -= mean
    f /= np.linalg.norm(f,axis=1,keepdims=True).clip(1e-9)
    train = f[:split]
    head = train.T @ np.linalg.solve(train@train.T+0.1*np.eye(split),np.eye(12)[y[:split]])
    np.savez("illustration_head.npz",mean=mean,head=head)
    scores = f[split:]@head
    truth = y[split:]
    report = {}
    for name,p in [("original",logits[split:].argmax(1)),("adapted",scores.argmax(1))]:
        cm = np.zeros((12,12),int)
        np.add.at(cm,(truth,p),1)
        print(name,"correct",cm.trace(),"bishop",cm[0,0],"false bishops",cm[:,0].sum()-cm[0,0],"per class",cm.diagonal())
        report[name] = cm.tolist()
    for i,s in enumerate(STYLES[6:]):
        print(s, scores[24*i:24*i+2].argmax(1))
    Path("bishop_results.json").write_text(json.dumps(dict(labels=LABELS,train=STYLES[:6],test=STYLES[6:],matrices=report,sha256=hashes),indent=2)+"\n")

def predict_icon(crop):
    """PIL RGB tight crop on an opaque background; no photo support."""
    im = crop.convert("RGB").resize((24,32),Image.Resampling.BILINEAR)
    f,_ = forward(np.asarray(im,dtype="f").transpose(2,0,1)[None]/127.5-1)
    with np.load("illustration_head.npz") as params:
        centered = f - params["mean"]
        return LABELS[int((centered @ params["head"]).argmax())]

if __name__ == "__main__":
    run()
