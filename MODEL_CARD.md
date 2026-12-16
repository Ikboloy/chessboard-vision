---
pipeline_tag: image-classification
library_name: pytorch
datasets:
- Francesco/chess-pieces-mjzgj
tags:
- chess
- computer-vision
- cnn
---

# Chessboard Vision · compact piece classifier

This PyTorch CNN predicts the color and type of **one tightly cropped, upright chess piece**. It has 10,328 trainable parameters. It does not detect pieces, reject empty squares, infer chess moves or recognize a whole board.

## Usage

Save the model files together. Install torch, pillow and numpy, and provide a crop named piece.jpg:

```python
from PIL import Image
from pieces import load_weights, names, net, tensor
import torch

load_weights("pieces.b64")
with torch.inference_mode():
    logits = net(tensor(Image.open("piece.jpg"))[None])
    print(names[logits.argmax().item()])
```

Weights are base64-encoded little-endian float32 values, not a pickle. Inputs are 24 × 32 RGB crops scaled to [-1, 1]. The 12 output classes are black then white, in bishop, king, knight, pawn, queen, rook order.

## Training and limitations

Training used 2,107 annotated crops from 202 photos. Augmentations included horizontal flipping, translation, rotation, contrast, brightness, perspective and synthetic occlusion. The test split excluded photos sharing a sorted list of piece IDs with training photos. This left just 8 photos with 107 labeled pieces. The same photos were reused during development. The model got 101/107 correct (94.39%, macro F1 0.9412); these correlated examples do not establish accuracy on unseen chess sets. Tight crops, camera angles and occlusions can change predictions.

[Source and reproduction](https://github.com/Ikboloy/chessboard-vision) · [Interactive comparison](https://ikboloy.github.io/chess/)
