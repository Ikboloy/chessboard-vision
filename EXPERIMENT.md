# Chess Piece Lab | Cross-style illustration experiment

The deployed photo classifier remains unchanged. This experiment adapts its frozen convolutional features to 2D artwork. It is not a retest of photo accuracy.

Source: https://github.com/lichess-org/lila/tree/master/public/piece (individual designs retain their own licenses; artwork is not bundled). Each of 12 designs provides 12 pieces, rendered tightly on two solid square colors. The first six styles fit the head, the last six are held out. SHA-256 hashes and both confusion matrices (true rows, predicted columns) are in bishop_results.json. No exact file or input duplicates across splits. Related artistic styles may still be similar.

| Held-out measure | Original photo head | Illustration head |
|---|---:|---:|
| Correct | 8/144 | 110/144 |
| Black bishop recall | 0/12 | 10/12 |
| False black bishop predictions | 4 | 1 |
| Other classes correct | 8/132 | 100/132 |

Both Dubrovny black bishops became black kings. The 12 black bishop views represent only six drawings. Black queens are also scarce in the previous photo benchmark. Do not combine those results with these. The change reflects supervised domain adaptation, not an isolated bishop intervention. No new camera images were tested.

## Reproduce on Linux

Use Python 3, NumPy, Pillow, librsvg2 and gdk-pixbuf. Keep pieces.b64 in the current directory. Obtain the artwork separately:

    git clone --depth 1 --filter=blob:none --sparse https://github.com/lichess-org/lila.git
    git -C lila sparse-checkout set public/piece
    python bishop_lab.py lila/public/piece

Compare regenerated hashes with the archived JSON before comparing scores. The script overwrites bishop_results.json and illustration_head.npz. Training centers the 288 CNN features on the training mean, normalizes each vector and fits a ridge head (penalty 0.1). The positive scalar normalization does not change inference argmax.

    from PIL import Image
    from bishop_lab import predict_icon
    print(predict_icon(Image.open("tight_opaque_crop.png")))

Use only for illustrations. For photos, use the original classifier.