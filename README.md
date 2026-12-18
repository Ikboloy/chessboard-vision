# Chessboard Vision
Turn an oblique chessboard photograph into 64 row-major image crops using four manually marked corners and a planar homography.

![Input and rectified grid](preview.jpg)

## Run
In Google Colab choose **File → Upload notebook**, select `chessboard.ipynb`, then **Runtime → Run all**. The photo is embedded; CPU is sufficient. The notebook uses OpenCV if installed and otherwise uses NumPy and Pillow. Output: a 512 × 512 board, an overlay and 64 unmarked 64 × 64 tiles.

## Try another photo
Upload it in Colab's Files panel. Replace the photo assignment and enter four pixel coordinates on the **playing surface**, excluding the wooden frame: top left, top right, bottom right, bottom left. Coordinates refer to the image you load. Row 0 starts at the first corner; chess notation is not inferred.

## React occupancy editor
Run **npm ci** then **python -m http.server 8000 --bind 127.0.0.1** in the repository. Open http://127.0.0.1:8000. No Python ML packages needed for inference. The notebook above only handles geometry.

The embedded demo uses the supplied resized chess photo. For another image, choose a file and click the four playing corners clockwise starting at top left. The browser samples a 16×16 grayscale patch per square through the projective transform. A dot means occupied. Click to correct, then export JSON: image dimensions, corner coordinates and 64 row-major flags (1 occupied, 0 empty). Keep labels with their source photo. Images stay local.

## Reproduce the synthetic experiment
In a Python 3.12 virtual environment run **pip install -r requirements.txt** then **python train.py** to regenerate weights.json. CPU only. Training: 240 rendered boards (seed 12). Test: 60 separate boards (seed 13), 3,840 squares. Each has 10–32 randomly placed shapes with varied blur, contrast and tilt; these are not legal game simulations.

| Method | Balanced accuracy (mean of both class recalls) |
|---|---:|
| Whole-square standard deviation > 22, threshold fitted on training set | 80.50% |
| PyTorch MLP, 17 → 12 ReLU → 1 logit, 20 epochs | 85.08% |

Inputs: whole-square and sixteen 4×4 block standard deviations divided by 32. These results measure synthetic classification only, excluding corner selection and camera effects. Tall pieces obscure other squares in the real sample. These occupancy scores do not measure piece identity. For future evaluation, group all photos of the same position in one split and independently verify labels.

## Real-photo piece classification (original benchmark)
Run **npm ci**, **pip install -r requirements.txt**, then **python pieces.py serve** instead of the static server. Visit http://127.0.0.1:8000. After marking board corners (already set on sample), click the upper left and lower right of a tight box around ONE upright piece. Only the crop goes to the local Python process. The CNN always chooses one of 12 color/type combinations; it cannot detect empty boxes or locate pieces automatically. The grid and JSON export remain occupancy-only.

### Reproduction
Source: [Francesco/chess-pieces-mjzgj](https://huggingface.co/datasets/Francesco/chess-pieces-mjzgj), real photographs with annotated bounding boxes. Run **python fetch_photos.py** (pinned revision and SHA-256 checks), then **python pieces.py train** to reproduce the original model only. This replaces pieces.b64 (little-endian float32 parameters encoded as base64). The images are not bundled.

Train: 202 photos, 2,107 labeled crops, excluding one color-unspecified bishop. PyTorch CNN, RGB 24×32, random horizontal flips, weighted cross entropy, Adam, 22 epochs, seed 42. From 58 test photos, exclude any with the same sorted list of category IDs as a training photo. This conservative filter also drops distinct positions with identical material. Eight photos remain (four material groups); crops within each photo are correlated.

| Task on annotated boxes | Correct / 107 | Accuracy |
|---|---:|---:|
| Training majority class | 24 | 22.4% |
| Type and color | 99 | 92.5% |
| Type alone | 100 | 93.5% |
| Color alone | 106 | 99.1% |

These results are conditional on correct boxes and a small test set. They do not measure whole-board recognition. On sample.jpg, the exact box (321,201)–(344,241) predicts a black rook, but moving it up one pixel predicts a black knight. More camera angles and independent chess sets are needed to assess generalization.

## Translation robustness — previous model
Translation-only weights are archived in translated.b64. To reproduce, install requirements, run python fetch_photos.py, then:

    python train_translation.py
    python robustness.py

Starting from the archived baseline.b64, fine-tune for 12 epochs (seed 73, Adam 0.00045). For each training example choose a source-image crop offset uniformly in [-2,2]², with a 25% override to the original box. Resize after cropping; retain random horizontal flips. Only training images are used for updates.

Compare each original test box with its eight immediate neighbors (including diagonals). The same 107 pieces from 8 photos are reused, so 856 shifted crops are correlated, not independent samples. Correctness requires both color and type.

| Metric | Original | Augmented |
|---|---:|---:|
| Center correct | 99/107 | 100/107 |
| Shifted correct | 779/856 | 802/856 |
| Prediction changed vs center (lower is better) | 33/856 | 14/856 |
| Correct at all nine locations | 90/107 | 97/107 |

The separate wooden rook still scores 6/9 for both models. Its one-pixel upward shift remains an error. This is a small paired diagnostic, not a guarantee across chess sets.

## Previous model: rotation, brightness and contrast

Archived as lighting.b64. From the included translated.b64, run:

    python fetch_photos.py
    python augment.py
    python stress.py
    python robustness.py

For 12 more epochs (Adam 0.00025, seed 73), keep translations and flips. On 65% of examples in expectation, also rotate in-plane within ±12° with reflected edges, adjust contrast around the channel means and multiply brightness. Each factor is independently uniform from 0.65 to 1.35. These transforms do not simulate a different camera viewpoint.

Joint color and type correct on the same 107 held-out crops (8 photos). PIL evaluation uses gray corners, ±10° and factors 0.7 or 1.3. Combined tests cross all eight combinations.

| Condition | Translation only | Current |
|---|---:|---:|
| Original | 100/107 | 102/107 |
| Rotation | 193/214 | 196/214 |
| Brightness | 140/214 | 194/214 |
| Contrast | 200/214 | 202/214 |
| Combined | 479/856 | 708/856 |
| One-pixel offsets | 802/856 | 806/856 |

One-pixel label changes fell from 14 to 10 out of 856. The separate wooden rook remains correct at 6/9 positions and misclassified one pixel up. Variants are correlated, not additional independent photos. The comparison includes extra training epochs and does not isolate causal effects of each augmentation.

## Current model: perspective and partial occlusion

The local server loads the new pieces.b64. To reproduce from the included lighting.b64, install requirements and run:

    python fetch_photos.py
    python train_geometry.py
    python geometry_test.py
    python stress.py
    python robustness.py

The three comparisons now print lighting.b64 followed by pieces.b64. Earlier tables are historical. Training uses 16 additional epochs (seed 104, Adam 0.00025) on 2,107 training boxes. It retains translation, mirror and lighting transforms. Independently apply a centered inverse homography with probability 0.5 (projective coefficients uniform ±0.13, reflected borders) and a random solid-color rectangle with probability 0.4 (18–44% of each dimension).

Paired evaluation uses the same 107 pieces from eight held-out photos. PIL applies four axial homographies (±0.12, gray borders), four fixed 8×10-pixel masks on 24×32 crops, and all 16 pairings. Counts require both color and type correct.

| Condition | Previous | Current |
|---|---:|---:|
| Perspective | 383/428 | 390/428 |
| Occlusion | 301/428 | 339/428 |
| Both | 1084/1712 | 1244/1712 |
| Unmodified | 102/107 | 101/107 |
| Brightness alone | 194/214 | 191/214 |
| Rotation + brightness + contrast | 708/856 | 747/856 |
| One-pixel offsets | 806/856 | 803/856 |

Offset label changes fell from 10 to 5. The separate wooden rook improved from 6/9 to 8/9, including the one-pixel upward shift. Clean and brightness-only accuracy declined slightly. These correlated synthetic variants do not measure new camera viewpoints or real overlapping pieces. Extra training epochs also affect the comparison.

## Transfer learning comparison

Run with Python 3.12 on CPU from the repository root:

    pip install -r requirements-transfer.txt
    python fetch_photos.py
    python transfer.py

Torchvision downloads ImageNet-1K V1 weights on first use. Both frozen encoders replace their original classifiers with L2 normalization and a new 12-class linear head. Train only the head on 2,107 crops for 35 epochs (AdamW, lr 0.02, batch 128, inverse square-root frequency weights, seed 42). No test-driven checkpoint selection. The deployed CNN retains its previous augmentation training. This compares pipelines, not architectures under identical training.

All models receive the same 24×32 crops from 8 test photos (107 annotated pieces). The encoders upsample to 128×128 and apply ImageNet normalization internally; resizing cannot restore detail. Joint accuracy requires correct type and color. Macro F1 weights all 12 classes equally. Timings are median single-crop CPU forward passes, 2 PyTorch threads, 10 warm-ups then 100 runs, excluding file decoding and crop creation. Hardware and load affect timings.

| Model | Correct | Accuracy | Macro F1 | Parameters | CPU ms |
|---|---:|---:|---:|---:|---:|
| Current CNN | 101/107 | 94.39% | 0.9412 | 10,328 | 0.1913 |
| ResNet18 | 104/107 | 97.20% | 0.9554 | 11,182,668 | 9.4234 |
| MobileNetV3-Small | 102/107 | 95.33% | 0.9285 | 933,932 | 3.3582 |

[Recorded confusion matrices](transfer_results.json) use true labels by row and predictions by column. ResNet18 gained three correct pieces at about 49× the latency. The app keeps the small CNN. The test set is small, correlated and reused across experiments; verify on new chess sets before choosing a deployment model. This experiment does not measure detection or whole-board accuracy.

### Check the recorded results without retraining

Run `python audit_transfer.py` with Python 3 from the repository root. No packages or downloads are required. The [audit](audit_transfer.py) checks class supports, correct counts and macro F1 against the saved matrices and prints per-class recall and F1. It cannot verify photo identities or CPU timings.

On black bishops the CNN scored 12/16 versus 15/16 for each transfer model. On white queens it scored 4/4 versus 3/4 for ResNet18 and 2/4 for MobileNetV3-Small. Only one black queen was tested. Read the counts alongside percentages.
