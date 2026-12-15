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

Inputs: whole-square and sixteen 4×4 block standard deviations divided by 32. These results measure synthetic classification only, excluding corner selection and camera effects. Tall pieces obscure other squares in the real sample. No real-world accuracy estimate or piece identity prediction. For future evaluation, group all photos of the same position in one split and independently verify labels.
