# Chessboard Vision
Turn an oblique chessboard photograph into 64 row-major image crops using four manually marked corners and a planar homography.

![Input and rectified grid](preview.jpg)

## Run
In Google Colab choose **File → Upload notebook**, select `chessboard.ipynb`, then **Runtime → Run all**. The photo is embedded; CPU is sufficient. The notebook uses OpenCV if installed and otherwise uses NumPy and Pillow. Output: a 512 × 512 board, an overlay and 64 unmarked 64 × 64 tiles.

## Try another photo
Upload it in Colab's Files panel. Replace the photo assignment and enter four pixel coordinates on the **playing surface**, excluding the wooden frame: top left, top right, bottom right, bottom left. Coordinates refer to the image you load. Row 0 starts at the first corner; chess notation is not inferred.

## Scope
Sample: resized chess stereo image supplied for the experiment. The transform corrects the board plane only: tall pieces still obscure nearby squares. This prototype does not classify pieces or occupancy. Next experiment: label empty/occupied squares, keep both views of each position together, then compare a simple baseline with a trained classifier on separate positions. No accuracy claim yet.
