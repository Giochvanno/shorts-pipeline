import sys

import cv2
import numpy as np

files = sys.argv[2:]
imgs = [cv2.imread(f) for f in files]
h = min(i.shape[0] for i in imgs)
row = np.hstack([cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)) for i in imgs])
for k, f in enumerate(files):
    cv2.putText(
        row,
        f.split("_")[-1][:-4],
        (10 + k * row.shape[1] // len(files), 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
    )
cv2.imwrite(sys.argv[1], row, [cv2.IMWRITE_JPEG_QUALITY, 88])
