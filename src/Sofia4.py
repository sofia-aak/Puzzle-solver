import cv2
import numpy as np

from pathlib import Path

import image
from image import Image


def esquinas(img: Image) -> Image:
    imgGris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgGris = cv2.blur(imgGris, (7, 7))

    corners = cv2.goodFeaturesToTrack(imgGris, 4, 0.1, 500)
    corners = np.intp(corners)

    # Dibujar los puntos
    for i in corners:
        x, y = i.ravel()
        cv2.circle(img, (x, y), 10, (0, 0, 255), -1)

    return img


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()

    image.process(esquinas, args.src, args.dst)
