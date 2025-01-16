import cv2
import math

from pathlib import Path

import image
from image import Image


def dist(punto1: tuple[int, int], punto2: tuple[int, int]) -> float:
    return math.sqrt(math.pow(punto1[0] - punto2[0], 2) + math.pow(punto1[1] - punto2[1], 2))


def corner(img: Image, c: tuple[int, int]) -> tuple[int, int]:
    min_pos = (0,0)
    min = math.inf
    for xi, x in enumerate(img):
        for yi, y in enumerate(x):
            if (y == 255):
                d = dist((xi, yi), c)
                if (d < min):
                    min = d
                    min_pos = (xi, yi)
    return min_pos


def corners(img: Image) -> Image:
    imgGris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for c in [(0, 0), (0, imgGris.shape[1]), (imgGris.shape[0], 0), imgGris.shape]:
        p = corner(imgGris, c)
        img = cv2.circle(img, (p[1], p[0]), radius=10, color=255, thickness=-1)

    return img


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()

    image.process(corners, args.src, args.dst)
