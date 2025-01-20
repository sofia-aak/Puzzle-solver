import cv2
import math

from pathlib import Path

import image
from image import Image

from enum import Enum, auto
from collections import namedtuple

Position = namedtuple("Position", ["row", "column"])
Range = namedtuple("Range", ["start", "end"])


class Corner(Enum):
    TOP_LEFT = auto()
    TOP_RIGHT = auto()
    BOTTOM_LEFT = auto()
    BOTTOM_RIGHT = auto()


def dist(punto1: Position, punto2: Position) -> float:
    return math.sqrt(
        math.pow(punto1[0] - punto2[0], 2) + math.pow(punto1[1] - punto2[1], 2)
    )


def corner(img: Image, corner: Corner) -> tuple[int, int]:
    middle = (img.shape[0] // 2, img.shape[1] // 2)
    match corner:
        case Corner.TOP_LEFT:
            row_range = Range(0, middle[0])
            column_range = Range(0, middle[1])
            c = Position(0, 0)
        case Corner.TOP_RIGHT:
            row_range = Range(middle[0], img.shape[0])
            column_range = Range(0, middle[1])
            c = Position(img.shape[0], 0)
        case Corner.BOTTOM_LEFT:
            row_range = Range(0, middle[0])
            column_range = Range(middle[1], img.shape[1])
            c = Position(0, img.shape[1])
        case Corner.BOTTOM_RIGHT:
            row_range = Range(middle[0], img.shape[0])
            column_range = Range(middle[1], img.shape[1])
            c = Position(img.shape[0], img.shape[1])

    positions = (
        (row, column)
        for column in range(column_range.start, column_range.end)
        for row in range(row_range.start, row_range.end)
        if img[column][row] == 255
    )
    return min(positions, key=lambda p: dist(p, c))


def corners(img: Image) -> Image:
    imgGris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for c in Corner:
        p = corner(imgGris, c)
        img = cv2.circle(img, p, radius=10, color=255, thickness=-1)

    return img


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()

    image.process(corners, args.src, args.dst)
