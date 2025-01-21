import cv2
import numpy as np

from pathlib import Path

import image
from image import Image

import vector

import itertools


def partition(corners, img_size):
    rows, columns = img_size
    center_row = rows // 2
    center_column = columns // 2

    # tl, tr, br, bl
    result = ([], [], [], [])

    corners = (c.ravel() for c in corners)
    for c in corners:
        if c[1] <= center_column:
            if c[0] <= center_row:
                result[0].append(c)
            else:
                result[1].append(c)
        else:
            if c[0] <= center_row:
                result[3].append(c)
            else:
                result[2].append(c)

    return result


def get_angles(edges):
    edges = [vector.Point(*e) for e in edges]
    angle_points = (
        (edges[i], edges[i - 1], edges[i + 1]) for i in range(-1, len(edges) - 1)
    )
    angle_vectors = (
        (vector.from_points(c, p1), vector.from_points(c, p2))
        for c, p1, p2 in angle_points
    )
    angles = itertools.starmap(vector.angle_between, angle_vectors)
    return angles


def esquinas(img: Image) -> Image:
    imgGris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgGris = cv2.blur(imgGris, (15, 15))

    corners = cv2.goodFeaturesToTrack(imgGris, 40, 0.1, 100)
    corners = np.intp(corners)
    corners = partition(corners, img.shape[:2])

    possible_edges = map(np.array, itertools.product(*corners))
    possible_edges = (
        edges
        for edges in possible_edges
        if all((a > 70 and a < 110 for a in get_angles(edges)))
    )
    edges = max(possible_edges, key=cv2.contourArea)
    return edges


def ver_esquinas(img: Image) -> Image:
    edges = esquinas(img)

    cv2.circle(img, edges[0], 5, (0, 0, 255), -1)
    cv2.circle(img, edges[1], 5, (0, 255, 0), -1)
    cv2.circle(img, edges[2], 5, (255, 0, 0), -1)
    cv2.circle(img, edges[3], 5, (128, 128, 128), -1)
    cv2.drawContours(img, [edges], 0, (0, 255, 0), 3)

    return img


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()

    image.process(ver_esquinas, args.src, args.dst)
