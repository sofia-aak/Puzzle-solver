import cv2
import numpy as np

from pathlib import Path

import image
from image import Image

import vector
import mascara

import itertools
from enum import Enum, auto


class Corner(Enum):
    TOP_LEFT = auto()
    TOP_RIGHT = auto()
    BOTTOM_RIGHT = auto()
    BOTTOM_LEFT = auto()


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


def is_rectangle(corners, angle_error):
    return all(
        (a > 90 - angle_error and a < 90 + angle_error for a in get_angles(corners))
    )


def esquinas_aprox(img: Image):
    imgGris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgGris = cv2.blur(imgGris, (15, 15))

    possible_corners = cv2.goodFeaturesToTrack(imgGris, 40, 0.1, 100)
    possible_corners = np.intp(possible_corners)
    possible_corners = partition(possible_corners, img.shape[:2])

    possible_corners = map(np.array, itertools.product(*possible_corners))
    possible_corners = (
        corners for corners in possible_corners if is_rectangle(corners, 20)
    )
    corners = max(possible_corners, key=cv2.contourArea)
    return corners


def esquinas(img: Image):
    imgGris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edge_mask = mascara.edge_mask(imgGris)

    esquinas_aproximadas = esquinas_aprox(img)

    black = np.zeros(imgGris.shape, dtype="uint8")
    tl_corner_mask = cv2.circle(black, esquinas_aproximadas[0], 30, 255, cv2.FILLED)

    tl_mask = cv2.bitwise_and(edge_mask, tl_corner_mask)
    tl = min(
        (
            vector.Point(row, column)
            for column in range(imgGris.shape[1] // 2)
            for row in range(imgGris.shape[0] // 2)
            if tl_mask[column][row] == 255
        ),
        key=lambda p: vector.magnitude(vector.from_points(p, vector.Point(0, 0))),
    )

    black = np.zeros(imgGris.shape, dtype="uint8")
    tr_corner_mask = cv2.circle(black, esquinas_aproximadas[1], 30, 255, cv2.FILLED)

    tr_mask = cv2.bitwise_and(edge_mask, tr_corner_mask)
    tr = min(
        (
            vector.Point(row, column)
            for column in range(imgGris.shape[1] // 2)
            for row in range(imgGris.shape[0] // 2, imgGris.shape[0])
            if tr_mask[column][row] == 255
        ),
        key=lambda p: vector.magnitude(
            vector.from_points(p, vector.Point(imgGris.shape[0], 0))
        ),
    )

    black = np.zeros(imgGris.shape, dtype="uint8")
    br_corner_mask = cv2.circle(black, esquinas_aproximadas[2], 30, 255, cv2.FILLED)

    br_mask = cv2.bitwise_and(edge_mask, br_corner_mask)
    br = min(
        (
            vector.Point(row, column)
            for column in range(imgGris.shape[1] // 2, imgGris.shape[1])
            for row in range(imgGris.shape[0] // 2, imgGris.shape[0])
            if br_mask[column][row] == 255
        ),
        key=lambda p: vector.magnitude(
            vector.from_points(p, vector.Point(imgGris.shape[0], imgGris.shape[1]))
        ),
    )

    black = np.zeros(imgGris.shape, dtype="uint8")
    bl_corner_mask = cv2.circle(black, esquinas_aproximadas[3], 30, 255, cv2.FILLED)

    bl_mask = cv2.bitwise_and(edge_mask, bl_corner_mask)
    bl = min(
        (
            vector.Point(row, column)
            for column in range(imgGris.shape[1] // 2, imgGris.shape[1])
            for row in range(imgGris.shape[0] // 2)
            if bl_mask[column][row] == 255
        ),
        key=lambda p: vector.magnitude(
            vector.from_points(p, vector.Point(0, imgGris.shape[1]))
        ),
    )
    return [tl, tr, br, bl]


def ver_esquinas(img: Image) -> Image:
    edges = esquinas(img)

    cv2.circle(img, edges[0], 5, (0, 0, 255), -1)
    cv2.circle(img, edges[1], 5, (0, 255, 0), -1)
    cv2.circle(img, edges[2], 5, (255, 0, 0), -1)
    cv2.circle(img, edges[3], 5, (128, 128, 128), -1)

    return img


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()

    image.process(ver_esquinas, args.src, args.dst)
