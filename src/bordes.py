import esquinas
import cv2
import numpy as np
from pathlib import Path
import itertools
import image
from image import Image
from enum import Enum, auto
import mascara


class Corner(Enum):
    TOP_LEFT = auto()
    TOP_RIGHT = auto()
    BOTTOM_RIGHT = auto()
    BOTTOM_LEFT = auto()


class Edge(Enum):
    TOP = auto()
    RIGHT = auto()
    BOTTOM = auto()
    LEFT = auto()


def edge_type_from_corners(c1: Corner, c2: Corner):
    match (c1, c2):
        case (Corner.TOP_LEFT, Corner.TOP_RIGHT) | (Corner.TOP_RIGHT, Corner.TOP_LEFT):
            return Edge.TOP
        case (Corner.TOP_RIGHT, Corner.BOTTOM_RIGHT) | (
            Corner.BOTTOM_RIGHT,
            Corner.TOP_RIGHT,
        ):
            return Edge.RIGHT
        case (Corner.BOTTOM_RIGHT, Corner.BOTTOM_LEFT) | (
            Corner.BOTTOM_LEFT,
            Corner.BOTTOM_RIGHT,
        ):
            return Edge.BOTTOM
        case (Corner.BOTTOM_LEFT, Corner.TOP_LEFT) | (
            Corner.TOP_LEFT,
            Corner.BOTTOM_LEFT,
        ):
            return Edge.LEFT


def edge_to_colour(edge: Edge):
    match edge:
        case Edge.TOP:
            return (0, 0, 255)
        case Edge.RIGHT:
            return (0, 255, 0)
        case Edge.BOTTOM:
            return (255, 0, 0)
        case Edge.LEFT:
            return (128, 128, 128)


def draw_contour_part(img: Image, contour, colour, thickness):
    for p1, p2 in itertools.pairwise(contour):
        cv2.line(img, p1, p2, colour, thickness)


def get_contour_index(contour, p):
    for index, c in enumerate(contour):
        if np.all(c == p):
            return index


def bordes(img: Image):
    imgGris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edge_mask = mascara.edge_mask(imgGris)
    contornos, _ = cv2.findContours(edge_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pieza = max(contornos, key=lambda c: cv2.contourArea(c))
    pieza = np.squeeze(pieza)

    corners = esquinas.esquinas(img)
    corners = [
        (location, get_contour_index(pieza, c)) for c, location in zip(corners, Corner)
    ]
    corners = sorted(corners, key=lambda x: x[1])

    edges = []
    edges.append(
        (
            edge_type_from_corners(corners[0][0], corners[-1][0]),
            np.concatenate(
                (pieza[corners[-1][1] :], pieza[: corners[0][1] + 1]), axis=0
            ),
        )
    )
    for c1, c2 in itertools.pairwise(corners):
        edges.append((edge_type_from_corners(c1[0], c2[0]), pieza[c1[1] : c2[1] + 1]))

    return edges


def ver_bordes(img: Image) -> Image:
    for tipo, contorno in bordes(img):
        draw_contour_part(img, contorno, edge_to_colour(tipo), 3)

    return img


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    image.process(ver_bordes, args.src, args.dst)
