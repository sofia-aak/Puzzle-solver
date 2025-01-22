import cv2
import numpy as np

from pathlib import Path

import itertools
from enum import Enum, auto

import image
from image import Image

import mascara

import esquinas
from esquinas import Corner

import vector


class Edge(Enum):
    FLAT = auto()
    OUT = auto()
    IN = auto()


class EdgeLocation(Enum):
    TOP = 0
    LEFT = 1
    BOTTOM = 2
    RIGHT = 3

    def succ(self):
        if self.value == 0:
            return EdgeLocation(3)
        else:
            return EdgeLocation(self.value - 1)

    def prev(self):
        if self.value == 3:
            return EdgeLocation(0)
        else:
            return EdgeLocation(self.value + 1)

    def corners(self):
        match self:
            case EdgeLocation.TOP:
                return (Corner.TOP_LEFT, Corner.TOP_RIGHT)
            case EdgeLocation.LEFT:
                return (Corner.TOP_LEFT, Corner.BOTTOM_LEFT)
            case EdgeLocation.BOTTOM:
                return (Corner.BOTTOM_RIGHT, Corner.BOTTOM_LEFT)
            case EdgeLocation.RIGHT:
                return (Corner.TOP_RIGHT, Corner.BOTTOM_RIGHT)

    def opposite(self):
        match self:
            case EdgeLocation.TOP:
                return EdgeLocation.BOTTOM
            case EdgeLocation.LEFT:
                return EdgeLocation.RIGHT
            case EdgeLocation.BOTTOM:
                return EdgeLocation.TOP
            case EdgeLocation.RIGHT:
                return EdgeLocation.LEFT


def edge_type_from_corners(c1: Corner, c2: Corner):
    match (c1, c2):
        case (Corner.TOP_LEFT, Corner.TOP_RIGHT) | (Corner.TOP_RIGHT, Corner.TOP_LEFT):
            return EdgeLocation.TOP
        case (Corner.TOP_RIGHT, Corner.BOTTOM_RIGHT) | (
            Corner.BOTTOM_RIGHT,
            Corner.TOP_RIGHT,
        ):
            return EdgeLocation.RIGHT
        case (Corner.BOTTOM_RIGHT, Corner.BOTTOM_LEFT) | (
            Corner.BOTTOM_LEFT,
            Corner.BOTTOM_RIGHT,
        ):
            return EdgeLocation.BOTTOM
        case (Corner.BOTTOM_LEFT, Corner.TOP_LEFT) | (
            Corner.TOP_LEFT,
            Corner.BOTTOM_LEFT,
        ):
            return EdgeLocation.LEFT


def edge_location_to_colour(edge: EdgeLocation):
    match edge:
        case EdgeLocation.TOP:
            return (0, 0, 255)
        case EdgeLocation.RIGHT:
            return (0, 255, 0)
        case EdgeLocation.BOTTOM:
            return (255, 0, 0)
        case EdgeLocation.LEFT:
            return (128, 128, 128)


def edge_to_colour(edge: Edge):
    match edge:
        case Edge.FLAT:
            return (255, 0, 0)
        case Edge.IN:
            return (0, 255, 0)
        case Edge.OUT:
            return (0, 0, 255)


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


def parte_central_contorno(contorno, p):
    return contorno[int((1 - p) * contorno.shape[0]) : int(p * contorno.shape[0])]


def clasificar_borde(contorno, centro_borde: vector.Point, centro_img: vector.Point):
    contorno = parte_central_contorno(contorno, 0.8)
    mean_border_point = vector.Point(*(sum(contorno) // contorno.shape[0]))

    dist_mean_to_img_center = vector.magnitude(
        vector.from_points(mean_border_point, centro_img)
    )

    dist_border_center_to_img_center = vector.magnitude(
        vector.from_points(centro_img, centro_borde)
    )

    epsilon = 0.1 * cv2.arcLength(contorno, False)
    approx = cv2.approxPolyDP(contorno, epsilon, False)

    if len(approx) == 2:
        return Edge.FLAT
    elif dist_mean_to_img_center < dist_border_center_to_img_center:
        return Edge.IN
    else:
        return Edge.OUT


def clasificar_bordes(img: Image):
    img_center = vector.Point(img.shape[0] // 2, img.shape[1] // 2)
    return [
        clasificar_borde(
            borde, vector.Point(*((borde[0] + borde[-1]) // 2)), img_center
        )
        for _, borde in bordes(img)
    ]


def ver_bordes(img: Image) -> Image:
    for localizacion, contorno in bordes(img):
        draw_contour_part(img, edge_location_to_colour(localizacion), 3)

    return img


def ver_bordes_clasificados(img: Image, debug=False) -> Image:
    img_center = vector.Point(img.shape[0] // 2, img.shape[1] // 2)
    for localizacion, contorno in bordes(img):
        tipo = clasificar_borde(
            contorno, vector.Point(*((contorno[0] + contorno[-1]) // 2)), img_center
        )
        draw_contour_part(img, contorno, edge_to_colour(tipo), 3)
        if debug:
            aux = parte_central_contorno(contorno, 0.8)
            cv2.circle(img, sum(aux) // aux.shape[0], 3, edge_to_colour(tipo), 3)
            cv2.circle(img, (contorno[0] + contorno[-1]) // 2, 3, (255, 0, 255), 3)
            cv2.circle(img, (750, 750), 3, (0, 0, 0), 3)

    return img


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    image.process(ver_bordes_clasificados, args.src, args.dst)
