import cv2
import numpy as np

from pathlib import Path

import esquinas
from esquinas import Corner

import bordes
from bordes import EdgeLocation, Edge

import vector

from image import Image


# Debe ser una esquina y el lado el izquierdo o derecho
class EdgeToMatch():
    def __init__(self, piece_img: Image, edge: EdgeLocation):
        self.edge = edge

        corners = esquinas.esquinas(piece_img)
        self.corners_location = [corners[edge.corners()[0].value], corners[edge.corners()[1].value]]
        if edge == EdgeLocation.TOP or edge == EdgeLocation.BOTTOM:
            self.corners_location = [self.corners_location[1], self.corners_location[0]]

        edges = bordes.clasificar_bordes(piece_img)
        self.type = edges[edge.value]

        if edges[edge.succ().value] == Edge.FLAT:
            self.flat_edge_position = edge.succ()
        else:
            self.flat_edge_position = edge.prev()

        _, edge_contour = bordes.bordes(piece_img)[edge.value]
        edge_contour = bordes.parte_central_contorno(edge_contour, 0.8)
        edge_mask = np.zeros(p1.shape[:2], np.uint8)
        bordes.draw_contour_part(edge_mask, edge_contour, 255, 200)
        self.inv_mask = cv2.bitwise_not(edge_mask)

        self.piece_img = cv2.cvtColor(piece_img, cv2.COLOR_BGR2GRAY)


def match_corners(img, edge_to_match: EdgeToMatch, img_corners):
    fixed_corners = edge_to_match.corners_location

    v1 = vector.from_points(*fixed_corners)
    v2 = vector.from_points(*img_corners)
    rotation_matrix = cv2.getRotationMatrix2D(img_corners[0], -vector.angle_between(v1, v2), 1.0)

    img = cv2.warpAffine(img, rotation_matrix, (img.shape[1], img.shape[0]))

    translation_matrix = np.float32([[1, 0, fixed_corners[0].x - img_corners[0].x],
                                    [0, 1, fixed_corners[0].y - img_corners[0].y]])

    img = cv2.warpAffine(img, translation_matrix, (img.shape[1], img.shape[0]))

    return img


def place_flat_edge(img, desire_edge, flat_edge):
    img_centre = (img.shape[0] // 2, img.shape[1] // 2)
    rotation_angle = 0
    while flat_edge != desire_edge:
        rotation_angle += 90
        flat_edge = flat_edge.prev()

    rotation_matrix = cv2.getRotationMatrix2D(img_centre, rotation_angle, 1.0)
    return cv2.warpAffine(img, rotation_matrix, (img.shape[1], img.shape[0]))


def join_pieces_left_right(p1: EdgeToMatch, p2):
    corners_p2 = esquinas.esquinas(p2)
    edge = p1.edge.opposite()
    corners_to_match = (corners_p2[edge.corners()[0].value], corners_p2[edge.corners()[1].value])
    p2 = match_corners(p2, p1, corners_to_match)
    p2 = cv2.cvtColor(p2, cv2.COLOR_BGR2GRAY)

    img = cv2.bitwise_or(p2, p1.piece_img)
    # cv2.line(img, p1.corners_location[1], corners_to_match[1], 255, 1)
    # cv2.floodFill(img, None, (0, 0), 255)
    return cv2.bitwise_or(img, p1.inv_mask)


def is_match_left_right(edge_to_match: EdgeToMatch, edge_piece):
    edges = bordes.clasificar_bordes(edge_piece)
    flat_edge = next(filter(lambda x: x[1] == Edge.FLAT, zip(EdgeLocation, edges)))[0]
    edge_piece = place_flat_edge(edge_piece, edge_to_match.flat_edge_position, flat_edge)

    edges = bordes.clasificar_bordes(edge_piece)
    if edges[edge_to_match.edge.opposite().value] == edge_to_match.type:
        return None

    joined_pieces = join_pieces_left_right(edge_to_match, edge_piece)

    x = joined_pieces
    return np.count_nonzero(cv2.bitwise_not(x))


p1 = cv2.imread('clasificadas/Esquina/PhotoPuzzle2.JPG', cv2.IMREAD_COLOR)

p1l = EdgeToMatch(p1, EdgeLocation.BOTTOM)

dir_edges = Path("clasificadas/Lado/")
s = Path("test/")
s.mkdir(exist_ok=True)

best_match_score = 10000000
best_match = ""

for file in dir_edges.iterdir():
    edge_piece = cv2.imread(str(file), cv2.IMREAD_COLOR)

    # edges = bordes.clasificar_bordes(edge_piece)
    # flat_edge = next(filter(lambda x: x[1] == Edge.FLAT, zip(EdgeLocation, edges)))[0]
    # edge_piece = place_flat_edge(edge_piece, p1l.flat_edge_position, flat_edge)

    # edges = bordes.clasificar_bordes(edge_piece)
    # if edges[p1l.edge.opposite().value] == p1l.type:
    #     continue

    # joined_pieces = join_pieces_left_right(p1l, edge_piece)

    # cv2.imwrite(str(s.joinpath(file.name)), joined_pieces)
    x =  is_match_left_right(p1l, edge_piece)
    if x is not None and x < best_match_score:
        best_match_score = x
        best_match = file.name

print(best_match)
