import cv2
import numpy as np

from pathlib import Path

import esquinas
from esquinas import Corner

import bordes
from bordes import EdgeLocation, Edge

import vector


def match_corners(img, fixed_corners, img_corners):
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


def join_pieces_left_right(p1, corners_left_edge, p2, flat_edge):
    p2 = place_flat_edge(p2, EdgeLocation.TOP, flat_edge)

    corners_p2_rotated = esquinas.esquinas(p2)
    corners_to_match = (corners_p2_rotated[Corner.TOP_RIGHT.value], corners_p2_rotated[Corner.BOTTOM_RIGHT.value])
    p2 = match_corners(p2, corners_left_edge, corners_to_match)
    p2 = cv2.cvtColor(p2, cv2.COLOR_BGR2GRAY)

    return cv2.bitwise_or(p2, p1)


def is_match_left_right(piece_to_match, corners_left_edge, border_to_match_type, piece_to_match_edge_inv_mask, edge_piece):
    edges = bordes.clasificar_bordes(edge_piece)

    flat_edge = next(filter(lambda x: x[1] == Edge.FLAT, zip(EdgeLocation, edges)))[0]
    if edges[flat_edge.succ().value] == border_to_match_type:
        return False

    joined_pieces = join_pieces_left_right(piece_to_match, corners_left_edge, edge_piece, flat_edge)

    x = cv2.bitwise_or(joined_pieces, piece_to_match_edge_inv_mask)
    return np.count_nonzero(cv2.bitwise_not(x)) < 40000


p1 = cv2.imread('clasificadas/Esquina/IMG_2132.JPG', cv2.IMREAD_COLOR)

corners = esquinas.esquinas(p1)
corners_left_edge = (corners[Corner.TOP_LEFT.value], corners[Corner.BOTTOM_LEFT.value])

_, edge = bordes.bordes(p1)[EdgeLocation.LEFT.value]
edge_type = bordes.clasificar_bordes(p1)[EdgeLocation.LEFT.value]
edge_mask = np.zeros(p1.shape[:2], np.uint8)
bordes.draw_contour_part(edge_mask, edge, 255, 200)
edge_inv_mask = cv2.bitwise_not(edge_mask)

p1 = cv2.cvtColor(p1, cv2.COLOR_BGR2GRAY)

dir_edges = Path("clasificadas/Lado/")
s = Path("test/")
s.mkdir(exist_ok=True)

for file in dir_edges.iterdir():
    edge_piece = cv2.imread(str(file), cv2.IMREAD_COLOR)
    edges = bordes.clasificar_bordes(edge_piece)

    flat_edge = next(filter(lambda x: x[1] == Edge.FLAT, zip(EdgeLocation, edges)))[0]
    if edges[flat_edge.succ().value] == edge_type:
        continue

    joined_pieces = join_pieces_left_right(p1, corners_left_edge, edge_piece, flat_edge)

    cv2.imwrite(str(s.joinpath(file.name)), joined_pieces)
    if is_match_left_right(p1, corners_left_edge, edge_type, edge_inv_mask, edge_piece):
        print(file.name)
    #     break
