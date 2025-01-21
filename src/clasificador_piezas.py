import cv2
import math

from enum import Enum, auto


from image import Image
from collections import namedtuple


from detector_esquina import corner

Position = namedtuple("Position", ["row", "column"])

#en sentido de las agujas del reloj
class Corner(Enum):
    TOP_LEFT = auto()
    TOP_RIGHT = auto()
    BOTTOM_RIGHT = auto()
    BOTTOM_LEFT = auto()

#en sentido de las agujas del reloj
class Edge_positions(Enum):
    TOP = auto()
    RIGHT = auto()
    BOTTOM = auto()
    LEFT = auto()


class Edge_type(Enum):
    FLAT = auto()
    M = auto()
    F = auto()

class Piece_type(Enum):
    A = auto()  #esquina
    B = auto()  #borde
    C = auto()  #otro

class Piece:
    def __init__(self, edges, edge_types, piece_type):
        '''

        :param edges: lista lados
        :param edge_type: lista tipo de lado
        :param piece_type: tipo de pieza
        '''
        if len(edges) != 4 or len(edge_types) != 4 or piece_type == "":
            raise ValueError("Una pieza debe tener exactamente 4 lados con su tipo asignado.")
        self.edges = edges
        self.edge_types = edge_types
        self.piece_type = piece_type

def dist(punto1: Position, punto2: Position) -> float:
    return math.sqrt(
        math.pow(punto1[0] - punto2[0], 2) + math.pow(punto1[1] - punto2[1], 2)
    )

def classify(cont_M: int, cont_F: int) -> Edge_type:
    tolerance = 100
    if cont_M + tolerance > cont_F: return Edge_type.M
    elif cont_F + tolerance > cont_M: return Edge_type.F
    else: return Edge_type.FLAT


def classify_edges(edges, corner_positions):
    tolerance = 20
    edges_type = []
    for position in Edge_positions:
        cont_M, cont_F = 0, 0
        match position:
            case Edge_positions.TOP:
                for i in range(len(edges[0])):
                    if i[1] < corner_positions[0][1] - tolerance: #miro si es M
                        cont_M += 1
                    elif i[1] > corner_positions[0][1] + tolerance: #miro si es F
                        cont_F += 1
                edges_type.append(classify(cont_M,cont_F))

            case Edge_positions.RIGHT:
                for i in range(len(edges[1])):
                    if i[0] > corner_positions[1][0] + tolerance: #miro si es M
                        cont_M += 1
                    elif i[1] < corner_positions[1][0] - tolerance: #miro si es F
                        cont_F += 1
                edges_type.append(classify(cont_M,cont_F))

            case Edge_positions.BOTTOM:
                for i in range(len(edges[2])):
                    if i[1] > corner_positions[2][1] + tolerance: #miro si es M
                        cont_M += 1
                    elif i[1] < corner_positions[2][1] - tolerance: #miro si es F
                        cont_F += 1
                edges_type.append(classify(cont_M,cont_F))

            case Edge_positions.LEFT:
                for i in range(len(edges[3])):
                    if i[0] < corner_positions[3][0] - tolerance: #miro si es M
                        cont_M += 1
                    elif i[0] > corner_positions[3][0] + tolerance: #miro si es F
                        cont_F += 1
                edges_type.append(classify(cont_M,cont_F))
    return edges_type

def divide_sides(piece_contour, corners_positions, middle):
    edges = []
    i = 0
    #Divido el contorno en lados
    for position in Edge_positions:
        start = corners_positions[i]
        end = corners_positions[(i+1) % 4]
        i += 1

        match position:
            case Edge_positions.TOP:
                edge = [tuple(point[0])
                        for point in piece_contour
                        if ((start[0] <= point[0][0] <= end[0]) and (point[0][1] < middle[1]))
                        ]
                edges.append(edge)
            case Edge_positions.RIGHT:
                edge = [tuple(point[0])
                        for point in piece_contour
                        if ((start[1] <= point[0][1] <= end[1]) and (point[0][0] > middle[0]))
                        ]
                edges.append(edge)
            case Edge_positions.BOTTOM:
                edge = [tuple(point[0])
                        for point in piece_contour
                        if ((end[0] <= point[0][0] <= start[0]) and (point[0][1] > middle[1]))
                        ]
                edges.append(edge)
            case Edge_positions.LEFT:
                edge = [tuple(point[0])
                        for point in piece_contour
                        if ((end[1] <= point[0][1] <= start[1]) and (point[0][0] <  middle[0]))
                        ]
                edges.append(edge)
    return edges

def classify_piece(img: Image):
    middle = (img.shape[0] // 2, img.shape[1] // 2)

    imgGris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    contours, _ = cv2.findContours(imgGris, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    piece_contour = max(contours, key=cv2.contourArea)

    corners_positions = [] #ordenados en sentido de las agujas del reloj desde arriba-izquierda

    for c in Corner:
        coord = corner(imgGris, c)
        corners_positions.append(coord)

    edges = divide_sides(piece_contour,corners_positions, middle)
    edges_type = classify_edges(edges,corners_positions)

    cont_flat=0
    for t in edges_type:
        if t == Edge_type.FLAT:
            cont_flat+=1
    if cont_flat == 2:
        type = Piece_type.A
    elif cont_flat == 1:
        type = Piece_type.B
    elif cont_flat == 0:
        type = Piece_type.C

    return type





