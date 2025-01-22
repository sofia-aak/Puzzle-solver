import cv2

from pathlib import Path
from enum import Enum, auto

import itertools

import bordes
from bordes import Edge

from image import Image


class Piece:
    def __init__(self, img: Image):
        self.tipo = clasificar_pieza(img)
        self.num_holes = sum(
            (1 for tipo_borde in bordes.clasificar_bordes(img) if tipo_borde == Edge.IN)
        )


class PieceType(Enum):
    CORNER = auto()
    EDGE = auto()
    CENTRE = auto()


def clasificar_pieza(img: Image):
    cantidad_bordes_planos = sum(
        (1 for tipo_borde in bordes.clasificar_bordes(img) if tipo_borde == Edge.FLAT)
    )
    match cantidad_bordes_planos:
        case 0:
            return PieceType.CENTRE
        case 1:
            return PieceType.EDGE
        case 2:
            return PieceType.CORNER
        case _:
            raise ValueError("La pieza tiene más de 2 lados planos")


def classify_pieces(src: Path, dst: Path):
    assert src.is_dir(), "src debe ser un directorio"
    dst.mkdir(parents=True, exist_ok=True)

    directorios_clasificados = {
        piece_type: dst.joinpath(dir_name)
        for piece_type, dir_name in {
            PieceType.CORNER: "Esquina",
            PieceType.EDGE: "Lado",
        }.items()
    }
    for _, directorio in directorios_clasificados.items():
        directorio.mkdir(exist_ok=True)

    dst.joinpath("Centro").mkdir(exist_ok=True)
    directorios_clasificados[PieceType.CENTRE] = {
        dir_name: dst.joinpath(f"Centro/{dir_name}")
        for dir_name in [0, 1, 2, 3, 4]
    }
    for _, directorio in directorios_clasificados[PieceType.CENTRE].items():
        directorio.mkdir(exist_ok=True)

    for file in src.iterdir():
        img = cv2.imread(str(file), cv2.IMREAD_COLOR)
        pieza = Piece(img)
        match pieza.tipo:
            case PieceType.CORNER | PieceType.EDGE:
                cv2.imwrite(
                    str(directorios_clasificados[pieza.tipo].joinpath(file.name)), img
                )
            case PieceType.CENTRE:
                cv2.imwrite(
                    str(
                        directorios_clasificados[pieza.tipo][pieza.num_holes].joinpath(
                            file.name
                        )
                    ),
                    img,
                )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    classify_pieces(args.src, args.dst)