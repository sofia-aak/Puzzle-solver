import math

import cv2
import numpy as np
from pathlib import Path

import image
from image import Image


def area(contorno):
    try:
        return int(cv2.contourArea(contorno))
    except ZeroDivisionError:
        return math.nan


def filter_area(contorno, area_min):
    return area(contorno) > area_min


def filter_posicion(contorno, centro, error):
    try:
        M = cv2.moments(contorno)

        # cv2.moments devuelve un diccionario en el que las claves son 'm00', 'm01'...
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        distancia = math.sqrt(math.pow(cx - centro[0], 2) + math.pow(cy - centro[1], 2))
        return distancia < error
    except ZeroDivisionError:
        return False


def crop(imgBGR: Image) -> Image:
    alto, ancho, _ = imgBGR.shape

    # Dimensiones del cuadrado
    lado_cuadrado = 1500

    # Calcular las coordenadas del cuadrado centrado
    x1 = ((ancho - lado_cuadrado) // 2) - 350
    y1 = (alto - lado_cuadrado) // 2
    x2 = x1 + lado_cuadrado
    y2 = y1 + lado_cuadrado
    imgBGR = imgBGR[y1:y2, x1:x2]

    return imgBGR


def mascara(imgBGR: Image) -> Image:
    imgBGR = crop(imgBGR)
    imgGris = cv2.cvtColor(imgBGR, cv2.COLOR_BGR2GRAY)

    _, imgGris = cv2.threshold(imgGris, 180, 255, cv2.THRESH_BINARY_INV)

    img_dim = imgGris.shape
    centro = (img_dim[0] // 2, img_dim[1] // 2)

    ee = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    imgGris = cv2.morphologyEx(imgGris, cv2.MORPH_CLOSE, ee)

    (contornos, jerarquia) = cv2.findContours(
        imgGris, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    contornos = (x for x in contornos if filter_area(x, 1000))
    contornos = (x for x in contornos if filter_posicion(x, centro, 200))
    pieza = min(contornos, key=area)

    img = np.zeros(imgGris.shape, np.uint8)
    cv2.drawContours(img, [pieza], -1, (255, 255, 255), thickness=cv2.FILLED)

    return img


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()

    image.process(mascara, args.src, args.dst)
