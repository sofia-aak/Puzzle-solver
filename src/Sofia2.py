import math

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import shutil
from pathlib import Path

def area(contorno):
    try:

        M = cv2.moments(contorno)

        # cv2.moments devuelve un diccionario en el que las claves son 'm00', 'm01'...
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        return int(cv2.contourArea(contorno))
    except ZeroDivisionError:
        return math.nan

def filter_area(contorno, area_min):
    return area(contorno) > area_min

def filter_posicion(contorno, centro, error):
    try:

        M = cv2.moments(contorno)

        # cv2.moments devuelve un diccionario en el que las claves son 'm00', 'm01'...
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])

        distancia = math.sqrt(math.pow(cx - centro[0], 2) + math.pow(cy - centro[1], 2))
        return distancia < error
    except ZeroDivisionError:
        return False

def crop (imgBGR):
    alto, ancho, _ = imgBGR.shape

    # Dimensiones del cuadrado
    lado_cuadrado = 1500

    # Calcular las coordenadas del cuadrado centrado
    x1 = ((ancho - lado_cuadrado) // 2)-350
    y1 = (alto - lado_cuadrado) // 2
    x2 = x1 + lado_cuadrado
    y2 = y1 + lado_cuadrado
    imgBGR = imgBGR[y1:y2, x1:x2]

    return imgBGR

def create_dir(dir):
    if os.path.exists(dir):
        shutil.rmtree(dir)
    os.makedirs(dir)

path_origen = '../images/'
path_destino = '../mascara/'
dir = Path(path_destino)
create_dir(dir)

for file in os.listdir(os.fsencode(path_origen)):
    filename = os.fsdecode(file)
    relative_path = path_origen + filename
    imgBGR = cv2.imread(relative_path, cv2.IMREAD_COLOR)
    imgBGR = crop(imgBGR)
    imgGris = cv2.cvtColor(imgBGR, cv2.COLOR_BGR2GRAY)

    imgRGB = cv2.cvtColor(imgBGR, cv2.COLOR_BGR2RGB)
    _, imgGris = cv2.threshold(imgGris, 180, 255, cv2.THRESH_BINARY_INV)

    img_dim = imgGris.shape
    centro = (img_dim[0] // 2, img_dim[1] // 2)

    ee = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    imgGris = cv2.morphologyEx(imgGris, cv2.MORPH_CLOSE, ee)

    (contornos, jerarquia) = cv2.findContours(imgGris, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contornos = (x for x in contornos if filter_area(x, 1000))
    contornos = (x for x in contornos if filter_posicion(x, centro, 200))
    pieza = min(contornos, key=area)

    img = np.zeros(imgGris.shape, np.uint8)
    cv2.drawContours(img, [pieza], -1, (255, 255, 255), thickness=cv2.FILLED)

    destination_path = path_destino + filename
    cv2.imwrite(destination_path, img)
