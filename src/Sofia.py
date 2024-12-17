import cv2
import numpy as np
import matplotlib.pyplot as plt

def filter(contorno, area_min):
    try:
        M = cv2.moments(contorno)

        # cv2.moments devuelve un diccionario en el que las claves son 'm00', 'm01'...
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        area = int(cv2.contourArea(contorno))
        return area > area_min
    except ZeroDivisionError:
        return False

def crop (imgBGR, imgGris):
    alto, ancho, _ = imgBGR.shape

    # Dimensiones del cuadrado
    lado_cuadrado = 1500

    # Calcular las coordenadas del cuadrado centrado
    x1 = ((ancho - lado_cuadrado) // 2)-350
    y1 = (alto - lado_cuadrado) // 2
    x2 = x1 + lado_cuadrado
    y2 = y1 + lado_cuadrado
    imgBGR = imgBGR[y1:y2, x1:x2]
    imgGris = imgGris[y1:y2, x1:x2]
    return imgBGR, imgGris



path = '../images/IMG_2134.JPG'

imgBGR = cv2.imread(path, cv2.IMREAD_COLOR)
imgGris = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
imgBGR, imgGris = crop(imgBGR, imgGris)

imgRGB = cv2.cvtColor(imgBGR, cv2.COLOR_BGR2RGB)


_, imgGris = cv2.threshold(imgGris, 180, 255, cv2.THRESH_BINARY_INV)

ee = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
imgGris = cv2.morphologyEx(imgGris, cv2.MORPH_CLOSE, ee)

plt.subplot(121), plt.title('Original'), plt.axis("off")
plt.imshow(imgGris, 'gray')

(contornos, jerarquia) = cv2.findContours(imgGris, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
contornos = [x for x in contornos if filter(x, 1000)][2]

ep = 0.02 * cv2.arcLength(contornos, True)
approx = cv2.approxPolyDP(contornos, ep, True)

cv2.drawContours(imgRGB, [approx], -1, (255, 0, 0), 9)


plt.subplot(122), plt.title('Editado'), plt.axis("off")
plt.imshow(imgRGB)
plt.show()

