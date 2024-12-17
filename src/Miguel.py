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

path = "../images/IMG_2091.JPG"

imgBGR = cv2.imread(path, cv2.IMREAD_COLOR)
imgRGB = cv2.cvtColor(imgBGR, cv2.COLOR_BGR2RGB)
imgGris = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

#clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(3, 3))
#imgGris = clahe.apply(imgGris)

_, binary = cv2.threshold(imgGris, 180, 255, cv2.THRESH_BINARY_INV)


plt.subplot(121), plt.title('Original'), plt.axis("off")
plt.imshow(binary, "gray")

# Detectar los contornos en la imagen
contornos, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

# Dibujar los contornos en la imagen original
# cv2.drawContours(imgRGB, contornos, -1, (255, 255, 255), 2)

contornos = [x for x in contornos if filter(x, 100000)]
print(f'Hemos encontrado {len(contornos)} contornos\n')

for i in contornos[0:1]:
    try:
        M = cv2.moments(i)

        # cv2.moments devuelve un diccionario en el que las claves son 'm00', 'm01'...
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        area = int(cv2.contourArea(i))
        perimetro = int(cv2.arcLength(i, True))
        print(f"\nCentro: ({cx}, {cy}), Area: {area}, Perimetro: {perimetro}")
        cv2.drawContours(imgRGB, i, -1, (255, 0, 0), 10)
    except ZeroDivisionError:
        pass


plt.subplot(122), plt.title('Contornos'), plt.axis("off")
plt.imshow(imgRGB)

plt.show()
