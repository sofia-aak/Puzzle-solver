import cv2
import numpy as np
import matplotlib.pyplot as plt
import math

def dist(punto1, punto2):
    return math.sqrt(math.pow(punto1[0] - punto2[0], 2) + math.pow(punto1[1] - punto2[1], 2))

path = "../mascara/IMG_2153.JPG"
imgGris = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

def corner(img, c):
    min_pos = (0,0)
    min = math.inf
    for xi, x in enumerate(img):
        for yi, y in enumerate(x):
            if (y == 255):
                d = dist((xi, yi), c)
                if (d < min):
                    min = d
                    min_pos = (xi, yi)
    return min_pos

for c in [(0,0), (0, imgGris.shape[1]), (imgGris.shape[0], 0), imgGris.shape]:
    p = corner(imgGris, c)
    imgGris = cv2.circle(imgGris, (p[1], p[0]), radius=10, color=255, thickness=-1)

plt.subplot(111), plt.title('Original'), plt.axis("off")
plt.imshow(imgGris, "gray")
plt.show()