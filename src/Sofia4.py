import cv2
import numpy as np
import matplotlib.pyplot as plt


for i in range(2131, 2204):
    try:
        nombre_img = 'IMG_{i}.JPG'
        path = f'../mascara/'+nombre_img

        img = cv2.imread(path)


        imgGris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        imgGris = cv2.blur(imgGris, (7, 7))


        corners = cv2.goodFeaturesToTrack(imgGris, 4, 0.1, 100)
        corners = np.int0(corners)

        # Dibujar los puntos
        for i in corners:
            x, y = i.ravel()
            cv2.circle(img, (x, y), 10, (0, 0, 255), -1)

        output_path = f'../imgs esquinas/'+nombre_img
        cv2.imwrite(output_path, img)
    except:
        print("Ocurrió un error.")
'''plt.subplot(111), plt.title('Con puntos'), plt.axis("off")
plt.imshow(img)
plt.show()'''
