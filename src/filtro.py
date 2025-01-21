def filter(contorno, area_min):
    try:
        M = cv2.moments(contorno)

        # cv2.moments devuelve un diccionario en el que las claves son 'm00', 'm01'...
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        area = int(cv2.contourArea(contorno))
        return area > area_min
    except ZeroDivisionError:
        return False
