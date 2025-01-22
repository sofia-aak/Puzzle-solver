from pathlib import Path
import mascara, image
import esquinas
import bordes
import clasificador_piezas


def programRunner(src):
    print("Paso 1/4: Generando máscara")
    image.process(mascara.mascara, src, Path('../out/1'))
    print("Paso 2/4: Detectando esquinas")
    image.process(esquinas.ver_esquinas, Path('../out/1'), Path('../out/2'))
    print("Paso 3/4: Detectando bordes")
    image.process(bordes.ver_bordes_clasificados, Path('../out/2'), Path('../out/3'))
    print("Paso 4/4: Clasificando piezas")
    clasificador_piezas.classify_pieces(Path('../out/3'), Path('../out/4'))
    print("PLACEHOLDER: Generando imagen final")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    # parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    programRunner(args.src)