#!/usr/bin/env bash

python3 src/mascara.py images/ mascara/
python3 src/clasificador_piezas.py mascara/ clasificadas/
python3 src/pieza_vecina.py
