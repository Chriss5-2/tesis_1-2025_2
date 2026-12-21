"""
Figura para el Capítulo 4: correspondencias SIFT dentro del bbox Ground-Truth
entre dos imágenes de una secuencia EPFL, separando las que pertenecen al
fondo estático (desplazamiento < 1.5 px) de las que se mueven con el auto.

Uso (desde la raíz del proyecto):
    python scripts/figura_puntos_estaticos.py <ruta_tripod-seq> [secuencia] [imagen_a] [salto]
    python scripts/figura_puntos_estaticos.py datasets/epfl_gims08/epfl-gims08/tripod-seq 20 38 1
Salida: evidencias_tesis3/puntos_estaticos_seqXX.png
"""
import os
import sys

import cv2
import numpy as np


def main():
    ruta = sys.argv[1]
    seq = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    a = int(sys.argv[3]) if len(sys.argv) > 3 else 38
    salto = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    b = a + salto
    cajas = np.loadtxt(os.path.join(ruta, f'bbox_{seq:02d}.txt'), ndmin=2)
    imgs, masks = [], []
    for i in (a, b):
        im = cv2.imread(os.path.join(ruta, f'tripod_seq_{seq:02d}_{i:03d}.jpg'))
        x, y, w, h = cajas[i - 1]
        m = np.zeros(im.shape[:2], np.uint8)
        m[int(y):int(y + h), int(x):int(x + w)] = 255
        imgs.append(im)
        masks.append(m)
    sift = cv2.SIFT_create(contrastThreshold=0.02, edgeThreshold=15)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(imgs[0], cv2.COLOR_BGR2GRAY), masks[0])
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(imgs[1], cv2.COLOR_BGR2GRAY), masks[1])
    bf = cv2.BFMatcher()
    buenos = [m for mn in bf.knnMatch(d1, d2, k=2) if len(mn) == 2
              for m, n in [mn] if m.distance < 0.75 * n.distance]
    p1 = np.float32([k1[m.queryIdx].pt for m in buenos])
    p2 = np.float32([k2[m.trainIdx].pt for m in buenos])
    estatico = np.linalg.norm(p1 - p2, axis=1) < 1.5

    h, w = imgs[0].shape[:2]
    lienzo = np.hstack([imgs[0], imgs[1]]).copy()
    for im_idx, m in enumerate(masks):  # oscurecer fuera del bbox
        reg = lienzo[:, im_idx * w:(im_idx + 1) * w]
        reg[m == 0] = (reg[m == 0] * 0.35).astype(np.uint8)
    for (u1, v1), (u2, v2), s in zip(p1, p2, estatico):
        color = (40, 40, 230) if s else (60, 200, 60)   # BGR: rojo = estático, verde = auto
        cv2.line(lienzo, (int(u1), int(v1)), (int(u2) + w, int(v2)), color, 1, cv2.LINE_AA)
        cv2.circle(lienzo, (int(u1), int(v1)), 2, color, -1)
        cv2.circle(lienzo, (int(u2) + w, int(v2)), 2, color, -1)
    lienzo = cv2.resize(lienzo, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    txt = (f"Sec. {seq:02d}, imagenes {a}-{b}: {len(buenos)} matches, "
           f"{int(estatico.sum())} estaticos ({100 * estatico.mean():.0f}%)")
    cv2.rectangle(lienzo, (0, 0), (lienzo.shape[1], 34), (255, 255, 255), -1)
    cv2.putText(lienzo, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
    os.makedirs('evidencias_tesis3', exist_ok=True)
    salida = os.path.join('evidencias_tesis3', f'puntos_estaticos_seq{seq:02d}.png')
    cv2.imwrite(salida, lienzo)
    print(txt)
    print(f"Figura guardada en {salida}")


if __name__ == '__main__':
    main()
