"""
Evalúa el pipeline de Tesis II (baseline) con las MISMAS métricas que Tesis III,
para la comparación "antes vs. ahora" del Capítulo 6.

Baseline Tesis II (baseline_tesis2/reconstruction_3d_main_tesis2.py):
  - SIFT por defecto, sin máscara, ratio de Lowe 0.70, f = ancho de imagen
  - pares consecutivos i -> i+1, Matriz Esencial + recoverPose
  - poses acumuladas encadenando las rotaciones relativas

Se mide el ángulo de giro acumulado imagen a imagen y se compara con el
Ground-Truth del dataset (tripod-seq.txt), igual que en Tesis III.
Opcionalmente (--con-mascara) se aplica la máscara bbox Ground-Truth, que
corresponde al estado de Tesis II después de la segmentación (Plan B).

Uso (desde la raíz del proyecto):
    python scripts/evaluar_baseline_tesis2.py datasets/epfl_gims08/epfl-gims08/tripod-seq
    python scripts/evaluar_baseline_tesis2.py datasets/epfl_gims08/epfl-gims08/tripod-seq --con-mascara
    python scripts/evaluar_baseline_tesis2.py <ruta> --secuencias 1 20
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import reconstruction_3d_main as tesis3  # noqa: E402  (reutiliza carga de datos y máscaras)


def evaluar_secuencia(seq, gt, con_mascara):
    imgs = [cv2.imread(p) for p in seq['imagenes']]
    grises = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in imgs]
    h, w = grises[0].shape
    K = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.0]])
    if con_mascara:
        mascaras, _ = tesis3.construir_mascaras(seq, imgs)
    else:
        mascaras = [None] * len(imgs)
    sift = cv2.SIFT_create()
    kd = [sift.detectAndCompute(g, m) for g, m in zip(grises, mascaras)]
    bf = cv2.BFMatcher()

    rotvecs, ok = [], []
    for i in range(len(imgs) - 1):
        (k1, d1), (k2, d2) = kd[i], kd[i + 1]
        rv = None
        if d1 is not None and d2 is not None and len(k1) >= 5 and len(k2) >= 5:
            good = [m for mn in bf.knnMatch(d1, d2, k=2) if len(mn) == 2
                    for m, n in [mn] if m.distance < 0.70 * n.distance]
            if len(good) >= 8:
                p1 = np.float32([k1[m.queryIdx].pt for m in good])
                p2 = np.float32([k2[m.trainIdx].pt for m in good])
                E, msk = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0)
                if E is not None and E.shape == (3, 3):
                    _, R, t, msk = cv2.recoverPose(E, p1, p2, K)
                    if msk is not None and np.sum(msk == 255) >= 4:
                        rv = cv2.Rodrigues(R)[0].ravel()
        rotvecs.append(rv if rv is not None else np.zeros(3))
        ok.append(rv is not None)

    rv = np.array(rotvecs)
    # eje dominante de giro y ángulo con signo de cada paso
    _, _, Vt = np.linalg.svd(rv[np.array(ok)])
    eje = Vt[0]
    pasos = np.degrees(rv @ eje)
    if np.sum(pasos) < 0:
        pasos = -pasos
    est = np.concatenate([[0.0], np.cumsum(pasos)])

    ids = np.arange(len(imgs))
    paso_gt = 360.0 / (gt['imagen_360'] - 1)
    gt_rel = ids * paso_gt
    est = est - np.median(est - gt_rel)
    err = np.abs(est - gt_rel)
    n360 = gt['imagen_360'] - 1
    vuelta = np.mean([est[i + n360] - est[i] for i in ids if i + n360 < len(ids)])
    return {
        'secuencia': seq['nombre'],
        'pares_procesados_pct': 100.0 * np.mean(ok),
        'paso_mediano_estimado_grados': float(np.median(pasos[np.array(ok)])),
        'paso_gt_grados': paso_gt,
        'error_azimut_medio_grados': float(err.mean()),
        'error_azimut_max_grados': float(err.max()),
        'angulo_vuelta_estimado_grados': float(vuelta),
        'error_cierre_angular_grados': float(abs(vuelta - 360.0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('entrada')
    ap.add_argument('--secuencias', type=int, nargs='*')
    ap.add_argument('--con-mascara', action='store_true')
    ap.add_argument('--salida', default='evidencias_tesis3')
    a = ap.parse_args()
    meta = tesis3.leer_meta_epfl(os.path.join(a.entrada, 'tripod-seq.txt'))
    seqs = [s for s in tesis3.descubrir_secuencias(a.entrada) if s['num_epfl'] is not None]
    if a.secuencias:
        seqs = [s for s in seqs if s['num_epfl'] in a.secuencias]
    filas = []
    for s in seqs:
        r = evaluar_secuencia(s, meta[s['num_epfl']], a.con_mascara)
        filas.append(r)
        print(f"{r['secuencia']}: pares OK {r['pares_procesados_pct']:.0f}%  "
              f"paso {r['paso_mediano_estimado_grados']:.2f}° (GT {r['paso_gt_grados']:.2f}°)  "
              f"error azimut medio {r['error_azimut_medio_grados']:.1f}°  "
              f"vuelta {r['angulo_vuelta_estimado_grados']:.0f}° (GT 360°)", flush=True)
    os.makedirs(a.salida, exist_ok=True)
    nombre = 'baseline_tesis2_con_mascara.csv' if a.con_mascara else 'baseline_tesis2.csv'
    with open(os.path.join(a.salida, nombre), 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(filas[0]))
        wr.writeheader()
        wr.writerows(filas)
    print(f"Guardado en {os.path.join(a.salida, nombre)}")


if __name__ == '__main__':
    main()
