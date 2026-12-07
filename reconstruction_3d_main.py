"""
Reconstrucción 3D de 360° a partir de una secuencia de imágenes (Tesis III).

Pipeline (Structure-from-Motion incremental con geometría clásica):

    1. Máscara del objeto        bbox Ground-Truth del dataset (o YOLO / imagen completa)
    2. SIFT ajustado + RootSIFT  extracción de características dentro de la máscara
    3. Filtro de estáticos       elimina keypoints del fondo que no giran con el auto
    4. Matching multi-vista      cada imagen contra las siguientes N + pares de cierre de lazo
    5. Verificación geométrica   matriz fundamental con RANSAC
    6. Tracks                    un mismo punto físico seguido a través de muchas imágenes
    7. Inicialización            Matriz Esencial + recoverPose + DLT en el mejor par inicial
    8. Registro con PnP          solvePnPRansac de cada nueva cámara contra la nube global
    9. Triangulación DLT         multi-vista, con filtros de paralaje, profundidad y reproyección
   10. Bundle Adjustment         optimización global (scipy least_squares, matriz dispersa)
   11. Evaluación                comparación de la trayectoria contra el Ground-Truth del giro

Convención de cámara (OpenCV):  X_cam = R @ X_mundo + t   (pose mundo -> cámara)
Centro de la cámara en el mundo: C = -R^T t

Uso:
    python reconstruction_3d_main.py datasets/epfl_gims08/epfl-gims08/tripod-seq
    python reconstruction_3d_main.py datasets/epfl_gims08/epfl-gims08/tripod-seq --secuencias 1 20
    python reconstruction_3d_main.py images/                  (subcarpetas tripod_seq_XX)
    python reconstruction_3d_main.py images/tripod_seq_20
    python reconstruction_3d_main.py Img_prueba/Kirby         (secuencias propias, sin GT)

Opciones:
    --secuencias N [N ...]   procesa solo esas secuencias del EPFL
    --sin-ba                 desactiva Bundle Adjustment (para comparar)
    --sin-lazo               desactiva la corrección por cierre de lazo (para comparar)
    --modelo M               auto | circular | general (ver config_reconstruction.py)
    --sift-default           usa SIFT con parámetros por defecto (para comparar)
    --sin-filtro-estaticos   no elimina los keypoints estáticos del fondo (para comparar)
    --yolo                   usa YOLO para la máscara cuando no hay bbox Ground-Truth
    --mostrar                abre las figuras al terminar cada secuencia
    --salida DIR             carpeta de salida (por defecto evidencias_tesis3)
"""

import argparse
import csv
import json
import logging
import os
import re
import sys
import time

import cv2
import numpy as np

import config_reconstruction as cfg

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('reconstruccion')

EXT_IMG = ('.jpg', '.jpeg', '.png')


# =============================================================================
# 1. CARGA DE DATOS
# =============================================================================

def _buscar_archivo(nombre, carpetas):
    """Busca un archivo por nombre en las carpetas dadas y, si no, dentro de datasets/."""
    for c in carpetas:
        p = os.path.join(c, nombre)
        if os.path.isfile(p):
            return p
    for raiz, _, archivos in os.walk('datasets'):
        if nombre in archivos:
            return os.path.join(raiz, nombre)
    return None


def leer_meta_epfl(ruta):
    """
    Lee tripod-seq.txt del dataset EPFL GIMS08. Formato:
      línea 1: nº secuencias, ancho, alto
      línea 2: nº de imágenes por secuencia
      línea 5: imagen en la que se completa el giro de 360°
      línea 6: imagen con la vista frontal
      línea 7: sentido de giro (+1 / -1)
    """
    with open(ruta) as f:
        lineas = [l.strip() for l in f.read().splitlines()]
    nums = lambda l: [int(v) for v in l.split()]
    n_img, n360, frontal, sentido = nums(lineas[1]), nums(lineas[4]), nums(lineas[5]), nums(lineas[6])
    return {i + 1: {'n_imagenes': n_img[i], 'imagen_360': n360[i],
                    'imagen_frontal': frontal[i], 'sentido': sentido[i]}
            for i in range(len(n_img))}


def descubrir_secuencias(ruta):
    """
    Devuelve una lista de secuencias: dict(nombre, imagenes[], num_epfl o None).
    Soporta: carpeta del dataset EPFL (tripod_seq_XX_YYY.jpg), carpeta con
    subcarpetas de imágenes, o una carpeta única con imágenes.
    """
    archivos = sorted(os.listdir(ruta))
    patron = re.compile(r'tripod_seq_(\d+)_(\d+)\.(jpg|png)$', re.I)
    epfl = {}
    for a in archivos:
        m = patron.match(a)
        if m:
            epfl.setdefault(int(m.group(1)), []).append(os.path.join(ruta, a))
    if epfl:
        return [{'nombre': f'tripod_seq_{k:02d}', 'imagenes': sorted(v), 'num_epfl': k, 'carpeta': ruta}
                for k, v in sorted(epfl.items())]

    secuencias = []
    subcarpetas = [a for a in archivos if os.path.isdir(os.path.join(ruta, a))]
    for sub in subcarpetas:
        p = os.path.join(ruta, sub)
        imgs = sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(EXT_IMG))
        if len(imgs) >= 3:
            m = re.search(r'tripod_seq_(\d+)', sub)
            secuencias.append({'nombre': sub, 'imagenes': imgs,
                               'num_epfl': int(m.group(1)) if m else None, 'carpeta': p})
    if secuencias:
        return secuencias

    imgs = sorted(os.path.join(ruta, f) for f in archivos if f.lower().endswith(EXT_IMG))
    nombre = os.path.basename(os.path.normpath(ruta))
    m = re.search(r'tripod_seq_(\d+)', nombre)
    return [{'nombre': nombre, 'imagenes': imgs, 'num_epfl': int(m.group(1)) if m else None, 'carpeta': ruta}]


def construir_mascaras(seq, imagenes_color, usar_yolo=False):
    """
    Máscara binaria por imagen (255 = objeto). Prioridad:
      1) bbox Ground-Truth del dataset (bbox_XX.txt, formato: x_izq y_sup ancho alto)
      2) YOLO (clase 'car') si se pidió con --yolo
      3) imagen completa
    """
    h, w = imagenes_color[0].shape[:2]
    if seq['num_epfl'] is not None:
        ruta_bbox = _buscar_archivo(f"bbox_{seq['num_epfl']:02d}.txt", [seq['carpeta']])
        if ruta_bbox:
            cajas = np.loadtxt(ruta_bbox, ndmin=2)
            if len(cajas) == len(imagenes_color):
                logger.info(f"  Máscara: Ground-Truth {ruta_bbox}")
                mascaras = []
                for (x, y, bw, bh) in cajas:
                    m = np.zeros((h, w), np.uint8)
                    x1, y1 = max(int(x), 0), max(int(y), 0)
                    x2, y2 = min(int(np.ceil(x + bw)), w), min(int(np.ceil(y + bh)), h)
                    m[y1:y2, x1:x2] = 255
                    mascaras.append(m)
                return mascaras, 'ground_truth'
    if usar_yolo:
        try:
            from ultralytics import YOLO
            modelo = YOLO('yolov8n.pt')
            logger.info("  Máscara: YOLOv8n (clase car)")
            mascaras = []
            for img in imagenes_color:
                m = np.zeros((h, w), np.uint8)
                res = modelo(img, verbose=False)
                cajas = [b for b in res[0].boxes if int(b.cls[0]) == 2]
                if cajas:  # el auto más grande de la escena
                    b = max(cajas, key=lambda b: float((b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1])))
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    m[y1:y2, x1:x2] = 255
                else:
                    m[:] = 255
                mascaras.append(m)
            return mascaras, 'yolo'
        except ImportError:
            logger.warning("  ultralytics no instalado; se usa la imagen completa")
    logger.info("  Máscara: imagen completa (sin bbox Ground-Truth)")
    return [None] * len(imagenes_color), 'ninguna'


# =============================================================================
# 2-3. CARACTERÍSTICAS SIFT + FILTRO DE PUNTOS ESTÁTICOS
# =============================================================================

def crear_sift(sift_default=False):
    if sift_default:
        return cv2.SIFT_create()
    return cv2.SIFT_create(nfeatures=cfg.SIFT_NFEATURES,
                           contrastThreshold=cfg.SIFT_CONTRAST_THRESHOLD,
                           edgeThreshold=cfg.SIFT_EDGE_THRESHOLD)


def extraer_caracteristicas(grises, mascaras, sift):
    """Devuelve por imagen: dict(pts Nx2, des Nx128)."""
    feats = []
    for g, m in zip(grises, mascaras):
        kps, des = sift.detectAndCompute(g, m)
        if des is None or len(kps) == 0:
            feats.append({'pts': np.zeros((0, 2), np.float32), 'des': np.zeros((0, 128), np.float32)})
            continue
        des = des.astype(np.float32)
        if cfg.USAR_ROOTSIFT:
            des /= (np.abs(des).sum(axis=1, keepdims=True) + 1e-7)
            des = np.sqrt(des)
        feats.append({'pts': np.float32([k.pt for k in kps]), 'des': des})
    return feats


def _ratio_matches(des_a, des_b, ratio):
    """Ratio test de Lowe + verificación mutua. Devuelve array (k,2) de índices."""
    if len(des_a) < 2 or len(des_b) < 2:
        return np.zeros((0, 2), int)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ab = bf.knnMatch(des_a, des_b, k=2)
    ba = bf.knnMatch(des_b, des_a, k=1)
    mejor_ba = {m[0].queryIdx: m[0].trainIdx for m in ba if m}
    pares = [(m.queryIdx, m.trainIdx) for mn in ab if len(mn) == 2
             for m, n in [mn] if m.distance < ratio * n.distance and mejor_ba.get(m.trainIdx) == m.queryIdx]
    return np.array(pares, int).reshape(-1, 2)


def filtrar_estaticos(feats):
    """
    Con la cámara fija y el objeto girando, un keypoint que reaparece en la
    misma posición (± UMBRAL_ESTATICO_PX) varias fotos después es fondo/piso
    dentro del bbox. Esos puntos "dicen" que no hubo movimiento y contaminan
    la estimación de pose; se eliminan.
    """
    n = len(feats)
    salto = cfg.SALTO_ESTATICO
    total_removidos = 0
    estaticos = [np.zeros(len(f['pts']), bool) for f in feats]
    for i in range(n):
        for j in (i - salto, i + salto):
            if 0 <= j < n:
                mm = _ratio_matches(feats[i]['des'], feats[j]['des'], cfg.LOWE_RATIO)
                if len(mm) == 0:
                    continue
                d = np.linalg.norm(feats[i]['pts'][mm[:, 0]] - feats[j]['pts'][mm[:, 1]], axis=1)
                estaticos[i][mm[d < cfg.UMBRAL_ESTATICO_PX, 0]] = True
    for i in range(n):
        keep = ~estaticos[i]
        total_removidos += int((~keep).sum())
        feats[i] = {'pts': feats[i]['pts'][keep], 'des': feats[i]['des'][keep]}
    return total_removidos


# =============================================================================
# 4-6. MATCHING MULTI-VISTA, VERIFICACIÓN Y TRACKS
# =============================================================================

def _verificar_par(fa, fb):
    """Ratio test + verificación geométrica con matriz fundamental (RANSAC)."""
    mm = _ratio_matches(fa['des'], fb['des'], cfg.LOWE_RATIO)
    if len(mm) < cfg.MIN_INLIERS_PAR:
        return None
    F, inl = cv2.findFundamentalMat(fa['pts'][mm[:, 0]], fb['pts'][mm[:, 1]],
                                    cv2.FM_RANSAC, cfg.RANSAC_F_UMBRAL, 0.999)
    if F is None or inl is None:
        return None
    inl = inl.ravel().astype(bool)
    return mm[inl] if inl.sum() >= cfg.MIN_INLIERS_PAR else None


def emparejar_secuencia(feats):
    """Empareja cada imagen con las VENTANA_MATCHING siguientes (pares secuenciales)."""
    n = len(feats)
    pares = {}
    for i in range(n):
        for d in range(1, cfg.VENTANA_MATCHING + 1):
            if i + d < n:
                mm = _verificar_par(feats[i], feats[i + d])
                if mm is not None:
                    pares[(i, i + d)] = mm
    return pares


def detectar_cierre_lazo(feats):
    """
    Detección de cierre de lazo por similitud de imágenes: para cada una de las
    primeras VENTANA_CIERRE imágenes 'a' se busca, en la segunda mitad de la
    secuencia, la imagen 'b' que mejor la empareja (máximo de inliers
    verificados). Esa imagen es la misma vista una vuelta después, así que
    b - a = número de imágenes por vuelta (N_vuelta). Con refinamiento
    sub-imagen (parábola sobre los inliers de b-1, b, b+1).

    Devuelve (N_vuelta o None, pares_cierre {(a,b): matches}).
    """
    n = len(feats)
    L = min(cfg.VENTANA_CIERRE, n)
    estimaciones, todos = [], {}
    for a in range(L):
        puntaje = {}
        for b in range(a + max(n // 2, cfg.VENTANA_MATCHING + 1), n):
            mm = _verificar_par(feats[a], feats[b])
            if mm is not None:
                todos[(a, b)] = mm
                puntaje[b] = len(mm)
        if not puntaje:
            continue
        b = max(puntaje, key=puntaje.get)
        if puntaje[b] < cfg.MIN_INLIERS_CIERRE:
            continue
        y0, y1, y2 = puntaje.get(b - 1, 0), puntaje[b], puntaje.get(b + 1, 0)
        den = y0 - 2 * y1 + y2
        delta = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        estimaciones.append((b + float(np.clip(delta, -0.5, 0.5)) - a, puntaje[b]))
    if len(estimaciones) < 2:
        return None, {}
    # Consenso: el auto es casi simétrico, así que pueden aparecer emparejamientos
    # falsos a media vuelta. Se elige el valor con mayor soporte (suma de inliers
    # de las estimaciones a ±2 imágenes) y se promedian solo las que lo apoyan.
    est = np.array([e for e, _ in estimaciones])
    pes = np.array([p for _, p in estimaciones], float)
    soporte = np.array([pes[np.abs(est - e) <= 2].sum() for e in est])
    centro = est[np.argmax(soporte)]
    sel = np.abs(est - centro) <= 2
    if sel.sum() < 2:
        return None, {}
    n_vuelta = float(np.sum(est[sel] * pes[sel]) / pes[sel].sum())
    pares = {k: v for k, v in todos.items() if abs((k[1] - k[0]) - n_vuelta) <= 3}
    return n_vuelta, pares


def construir_tracks(feats, pares):
    """
    Une las correspondencias verificadas en "tracks" (Union-Find): cada track
    es la lista de observaciones (imagen, keypoint) de un mismo punto físico.
    Los tracks con dos keypoints en la misma imagen son inconsistentes y se descartan.
    """
    offsets = np.cumsum([0] + [len(f['pts']) for f in feats])
    padre = np.arange(offsets[-1])

    def raiz(a):
        while padre[a] != a:
            padre[a] = padre[padre[a]]
            a = padre[a]
        return a

    for (i, j), mm in pares.items():
        for a, b in mm:
            ra, rb = raiz(offsets[i] + a), raiz(offsets[j] + b)
            if ra != rb:
                padre[rb] = ra

    grupos = {}
    for g in range(offsets[-1]):
        grupos.setdefault(raiz(g), []).append(g)

    tracks = []
    track_de = [np.full(len(f['pts']), -1, int) for f in feats]
    for miembros in grupos.values():
        if len(miembros) < 2:
            continue
        imgs = np.searchsorted(offsets, miembros, side='right') - 1
        if len(set(imgs.tolist())) != len(imgs):
            continue
        obs = [(int(im), int(g - offsets[im])) for im, g in zip(imgs, miembros)]
        tid = len(tracks)
        tracks.append(obs)
        for im, kp in obs:
            track_de[im][kp] = tid
    return tracks, track_de


# =============================================================================
# GEOMETRÍA: triangulación DLT multi-vista, reproyección, ángulos
# =============================================================================

def centro_camara(R, t):
    return -R.T @ t


def proyectar(K, R, t, X):
    """Proyecta puntos Nx3 -> (uv Nx2, profundidad N)."""
    Xc = (R @ X.T).T + t
    z = Xc[:, 2]
    uv = (K @ Xc.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    return uv, z


def triangular_dlt(Ps, uvs):
    """
    Direct Linear Transform multi-vista: para cada vista k se agregan las filas
    u*P3 - P1 y v*P3 - P2; la solución de A X = 0 es el vector singular de
    menor valor singular (SVD).
    """
    A = []
    for P, (u, v) in zip(Ps, uvs):
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.array(A))
    X = Vt[-1]
    if abs(X[3]) < 1e-12:
        return None
    return X[:3] / X[3]


def angulo_triangulacion_max(X, centros):
    """Máximo ángulo (grados) entre los rayos que observan X desde las cámaras."""
    rayos = X[None, :] - np.asarray(centros)
    rayos /= np.linalg.norm(rayos, axis=1, keepdims=True)
    cosenos = np.clip(rayos @ rayos.T, -1, 1)
    return float(np.degrees(np.arccos(cosenos.min())))


def angulo_rotacion(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


# =============================================================================
# 10. BUNDLE ADJUSTMENT (scipy.optimize.least_squares con Jacobiano disperso)
# =============================================================================

def _rotar(puntos, rvecs):
    """Rodrigues vectorizado: rota cada punto con su vector de rotación."""
    theta = np.linalg.norm(rvecs, axis=1)[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.nan_to_num(rvecs / theta)
    dot = np.sum(puntos * v, axis=1)[:, None]
    c, s = np.cos(theta), np.sin(theta)
    return c * puntos + s * np.cross(v, puntos) + dot * (1 - c) * v


def bundle_adjustment(rec, refinar_focal=False, max_nfev=60):
    """
    Minimiza el error de reproyección de TODAS las cámaras y puntos a la vez:
        min  sum_ij  rho( || x_ij - pi(K [R_i | t_i] X_j) ||^2 )
    La primera cámara queda fija (define el sistema de referencia).
    """
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    cam_ids = sorted(rec['camaras'])
    fija = rec['camara_ref']
    libres = [c for c in cam_ids if c != fija]
    idx_cam = {c: k for k, c in enumerate(libres)}
    pt_ids = [tid for tid in range(len(rec['tracks'])) if rec['tiene3d'][tid]]
    idx_pt = {tid: k for k, tid in enumerate(pt_ids)}
    if len(pt_ids) < 10 or not libres:
        return

    obs_c, obs_p, obs_uv = [], [], []
    for tid in pt_ids:
        for (im, kp) in rec['tracks'][tid]:
            if im in rec['camaras'] and (tid, im) not in rec['obs_malas']:
                obs_c.append(im)
                obs_p.append(idx_pt[tid])
                obs_uv.append(rec['feats'][im]['pts'][kp])
    obs_c = np.array(obs_c)
    obs_p = np.array(obs_p)
    obs_uv = np.array(obs_uv, float)
    es_fija = obs_c == fija
    obs_ci = np.array([idx_cam.get(c, -1) for c in obs_c])

    K = rec['K']
    cx, cy = K[0, 2], K[1, 2]
    R0, t0 = rec['camaras'][fija]
    rv0 = cv2.Rodrigues(R0)[0].ravel()
    n_c, n_p = len(libres), len(pt_ids)

    x_cams = np.hstack([np.hstack([cv2.Rodrigues(rec['camaras'][c][0])[0].ravel(), rec['camaras'][c][1]])
                        for c in libres])
    x_pts = rec['X'][pt_ids].ravel()
    x0 = np.hstack([x_cams, x_pts] + ([[K[0, 0]]] if refinar_focal else []))

    def residuos(x):
        cams = x[:6 * n_c].reshape(n_c, 6)
        pts = x[6 * n_c:6 * n_c + 3 * n_p].reshape(n_p, 3)
        f = x[-1] if refinar_focal else K[0, 0]
        rv = np.where(es_fija[:, None], rv0, cams[np.maximum(obs_ci, 0), :3])
        tv = np.where(es_fija[:, None], t0, cams[np.maximum(obs_ci, 0), 3:])
        p = _rotar(pts[obs_p], rv) + tv
        z = np.where(np.abs(p[:, 2]) < 1e-6, 1e-6, p[:, 2])
        u = f * p[:, 0] / z + cx
        v = f * p[:, 1] / z + cy
        return np.hstack([u - obs_uv[:, 0], v - obs_uv[:, 1]])

    m = len(obs_c)
    n_var = len(x0)
    A = lil_matrix((2 * m, n_var), dtype=int)
    filas = np.arange(m)
    libres_obs = ~es_fija
    for k in range(6):
        A[filas[libres_obs], 6 * obs_ci[libres_obs] + k] = 1
        A[m + filas[libres_obs], 6 * obs_ci[libres_obs] + k] = 1
    for k in range(3):
        A[filas, 6 * n_c + 3 * obs_p + k] = 1
        A[m + filas, 6 * n_c + 3 * obs_p + k] = 1
    if refinar_focal:
        A[:, n_var - 1] = 1

    res = least_squares(residuos, x0, jac_sparsity=A, x_scale='jac', method='trf',
                        loss=cfg.BA_LOSS, f_scale=cfg.BA_F_SCALE, max_nfev=max_nfev, verbose=0)
    x = res.x
    cams = x[:6 * n_c].reshape(n_c, 6)
    for c in libres:
        k = idx_cam[c]
        rec['camaras'][c] = (cv2.Rodrigues(cams[k, :3])[0], cams[k, 3:].copy())
    rec['X'][pt_ids] = x[6 * n_c:6 * n_c + 3 * n_p].reshape(n_p, 3)
    if refinar_focal:
        rec['K'] = np.array([[x[-1], 0, cx], [0, x[-1], cy], [0, 0, 1.0]])


def limpiar_observaciones(rec, umbral=None):
    """Descarta observaciones con error de reproyección alto y puntos sin soporte."""
    eliminados = 0
    for tid in np.where(rec['tiene3d'])[0]:
        X = rec['X'][tid]
        validas = 0
        centros = []
        for (im, kp) in rec['tracks'][tid]:
            if im not in rec['camaras'] or (tid, im) in rec['obs_malas']:
                continue
            R, t = rec['camaras'][im]
            uv, z = proyectar(rec['K'], R, t, X[None])
            err = np.linalg.norm(uv[0] - rec['feats'][im]['pts'][kp])
            if z[0] <= 0 or err > (umbral or cfg.ERROR_REPROYECCION_MAX):
                rec['obs_malas'].add((tid, im))
            else:
                validas += 1
                centros.append(centro_camara(R, t))
        if validas < 2 or angulo_triangulacion_max(X, centros) < cfg.ANGULO_TRIANGULACION_MIN:
            rec['tiene3d'][tid] = False
            eliminados += 1
    return eliminados


# =============================================================================
# 7-9. RECONSTRUCCIÓN INCREMENTAL
# =============================================================================

def inicializar(rec, pares):
    """
    Elige el par inicial entre las primeras imágenes: suficientes matches y
    paralaje (ángulo de triangulación) suficiente. Matriz Esencial ->
    recoverPose -> DLT. Solo aquí se usa la Matriz Esencial.
    """
    K = rec['K']
    n = len(rec['feats'])
    mejor = None
    for i in range(min(n, 12)):
        for j in range(i + 2, min(n, i + 8)):
            if (i, j) not in pares:
                continue
            mm = pares[(i, j)]
            p1 = rec['feats'][i]['pts'][mm[:, 0]].astype(np.float64)
            p2 = rec['feats'][j]['pts'][mm[:, 1]].astype(np.float64)
            E, msk = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0)
            if E is None or E.shape != (3, 3):
                continue
            _, R, t, msk = cv2.recoverPose(E, p1, p2, K, mask=msk)
            t = t.ravel()
            P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
            P2 = K @ np.hstack([R, t[:, None]])
            ok = msk.ravel() > 0
            if ok.sum() < 20:
                continue
            X4 = cv2.triangulatePoints(P1, P2, p1[ok].T, p2[ok].T)
            X = (X4[:3] / X4[3]).T
            C1, C2 = np.zeros(3), centro_camara(R, t)
            r1 = X - C1
            r2 = X - C2
            ang = np.degrees(np.arccos(np.clip(np.sum(r1 * r2, 1) /
                                               (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1)), -1, 1)))
            uv1, z1 = proyectar(K, np.eye(3), np.zeros(3), X)
            uv2, z2 = proyectar(K, R, t, X)
            err = np.maximum(np.linalg.norm(uv1 - p1[ok], axis=1), np.linalg.norm(uv2 - p2[ok], axis=1))
            validos = (z1 > 0) & (z2 > 0) & (err < cfg.ERROR_REPROYECCION_MAX) & (ang > cfg.ANGULO_TRIANGULACION_MIN)
            if validos.sum() < 20 or np.median(ang[validos]) < 3.0:
                continue
            score = validos.sum() * min(np.median(ang[validos]), 10.0)
            if mejor is None or score > mejor[0]:
                mejor = (score, i, j, R, t, mm[ok][validos], X[validos], np.median(ang[validos]))
    if mejor is None:
        return False
    _, i, j, R, t, mm, X, ang_med = mejor
    rec['camaras'][i] = (np.eye(3), np.zeros(3))
    rec['camaras'][j] = (R, t)
    rec['camara_ref'] = i
    rec['par_inicial'] = (i, j)
    for (a, b), Xk in zip(mm, X):
        tid = rec['track_de'][i][a]
        if tid >= 0 and rec['track_de'][j][b] == tid:
            rec['X'][tid] = Xk
            rec['tiene3d'][tid] = True
    logger.info(f"  Inicialización: par {i + 1}-{j + 1}, {int(rec['tiene3d'].sum())} puntos 3D, "
                f"paralaje mediano {ang_med:.1f}°")
    return True


def triangular_nuevos(rec, camara_nueva, umbral=None):
    """Triangula (DLT multi-vista) los tracks que ya tienen >= 2 cámaras registradas."""
    K = rec['K']
    nuevos = 0
    for kp, tid in enumerate(rec['track_de'][camara_nueva]):
        if tid < 0 or rec['tiene3d'][tid]:
            continue
        obs = [(im, k) for (im, k) in rec['tracks'][tid] if im in rec['camaras']]
        if len(obs) < 2:
            continue
        Ps = [K @ np.hstack([rec['camaras'][im][0], rec['camaras'][im][1][:, None]]) for im, _ in obs]
        uvs = [rec['feats'][im]['pts'][k] for im, k in obs]
        X = triangular_dlt(Ps, uvs)
        if X is None:
            continue
        centros = []
        valido = True
        for (im, k) in obs:
            R, t = rec['camaras'][im]
            uv, z = proyectar(K, R, t, X[None])
            if z[0] <= 0 or np.linalg.norm(uv[0] - rec['feats'][im]['pts'][k]) > (umbral or cfg.ERROR_REPROYECCION_MAX):
                valido = False
                break
            centros.append(centro_camara(R, t))
        if valido and angulo_triangulacion_max(X, centros) >= cfg.ANGULO_TRIANGULACION_MIN:
            rec['X'][tid] = X
            rec['tiene3d'][tid] = True
            nuevos += 1
    return nuevos


def registrar_con_pnp(rec, im):
    """
    Estima la pose ABSOLUTA de la cámara 'im' a partir de correspondencias
    2D (keypoints de 'im') - 3D (puntos de la nube global). La escala la
    heredan los puntos 3D existentes, por eso no hay deriva de escala.
    """
    obj, img = [], []
    for kp, tid in enumerate(rec['track_de'][im]):
        if tid >= 0 and rec['tiene3d'][tid]:
            obj.append(rec['X'][tid])
            img.append(rec['feats'][im]['pts'][kp])
    if len(obj) < cfg.MIN_CORRESPONDENCIAS_PNP:
        return False, len(obj), 0
    obj = np.array(obj, np.float64)
    img = np.array(img, np.float64)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, rec['K'], None, iterationsCount=2000,
                                             reprojectionError=cfg.PNP_UMBRAL_RANSAC, confidence=0.999,
                                             flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < cfg.MIN_INLIERS_PNP:
        return False, len(obj), 0 if inl is None else len(inl)
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], rec['K'], None, rvec, tvec)
    rec['camaras'][im] = (cv2.Rodrigues(rvec)[0], tvec.ravel())
    return True, len(obj), len(inl)


def reconstruir(feats, pares, tracks, track_de, K, usar_ba=True):
    """Fase 1: cadena incremental (solo pares secuenciales, sin cierre de lazo)."""
    rec = {'feats': feats, 'tracks': tracks, 'track_de': track_de, 'K': K.copy(),
           'camaras': {}, 'X': np.zeros((len(tracks), 3)), 'tiene3d': np.zeros(len(tracks), bool),
           'obs_malas': set(), 'camara_ref': None, 'log_registro': []}
    if not inicializar(rec, pares):
        return None
    registrar_incremental(rec, usar_ba)
    if usar_ba:
        logger.info("  Bundle Adjustment global (cadena abierta)...")
        bundle_adjustment(rec, refinar_focal=False, max_nfev=100)
        limpiar_observaciones(rec)
    return rec


def registrar_incremental(rec, usar_ba=True, max_camaras=None):
    """Registra con PnP todas las cámaras posibles y triangula los puntos nuevos."""
    n = len(rec['feats'])
    track_de = rec['track_de']
    fallidas = set()
    desde_ultimo_ba = 0
    while True:
        # Siguiente cámara: la no registrada con más correspondencias 2D-3D
        candidatas = []
        for im in range(n):
            if im in rec['camaras'] or im in fallidas:
                continue
            tids = track_de[im][track_de[im] >= 0]
            candidatas.append((int(rec['tiene3d'][tids].sum()), im))
        if not candidatas or (max_camaras and len(rec['camaras']) >= max_camaras):
            break
        candidatas.sort(reverse=True)
        n_corr, im = candidatas[0]
        if n_corr < cfg.MIN_CORRESPONDENCIAS_PNP:
            break
        ok, n_corr, n_inl = registrar_con_pnp(rec, im)
        if not ok:
            fallidas.add(im)
            logger.info(f"  PnP no pudo registrar imagen {im + 1} ({n_corr} corresp., {n_inl} inliers)")
            continue
        fallidas.clear()  # la nube creció: reintentar las fallidas más adelante
        nuevos = triangular_nuevos(rec, im)
        rec['log_registro'].append((im, n_corr, n_inl, nuevos))
        logger.info(f"  [PnP] imagen {im + 1:3d}: {n_corr:4d} corresp. 2D-3D, {n_inl:4d} inliers, "
                    f"+{nuevos} puntos | cámaras {len(rec['camaras'])}/{n}")
        desde_ultimo_ba += 1
        if usar_ba and desde_ultimo_ba >= cfg.BA_CADA_N_CAMARAS:
            bundle_adjustment(rec, refinar_focal=False, max_nfev=30)
            limpiar_observaciones(rec)
            desde_ultimo_ba = 0


def _rotacion_eje(eje, ang_rad):
    return cv2.Rodrigues(np.asarray(eje, float) * ang_rad)[0]


def cerrar_lazo(rec, pares_cierre, tracks_todos, track_de_todos, usar_ba=True):
    """
    Fase 2: corrección de la deriva rotacional con el cierre de lazo.

    La cadena incremental gira a una "velocidad" ligeramente errónea (ambigüedad
    bas-relief: con perspectiva débil, un giro mayor con un objeto más plano
    produce casi las mismas imágenes). Al final de la vuelta, las imágenes
    vuelven a ver lo mismo que las primeras: si se registran con PnP contra los
    puntos 3D del INICIO, se conoce su ángulo verdadero (360° + φ). La razón
    entre el ángulo verdadero y el acumulado por la cadena corrige el giro de
    todas las cámaras (el error se reparte uniformemente), luego se
    re-triangula todo incluyendo los tracks de cierre y se hace BA global.
    """
    if not pares_cierre or len(rec['camaras']) < 10:
        return None
    tray = analizar_trayectoria(rec)
    ids = tray['ids']
    az = dict(zip(ids, tray['azimut']))
    sentido = 1.0 if np.polyfit(ids, tray['azimut'], 1)[0] > 0 else -1.0
    ref = ids[0]

    def azimut_de(C):
        q = C - tray['centro3d']
        return np.degrees(np.arctan2(q @ tray['e2'], q @ tray['e1']))

    razones = []
    finales = sorted({b for (_, b) in pares_cierre})
    for b in finales:
        if b not in rec['camaras']:
            continue
        obj, img = [], []
        for (a, bb), mm in pares_cierre.items():
            if bb != b or a not in rec['camaras']:
                continue
            for ka, kb in mm:
                tid = rec['track_de'][a][ka]
                if tid >= 0 and rec['tiene3d'][tid] and rec['track_de'][b][kb] != tid:
                    obj.append(rec['X'][tid])
                    img.append(rec['feats'][b]['pts'][kb])
        if len(obj) < cfg.MIN_CORRESPONDENCIAS_PNP:
            continue
        obj, img = np.array(obj, float), np.array(img, float)
        ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, rec['K'], None, iterationsCount=2000,
                                             reprojectionError=cfg.PNP_UMBRAL_RANSAC, confidence=0.999,
                                             flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < cfg.MIN_INLIERS_PNP:
            continue
        C_lazo = centro_camara(cv2.Rodrigues(rv)[0], tv.ravel())
        # ángulo "verdadero" de b respecto a la cámara de referencia: 360° + φ
        phi = sentido * (azimut_de(C_lazo) - azimut_de(tray['centros'][0]))
        phi = (phi + 180.0) % 360.0 - 180.0
        acumulado = sentido * (az[b] - az[ref])
        if acumulado > 180:
            razones.append((360.0 + phi) / acumulado)
    if len(razones) < 2:
        logger.info("  Cierre de lazo: no se pudo registrar el final contra el inicio")
        return None
    s = float(np.median(razones))
    logger.info(f"  Cierre de lazo: {len(razones)} imágenes finales registradas contra el inicio; "
                f"factor de corrección del giro = {s:.3f} (deriva de {100 * (1 / s - 1):+.1f}%)")

    # Rotar cada cámara alrededor del eje de giro para repartir la corrección
    eje, c = tray['normal'], tray['centro3d']
    for im in ids:
        delta = np.radians((s - 1.0) * (az[im] - az[ref]))  # nuevo_az - az
        Q = _rotacion_eje(eje, delta)
        R, t = rec['camaras'][im]
        C = centro_camara(R, t)
        C_n = c + Q @ (C - c)
        R_n = R @ Q.T
        rec['camaras'][im] = (R_n, -R_n @ C_n)

    # Re-triangular con TODOS los tracks (incluye los de cierre de lazo)
    rec['tracks'], rec['track_de'] = tracks_todos, track_de_todos
    rec['X'] = np.zeros((len(tracks_todos), 3))
    rec['tiene3d'] = np.zeros(len(tracks_todos), bool)
    rec['obs_malas'] = set()
    for im in ids:
        triangular_nuevos(rec, im)
    logger.info(f"  Re-triangulación con cierre de lazo: {int(rec['tiene3d'].sum())} puntos")
    registrar_incremental(rec, usar_ba)  # por si alguna cámara quedó sin registrar
    return s


# =============================================================================
# 9b. MODELO DE MOVIMIENTO CIRCULAR (plataforma giratoria, Fitzgibbon et al. 1998)
# =============================================================================
#   La cámara está FIJA y el objeto gira un ángulo θ_i alrededor de un eje a:
#       X_cam_i = R_c · Rot(a, θ_i) · X + t_c
#   Cada imagen tiene entonces 1 solo grado de libertad (θ_i) en vez de 6:
#   la estimación no puede "invertir" el sentido de giro ni desviarse del círculo.

def _rot(a, theta):
    return cv2.Rodrigues(np.asarray(a, float) * theta)[0]


def poses_desde_circular(rec):
    c = rec['circ']
    for im, th in c['theta'].items():
        rec['camaras'][im] = (c['Rc'] @ _rot(c['eje'], th), c['tc'].copy())


def convertir_a_circular(rec):
    """Ajusta el modelo de plataforma giratoria a las cámaras de la cadena inicial."""
    ids = sorted(rec['camaras'])
    ref = rec['camara_ref']
    R_ref, t_ref = rec['camaras'][ref]
    rv = np.array([cv2.Rodrigues(R_ref.T @ rec['camaras'][i][0])[0].ravel() for i in ids])
    _, _, Vt = np.linalg.svd(rv)
    a = Vt[0] / np.linalg.norm(Vt[0])
    th = rv @ a
    if np.polyfit(ids, th, 1)[0] < 0:
        a, th = -a, -th
    # punto p del eje:  t_i - t_ref = R_c (I - Rot_i) p   (mínimos cuadrados)
    A = np.vstack([R_ref @ (np.eye(3) - _rot(a, t)) for t in th])
    b = np.hstack([rec['camaras'][i][1] - t_ref for i in ids])
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    rec['X'] = rec['X'] - p
    rec['circ'] = {'Rc': R_ref.copy(), 'tc': R_ref @ p + t_ref, 'eje': a,
                   'theta': {i: float(t) for i, t in zip(ids, th)}}
    poses_desde_circular(rec)
    paso = np.degrees(np.median(np.diff(th)))
    logger.info(f"  Modelo circular ajustado con {len(ids)} cámaras: paso mediano {paso:.2f}°/imagen")


def _proyectar_circular(rec, thetas, X):
    """Proyección de X (Nx3) para varios ángulos (G,) -> uv (G,N,2), z (G,N)."""
    c, K = rec['circ'], rec['K']
    G, N = len(thetas), len(X)
    rv = np.repeat(np.outer(thetas, c['eje']), N, axis=0)
    P = _rotar(np.tile(X, (G, 1)), rv) @ c['Rc'].T + c['tc']
    z = P[:, 2]
    uv = (P[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None]) * K[0, 0] + K[:2, 2]
    return uv.reshape(G, N, 2), z.reshape(G, N)


def _correspondencias_2d3d(rec, im):
    obj, img = [], []
    for kp, tid in enumerate(rec['track_de'][im]):
        if tid >= 0 and rec['tiene3d'][tid]:
            obj.append(rec['X'][tid])
            img.append(rec['feats'][im]['pts'][kp])
    return np.array(obj, float).reshape(-1, 3), np.array(img, float).reshape(-1, 2)


def estimar_theta(rec, obj, img, centro, ventana_grados, paso_grados=0.25):
    """
    Búsqueda exhaustiva 1-D del ángulo θ que maximiza los inliers de
    reproyección (equivalente a un RANSAC de 1 grado de libertad) y refinamiento
    continuo sobre los inliers.
    """
    from scipy.optimize import minimize_scalar
    grilla = centro + np.radians(np.arange(-ventana_grados, ventana_grados + 1e-9, paso_grados))
    uv, z = _proyectar_circular(rec, grilla, obj)
    err = np.linalg.norm(uv - img[None], axis=2)
    err = np.where(z > 0, err, 1e6)
    inl = (err < cfg.PNP_UMBRAL_RANSAC).sum(1)
    costo = np.minimum(err, cfg.PNP_UMBRAL_RANSAC).mean(1)
    k = int(np.lexsort((costo, -inl))[0])
    th0 = grilla[k]
    mask = err[k] < cfg.PNP_UMBRAL_RANSAC
    if mask.sum() < 3:
        return th0, int(mask.sum())

    def f(t):
        u, _ = _proyectar_circular(rec, np.array([t]), obj[mask])
        return float(np.sum((u[0] - img[mask]) ** 2))
    r = minimize_scalar(f, bounds=(th0 - np.radians(paso_grados), th0 + np.radians(paso_grados)),
                        method='bounded')
    return float(r.x), int(mask.sum())


def registrar_incremental_circular(rec, usar_ba=True):
    n = len(rec['feats'])
    th = rec['circ']['theta']
    fallidas = set()
    desde_ultimo_ba = 0
    while True:
        candidatas = []
        for im in range(n):
            if im in th or im in fallidas:
                continue
            tids = rec['track_de'][im][rec['track_de'][im] >= 0]
            candidatas.append((int(rec['tiene3d'][tids].sum()), im))
        if not candidatas:
            break
        candidatas.sort(reverse=True)
        n_corr, im = candidatas[0]
        if n_corr < cfg.MIN_CORRESPONDENCIAS_CIRCULAR:
            break
        reg = np.array(sorted(th))
        paso = rec['circ']['omega']
        j = int(reg[np.argmin(np.abs(reg - im))])
        pred = th[j] + (im - j) * paso
        obj, img = _correspondencias_2d3d(rec, im)
        theta, n_inl = estimar_theta(rec, obj, img, pred, cfg.VENTANA_BUSQUEDA_THETA)
        if n_inl < cfg.MIN_INLIERS_CIRCULAR:
            fallidas.add(im)
            logger.info(f"  [circular] no se pudo registrar imagen {im + 1} ({len(obj)} corresp., {n_inl} inliers)")
            continue
        fallidas.clear()
        th[im] = theta
        poses_desde_circular(rec)
        nuevos = triangular_nuevos(rec, im)
        logger.info(f"  [circular] imagen {im + 1:3d}: theta={np.degrees(theta):7.2f}°  {len(obj):4d} corresp., "
                    f"{n_inl:4d} inliers, +{nuevos} puntos | cámaras {len(th)}/{n}")
        desde_ultimo_ba += 1
        if usar_ba and desde_ultimo_ba >= cfg.BA_CADA_N_CAMARAS:
            bundle_adjustment_circular(rec, refinar_focal=False, max_nfev=30)
            limpiar_observaciones(rec)
            desde_ultimo_ba = 0


def bundle_adjustment_circular(rec, refinar_focal=False, max_nfev=60):
    """
    Bundle Adjustment con el modelo de plataforma giratoria. Parámetros:
    R_c, t_c, eje a, un ángulo θ_i por imagen (θ_ref fijo), focal y puntos 3D.
    """
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    c, K = rec['circ'], rec['K']
    ref = rec['camara_ref']
    cam_ids = sorted(c['theta'])
    libres = [i for i in cam_ids if i != ref]
    idx_th = {im: k for k, im in enumerate(libres)}
    pt_ids = [tid for tid in range(len(rec['tracks'])) if rec['tiene3d'][tid]]
    idx_pt = {tid: k for k, tid in enumerate(pt_ids)}
    if len(pt_ids) < 10 or not libres:
        return
    oc, op, ouv = [], [], []
    for tid in pt_ids:
        for (im, kp) in rec['tracks'][tid]:
            if im in c['theta'] and (tid, im) not in rec['obs_malas']:
                oc.append(im)
                op.append(idx_pt[tid])
                ouv.append(rec['feats'][im]['pts'][kp])
    oc, op, ouv = np.array(oc), np.array(op), np.array(ouv, float)
    oth = np.array([idx_th.get(im, -1) for im in oc])
    n_g, n_t, n_p = 9, len(libres), len(pt_ids)
    cx, cy = K[0, 2], K[1, 2]
    x0 = np.hstack([cv2.Rodrigues(c['Rc'])[0].ravel(), c['tc'], c['eje'],
                    [c['theta'][i] for i in libres], rec['X'][pt_ids].ravel()] +
                   ([[K[0, 0]]] if refinar_focal else []))

    def desempacar(x):
        rc, tc, a = x[0:3], x[3:6], x[6:9] / np.linalg.norm(x[6:9])
        th = x[n_g:n_g + n_t]
        pts = x[n_g + n_t:n_g + n_t + 3 * n_p].reshape(n_p, 3)
        f = x[-1] if refinar_focal else K[0, 0]
        return rc, tc, a, th, pts, f

    def residuos(x):
        rc, tc, a, th, pts, f = desempacar(x)
        tho = np.where(oth >= 0, th[np.maximum(oth, 0)], 0.0)
        P = _rotar(pts[op], np.outer(tho, a))
        P = _rotar(P, np.tile(rc, (len(P), 1))) + tc
        z = np.where(np.abs(P[:, 2]) < 1e-6, 1e-6, P[:, 2])
        return np.hstack([f * P[:, 0] / z + cx - ouv[:, 0], f * P[:, 1] / z + cy - ouv[:, 1]])

    # Prior de velocidad angular constante (suavidad): w·(θ_{i+1} - 2θ_i + θ_{i-1}) en grados
    triples = [(i - 1, i, i + 1) for i in cam_ids if i - 1 in c['theta'] and i + 1 in c['theta']]
    w_prior = cfg.PESO_SUAVIDAD_GIRO
    if w_prior <= 0:
        triples = []
    tri_idx = np.array([[idx_th.get(j, -1) for j in t] for t in triples], int).reshape(-1, 3)

    def residuos_total(x):
        r = residuos(x)
        if not len(tri_idx):
            return r
        th = x[n_g:n_g + n_t]
        thv = np.where(tri_idx >= 0, th[np.maximum(tri_idx, 0)], 0.0)
        return np.hstack([r, w_prior * np.degrees(thv[:, 0] - 2 * thv[:, 1] + thv[:, 2])])

    m = len(oc)
    nv = len(x0)
    A = lil_matrix((2 * m + len(tri_idx), nv), dtype=int)
    A[:2 * m, 0:n_g] = 1
    for k_t, t in enumerate(tri_idx):
        for col in t:
            if col >= 0:
                A[2 * m + k_t, n_g + col] = 1
    filas = np.arange(m)
    lib = oth >= 0
    A[filas[lib], n_g + oth[lib]] = 1
    A[m + filas[lib], n_g + oth[lib]] = 1
    for k in range(3):
        A[filas, n_g + n_t + 3 * op + k] = 1
        A[m + filas, n_g + n_t + 3 * op + k] = 1
    if refinar_focal:
        A[:2 * m, nv - 1] = 1
    res = least_squares(residuos_total, x0, jac_sparsity=A, x_scale='jac', method='trf',
                        loss=cfg.BA_LOSS, f_scale=cfg.BA_F_SCALE, max_nfev=max_nfev, verbose=0)
    rc, tc, a, th, pts, f = desempacar(res.x)
    c['Rc'], c['tc'], c['eje'] = cv2.Rodrigues(rc)[0], tc.copy(), a.copy()
    for im in libres:
        c['theta'][im] = float(th[idx_th[im]])
    rec['X'][pt_ids] = pts
    if refinar_focal:
        rec['K'] = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    poses_desde_circular(rec)


def reconstruir_circular(feats, pares_seq, tracks_seq, track_de_seq, K, usar_ba,
                         n_vuelta, tracks_todos, track_de_todos):
    """
    1) Cadena general corta (Matriz Esencial + PnP + DLT) con las primeras cámaras.
    2) Ajuste del modelo de plataforma giratoria a esas cámaras.
    3) Si se detectó el cierre de lazo, la velocidad angular es ω = 360°/N_vuelta
       (en vez de la velocidad que "cree" la cadena, afectada por la deriva).
    4) Registro del resto de imágenes estimando solo θ_i (búsqueda 1-D alrededor de la predicción).
    5) Bundle Adjustment circular (con tracks de cierre de lazo) y refinamiento de focal.
    """
    rec = {'feats': feats, 'tracks': tracks_seq, 'track_de': track_de_seq, 'K': K.copy(),
           'camaras': {}, 'X': np.zeros((len(tracks_seq), 3)), 'tiene3d': np.zeros(len(tracks_seq), bool),
           'obs_malas': set(), 'camara_ref': None, 'log_registro': []}
    if not inicializar(rec, pares_seq):
        return None
    registrar_incremental(rec, usar_ba=False, max_camaras=cfg.CAMARAS_INICIALES_CIRCULAR)
    if len(rec['camaras']) < 4:
        return None
    bundle_adjustment(rec, refinar_focal=False, max_nfev=100)
    limpiar_observaciones(rec)
    convertir_a_circular(rec)
    c = rec['circ']
    ids = sorted(c['theta'])
    omega_cadena = float(np.polyfit(ids, [c['theta'][i] for i in ids], 1)[0])
    ref = rec['camara_ref']
    if n_vuelta and usar_ba:
        # Con el cierre de lazo se conoce ω = 360°/N_vuelta. Todas las imágenes se
        # inicializan con velocidad angular constante θ_i = ω·(i - ref) (sin
        # acumular errores imagen a imagen) y el Bundle Adjustment refina cada θ_i,
        # el eje, la cámara, la focal y los puntos con TODOS los tracks a la vez.
        c['omega'] = 2 * np.pi / n_vuelta
        rec['deriva_cadena_pct'] = float(100 * (omega_cadena / c['omega'] - 1))
        logger.info(f"  Velocidad angular: cadena {np.degrees(omega_cadena):.2f}°/img -> "
                    f"cierre de lazo {np.degrees(c['omega']):.2f}°/img "
                    f"(deriva de la cadena {100 * (omega_cadena / c['omega'] - 1):+.1f}%)")
        n = len(feats)
        c['theta'] = {im: c['omega'] * (im - ref) for im in range(n)}
        rec['tracks'], rec['track_de'] = tracks_todos, track_de_todos
        rec['obs_malas'] = set()
        poses_desde_circular(rec)
        for umbral in cfg.UMBRALES_REFINAMIENTO_CIRCULAR:
            rec['X'] = np.zeros((len(tracks_todos), 3))
            rec['tiene3d'] = np.zeros(len(tracks_todos), bool)
            rec['obs_malas'] = set()
            for im in range(n):
                triangular_nuevos(rec, im, umbral=umbral)
            bundle_adjustment_circular(rec, refinar_focal=False, max_nfev=50)
            limpiar_observaciones(rec, umbral=umbral)
            logger.info(f"  Refinamiento global (umbral {umbral:.0f}px): {int(rec['tiene3d'].sum())} puntos")
        # retirar imágenes sin observaciones suficientes
        for im in range(n):
            n_obs = sum(1 for kp, tid in enumerate(rec['track_de'][im])
                        if tid >= 0 and rec['tiene3d'][tid] and (tid, im) not in rec['obs_malas'])
            if n_obs < cfg.MIN_INLIERS_CIRCULAR:
                del c['theta'][im]
                rec['camaras'].pop(im, None)
        logger.info("  Bundle Adjustment circular final (con refinamiento de focal)...")
        for _ in range(2):
            bundle_adjustment_circular(rec, refinar_focal=cfg.BA_REFINAR_FOCAL, max_nfev=100)
            limpiar_observaciones(rec)
        return rec

    # Sin cierre de lazo: registro incremental imagen a imagen (búsqueda 1-D de θ)
    c['omega'] = omega_cadena
    logger.info(f"  Sin cierre de lazo: velocidad angular de la cadena {np.degrees(omega_cadena):.2f}°/img")
    if usar_ba:
        bundle_adjustment_circular(rec, refinar_focal=False, max_nfev=60)
        limpiar_observaciones(rec)
    registrar_incremental_circular(rec, usar_ba)
    if usar_ba:
        logger.info("  Bundle Adjustment circular final (con refinamiento de focal)...")
        for _ in range(2):
            bundle_adjustment_circular(rec, refinar_focal=cfg.BA_REFINAR_FOCAL, max_nfev=100)
            limpiar_observaciones(rec)
    return rec


def ajuste_final(rec):
    logger.info("  Bundle Adjustment global final (con refinamiento de focal)...")
    for _ in range(2):
        bundle_adjustment(rec, refinar_focal=cfg.BA_REFINAR_FOCAL, max_nfev=100)
        limpiar_observaciones(rec)


# =============================================================================
# 11. EVALUACIÓN CONTRA GROUND-TRUTH Y ALINEACIÓN
# =============================================================================

def error_reproyeccion(rec):
    errs = []
    for tid in np.where(rec['tiene3d'])[0]:
        for (im, kp) in rec['tracks'][tid]:
            if im in rec['camaras'] and (tid, im) not in rec['obs_malas']:
                R, t = rec['camaras'][im]
                uv, _ = proyectar(rec['K'], R, t, rec['X'][tid][None])
                errs.append(np.linalg.norm(uv[0] - rec['feats'][im]['pts'][kp]))
    errs = np.array(errs)
    return float(np.sqrt(np.mean(errs ** 2))) if len(errs) else float('nan'), len(errs)


def analizar_trayectoria(rec):
    """
    En el sistema del objeto, la cámara recorre un círculo. Se ajusta un plano
    (SVD) y un círculo (mínimos cuadrados) a los centros de cámara y se mide el
    azimut de cada cámara sobre ese círculo.
    """
    ids = sorted(rec['camaras'])
    C = np.array([centro_camara(*rec['camaras'][i]) for i in ids])
    centroide = C.mean(0)
    _, _, Vt = np.linalg.svd(C - centroide)
    normal = Vt[2]
    # orientar la normal hacia "arriba" de las cámaras (eje -y de la imagen)
    arriba = np.mean([-rec['camaras'][i][0].T @ np.array([0, 1.0, 0]) for i in ids], axis=0)
    if normal @ arriba < 0:
        normal = -normal
    e1 = Vt[0]
    e2 = np.cross(normal, e1)
    q = np.stack([(C - centroide) @ e1, (C - centroide) @ e2], 1)
    # ajuste algebraico de círculo (Kasa): x²+y² + D x + E y + F = 0
    A = np.hstack([q, np.ones((len(q), 1))])
    b = -(q ** 2).sum(1)
    D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]
    centro2d = np.array([-D / 2, -E / 2])
    radio_fit = np.sqrt(max(centro2d @ centro2d - F, 1e-12))
    radios = np.linalg.norm(q - centro2d, axis=1)
    centro3d = centroide + centro2d[0] * e1 + centro2d[1] * e2
    planaridad = np.abs((C - centroide) @ normal)
    az = np.degrees(np.unwrap(np.arctan2(q[:, 1] - centro2d[1], q[:, 0] - centro2d[0])))
    return {'ids': ids, 'centros': C, 'normal': normal, 'centro3d': centro3d, 'e1': e1, 'e2': e2,
            'radio': float(radio_fit), 'redondez': float(np.std(radios) / np.mean(radios)),
            'planaridad': float(np.sqrt(np.mean(planaridad ** 2)) / radio_fit), 'azimut': az}


def evaluar(rec, gt, n_imagenes):
    tray = analizar_trayectoria(rec)
    rmse, n_obs = error_reproyeccion(rec)
    metr = {
        'imagenes': n_imagenes,
        'camaras_registradas': len(rec['camaras']),
        'porcentaje_registradas': 100.0 * len(rec['camaras']) / n_imagenes,
        'puntos_3d': int(rec['tiene3d'].sum()),
        'observaciones': n_obs,
        'longitud_media_track': n_obs / max(int(rec['tiene3d'].sum()), 1),
        'rmse_reproyeccion_px': rmse,
        'focal_px': float(rec['K'][0, 0]),
        'redondez_trayectoria': tray['redondez'],
        'planaridad_trayectoria': tray['planaridad'],
    }
    if gt:
        ids = np.array(tray['ids'])
        paso = 360.0 / (gt['imagen_360'] - 1)
        az_gt = ids * paso
        az = tray['azimut']
        est = az - az[0]
        if np.polyfit(ids, est, 1)[0] < 0:
            est = -est
        gt_rel = az_gt - az_gt[0]
        # el origen del ángulo es arbitrario: se elimina el desfase constante (mediana)
        desfase = float(np.median(est - gt_rel))
        est = est - desfase
        err = np.abs(est - gt_rel)
        metr.update({
            'paso_gt_grados': paso,
            'error_azimut_medio_grados': float(err.mean()),
            'error_azimut_mediano_grados': float(np.median(err)),
            'error_azimut_max_grados': float(err.max()),
        })
        # ángulo recorrido en UNA vuelta: promedio de est[k + N360] - est[k]
        n360 = gt['imagen_360'] - 1
        pos = {int(i): k for k, i in enumerate(ids)}
        vueltas = [est[pos[i + n360]] - est[pos[i]] for i in ids if i + n360 in pos]
        if vueltas:
            metr.update({
                'angulo_vuelta_estimado_grados': float(np.mean(vueltas)),
                'error_cierre_angular_grados': float(abs(np.mean(vueltas) - 360.0)),
            })
        i360 = gt['imagen_360'] - 1
        if i360 in rec['camaras'] and 0 in rec['camaras']:
            C0 = centro_camara(*rec['camaras'][0])
            C360 = centro_camara(*rec['camaras'][i360])
            metr['error_cierre_posicion_rel'] = float(np.linalg.norm(C360 - C0) / tray['radio'])
        tray['azimut_est'] = est
        tray['azimut_gt'] = gt_rel
    return metr, tray


# =============================================================================
# SALIDAS: figuras, PLY, métricas
# =============================================================================

def alinear(rec, tray):
    """Sistema de referencia visual: origen en el eje de giro, Z = eje de giro."""
    Rw = np.stack([tray['e1'], tray['e2'], tray['normal']])
    ids = np.where(rec['tiene3d'])[0]
    P = (rec['X'][ids] - tray['centro3d']) @ Rw.T / tray['radio']
    C = (tray['centros'] - tray['centro3d']) @ Rw.T / tray['radio']
    return ids, P, C


def colores_puntos(rec, ids, imagenes_color):
    col = []
    for tid in ids:
        im, kp = next(((im, kp) for im, kp in rec['tracks'][tid] if im in rec['camaras']), rec['tracks'][tid][0])
        u, v = rec['feats'][im]['pts'][kp]
        b, g, r = imagenes_color[im][int(round(v)) % imagenes_color[im].shape[0],
                                     int(round(u)) % imagenes_color[im].shape[1]]
        col.append((r, g, b))
    return np.array(col, np.uint8).reshape(-1, 3)


def guardar_ply(ruta, P, col):
    with open(ruta, 'w') as f:
        f.write('ply\nformat ascii 1.0\n')
        f.write(f'element vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n')
        f.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p, c in zip(P, col):
            f.write(f'{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]}\n')


def guardar_figuras(rec, tray, metr, nombre, carpeta, imagenes_color, mostrar=False):
    import matplotlib
    if not mostrar:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ids, P, C = alinear(rec, tray)
    col = colores_puntos(rec, ids, imagenes_color)
    # recorte visual: puntos dentro del círculo de cámaras (el objeto está dentro)
    dentro = np.linalg.norm(P[:, :2], axis=1) < 0.95
    dentro &= np.abs(P[:, 2]) < 1.0
    if dentro.sum() < 0.5 * len(P):
        # pocas cámaras / arco corto: el círculo no es fiable; recorte robusto por percentiles
        lo_, hi_ = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
        dentro = np.all((P >= lo_) & (P <= hi_), axis=1)
    if dentro.sum() < 3:
        logger.warning("  Muy pocos puntos para graficar")
        return
    if cfg.GUARDAR_PLY:
        guardar_ply(os.path.join(carpeta, 'nube_puntos.ply'), P[dentro], col[dentro])

    # orientar el objeto: eje largo (PCA en el plano de giro) sobre X
    Pd, cd = P[dentro], col[dentro] / 255.0
    if len(Pd) > 10:
        _, _, Vt = np.linalg.svd(Pd[:, :2] - Pd[:, :2].mean(0))
        ang = np.arctan2(Vt[0, 1], Vt[0, 0])
        Rz = np.array([[np.cos(-ang), -np.sin(-ang), 0], [np.sin(-ang), np.cos(-ang), 0], [0, 0, 1]])
        Pd, C = Pd @ Rz.T, C @ Rz.T
    lo, hi = np.percentile(Pd, 1, axis=0), np.percentile(Pd, 99, axis=0)
    margen = 0.15 * (hi - lo).max()
    lo, hi = lo - margen, hi + margen

    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(221, projection='3d')
    ax.scatter(Pd[:, 0], Pd[:, 1], Pd[:, 2], c=cd, s=cfg.MARKER_SIZE)
    ax.plot(C[:, 0], C[:, 1], C[:, 2], 'r.-', ms=3, lw=0.8, label='cámaras')
    ax.scatter(*C[0], c='k', s=40, marker='^', label='cámara inicial')
    lim = 1.05
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z (eje de giro)')
    ax.set_title(f'{nombre}: nube 3D + trayectoria de cámaras')
    ax.legend(loc='upper left', fontsize=8)

    vistas = [(222, 0, 1, 'Vista superior (X-Y)'), (223, 0, 2, 'Vista lateral (X-Z)'),
              (224, 1, 2, 'Vista frontal (Y-Z)')]
    for pos, i, j, titulo in vistas:
        a2 = fig.add_subplot(pos)
        a2.scatter(Pd[:, i], Pd[:, j], c=cd, s=cfg.MARKER_SIZE + 1)
        a2.set_xlim(lo[i], hi[i]); a2.set_ylim(lo[j], hi[j])
        a2.set_aspect('equal'); a2.grid(alpha=0.3); a2.set_title(titulo)
    ax2 = fig.axes[1]
    txt = (f"cámaras {metr['camaras_registradas']}/{metr['imagenes']}  |  puntos {len(Pd)}\n"
           f"RMSE reproyección {metr['rmse_reproyeccion_px']:.2f} px")
    if 'error_azimut_medio_grados' in metr:
        txt += f"\nerror azimut medio {metr['error_azimut_medio_grados']:.2f}°"
    if 'angulo_vuelta_estimado_grados' in metr:
        txt += f"  |  vuelta {metr['angulo_vuelta_estimado_grados']:.1f}° (GT 360°)"
    ax2.text(0.02, 0.02, txt, transform=ax2.transAxes, fontsize=9,
             bbox=dict(facecolor='white', alpha=0.8))
    plt.tight_layout()
    plt.savefig(os.path.join(carpeta, 'reconstruccion_3d.png'), dpi=cfg.FIG_DPI)
    if mostrar:
        plt.show()
    plt.close(fig)

    if 'azimut_est' in tray:
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        idx = np.array(tray['ids']) + 1
        ax[0].plot(idx, tray['azimut_gt'], 'k--', label='Ground-Truth')
        ax[0].plot(idx, tray['azimut_est'], 'b.-', ms=4, label='Estimado (Tesis III)')
        ax[0].set_xlabel('imagen'); ax[0].set_ylabel('ángulo de giro acumulado (°)')
        ax[0].legend(); ax[0].grid(alpha=0.3); ax[0].set_title(f'{nombre}: ángulo de giro')
        ax[1].plot(idx, tray['azimut_est'] - tray['azimut_gt'], 'r.-', ms=4)
        ax[1].axhline(0, color='k', lw=0.8)
        ax[1].set_xlabel('imagen'); ax[1].set_ylabel('error (°)'); ax[1].grid(alpha=0.3)
        ax[1].set_title('Error de ángulo por imagen')
        plt.tight_layout()
        plt.savefig(os.path.join(carpeta, 'trayectoria_vs_gt.png'), dpi=cfg.FIG_DPI)
        plt.close(fig)


def guardar_match_inicial(rec, imagenes_color, pares, carpeta):
    i, j = rec['par_inicial']
    mm = pares[(i, j)]
    kp1 = [cv2.KeyPoint(float(x), float(y), 3) for x, y in rec['feats'][i]['pts']]
    kp2 = [cv2.KeyPoint(float(x), float(y), 3) for x, y in rec['feats'][j]['pts']]
    dm = [cv2.DMatch(int(a), int(b), 0) for a, b in mm]
    vis = cv2.drawMatches(imagenes_color[i], kp1, imagenes_color[j], kp2, dm, None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(os.path.join(carpeta, f'match_inicial_{i + 1:03d}_{j + 1:03d}.jpg'), vis)


# =============================================================================
# PROGRAMA PRINCIPAL
# =============================================================================

def procesar_secuencia(seq, meta, args):
    t0 = time.time()
    logger.info('=' * 70)
    logger.info(f"SECUENCIA {seq['nombre']} ({len(seq['imagenes'])} imágenes)")
    imagenes = [cv2.imread(p) for p in seq['imagenes']]
    if any(im is None for im in imagenes):
        logger.error("  No se pudieron leer todas las imágenes")
        return None
    grises = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imagenes]
    h, w = grises[0].shape
    f0 = (args.focal if args.focal else cfg.FOCAL_INICIAL) * w
    K = np.array([[f0, 0, w / 2], [0, f0, h / 2], [0, 0, 1.0]])

    mascaras, tipo_mascara = construir_mascaras(seq, imagenes, args.yolo)
    feats = extraer_caracteristicas(grises, mascaras, crear_sift(args.sift_default))
    kp_total = sum(len(f['pts']) for f in feats)
    removidos = filtrar_estaticos(feats) if (cfg.FILTRAR_ESTATICOS and not args.sin_filtro_estaticos) else 0
    logger.info(f"  SIFT: {kp_total / len(feats):.0f} keypoints/imagen; "
                f"estáticos eliminados: {removidos} ({100.0 * removidos / max(kp_total, 1):.1f}%)")

    pares_seq = emparejar_secuencia(feats)
    tracks_seq, track_de_seq = construir_tracks(feats, pares_seq)
    n_vuelta, pares_cierre = (None, {}) if args.sin_lazo else detectar_cierre_lazo(feats)
    n_cierre = len(pares_cierre)
    logger.info(f"  Pares verificados: {len(pares_seq)} secuenciales + {n_cierre} de cierre de lazo; "
                f"tracks: {len(tracks_seq)}, longitud media {np.mean([len(t) for t in tracks_seq]):.2f}")
    if n_vuelta:
        logger.info(f"  Cierre de lazo detectado: la vista inicial reaparece cada {n_vuelta:.2f} imágenes")
    tracks_all, track_de_all = construir_tracks(feats, {**pares_seq, **pares_cierre})

    usar_ba = not args.sin_ba
    modelo = args.modelo or cfg.MODELO_MOVIMIENTO
    if modelo == 'auto':
        modelo = 'circular' if seq['num_epfl'] is not None else 'general'
    factor = None
    if modelo == 'circular':
        logger.info("  Modelo de movimiento: CIRCULAR (plataforma giratoria)")
        rec = reconstruir_circular(feats, pares_seq, tracks_seq, track_de_seq, K, usar_ba,
                                   n_vuelta, tracks_all, track_de_all)
    else:
        logger.info("  Modelo de movimiento: GENERAL (6 grados de libertad por cámara)")
        rec = reconstruir(feats, pares_seq, tracks_seq, track_de_seq, K, usar_ba=usar_ba)
        if rec is not None and pares_cierre:
            factor = cerrar_lazo(rec, pares_cierre, tracks_all, track_de_all, usar_ba=usar_ba)
        if rec is not None and usar_ba:
            ajuste_final(rec)
    if rec is None or len(rec['camaras']) < 3:
        logger.error("  No se pudo reconstruir la secuencia")
        return None

    gt = meta.get(seq['num_epfl']) if (meta and seq['num_epfl'] is not None) else None
    metr, tray = evaluar(rec, gt, len(imagenes))
    metr.update({'secuencia': seq['nombre'], 'mascara': tipo_mascara,
                 'keypoints_por_imagen': kp_total / len(feats),
                 'porcentaje_estaticos': 100.0 * removidos / max(kp_total, 1),
                 'pares_cierre_lazo': n_cierre,
                 'modelo_movimiento': modelo, 'imagenes_por_vuelta_detectadas': n_vuelta,
                 'deriva_cadena_inicial_pct': rec.get('deriva_cadena_pct'),
                 'factor_correccion_giro': factor, 'tiempo_s': time.time() - t0})

    if modelo == 'circular':  # por construcción la trayectoria es un círculo exacto
        metr.pop('redondez_trayectoria', None)
        metr.pop('planaridad_trayectoria', None)
        metr.pop('factor_correccion_giro', None)
    carpeta = os.path.join(args.salida, seq['nombre'])
    os.makedirs(carpeta, exist_ok=True)
    guardar_figuras(rec, tray, metr, seq['nombre'], carpeta, imagenes, args.mostrar)
    guardar_match_inicial(rec, imagenes, pares_seq, carpeta)
    with open(os.path.join(carpeta, 'metricas.json'), 'w', encoding='utf-8') as f:
        json.dump(metr, f, indent=2, ensure_ascii=False)

    resumen = (f"  RESULTADO: {metr['camaras_registradas']}/{metr['imagenes']} cámaras, "
               f"{metr['puntos_3d']} puntos, RMSE {metr['rmse_reproyeccion_px']:.2f}px, f={metr['focal_px']:.0f}px")
    if 'error_azimut_medio_grados' in metr:
        resumen += f", error azimut {metr['error_azimut_medio_grados']:.2f}°"
    if 'angulo_vuelta_estimado_grados' in metr:
        resumen += f", vuelta {metr['angulo_vuelta_estimado_grados']:.1f}° (GT 360°)"
    logger.info(resumen + f" [{metr['tiempo_s']:.0f}s]")
    return metr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('entrada')
    ap.add_argument('--secuencias', type=int, nargs='*')
    ap.add_argument('--sin-ba', action='store_true')
    ap.add_argument('--sin-lazo', action='store_true')
    ap.add_argument('--sin-filtro-estaticos', action='store_true')
    ap.add_argument('--modelo', choices=['auto', 'circular', 'general'], default=None)
    ap.add_argument('--sift-default', action='store_true')
    ap.add_argument('--yolo', action='store_true')
    ap.add_argument('--mostrar', action='store_true')
    ap.add_argument('--salida', default=cfg.OUTPUT_DIR)
    ap.add_argument('--focal', type=float, default=None, help='focal inicial como fracción del ancho')
    args = ap.parse_args()

    if not os.path.exists(args.entrada):
        logger.error(f"La ruta no existe: {args.entrada}")
        sys.exit(1)
    secuencias = descubrir_secuencias(args.entrada)
    if args.secuencias:
        secuencias = [s for s in secuencias if s['num_epfl'] in args.secuencias]
    if not secuencias:
        logger.error("No se encontraron secuencias de imágenes")
        sys.exit(1)

    ruta_meta = _buscar_archivo('tripod-seq.txt', [args.entrada, os.path.dirname(os.path.normpath(args.entrada))])
    meta = leer_meta_epfl(ruta_meta) if ruta_meta else None
    os.makedirs(args.salida, exist_ok=True)

    resultados = []
    for seq in secuencias:
        try:
            m = procesar_secuencia(seq, meta, args)
            if m:
                resultados.append(m)
        except Exception as e:
            logger.exception(f"Error procesando {seq['nombre']}: {e}")

    if resultados:
        claves = list(dict.fromkeys(k for r in resultados for k in r))
        ruta_csv = os.path.join(args.salida, 'resumen_metricas.csv')
        existentes = {}
        if os.path.exists(ruta_csv):  # conservar secuencias de corridas anteriores
            with open(ruta_csv, encoding='utf-8') as f:
                for fila in csv.DictReader(f):
                    existentes[fila['secuencia']] = fila
                    claves += [k for k in fila if k not in claves]
        for r in resultados:
            existentes[r['secuencia']] = r
        with open(ruta_csv, 'w', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=claves)
            wr.writeheader()
            for k in sorted(existentes):
                wr.writerow(existentes[k])
        logger.info(f"Resumen guardado en {ruta_csv}")
    logger.info(f"PROCESO COMPLETADO: {len(resultados)}/{len(secuencias)} secuencias reconstruidas")


if __name__ == '__main__':
    main()
