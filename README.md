# Tesis III: Reconstrucción 3D de 360° a partir de secuencias de imágenes con SIFT

Reconstrucción tridimensional de objetos con geometría multivista clásica: SIFT, Matriz Esencial,
PnP, triangulación DLT y Bundle Adjustment. No usa redes neuronales; YOLO es opcional.

**Dataset**: [EPFL GIMS08 - Multi-View Car Dataset](https://www.epfl.ch/labs/cvlab/data/data-pose-index-php/)
(20 autos fotografiados sobre una plataforma giratoria, 75–170 imágenes por secuencia).

> El diagnóstico completo de los problemas de Tesis II y sus soluciones está en
> [`docs/PROBLEMAS_Y_SOLUCIONES_TESIS3.md`](docs/PROBLEMAS_Y_SOLUCIONES_TESIS3.md).

---

## Inicio rápido

```bash
pip install -r requirements.txt          # numpy, opencv-python, scipy, matplotlib

# Todas las secuencias del dataset EPFL
python reconstruction_3d_main.py datasets/epfl_gims08/epfl-gims08/tripod-seq

# Algunas secuencias
python reconstruction_3d_main.py datasets/epfl_gims08/epfl-gims08/tripod-seq --secuencias 1 20

# Carpeta con subcarpetas de imágenes (images/tripod_seq_XX/001.jpg ...)
python reconstruction_3d_main.py images/

# Secuencia propia (sin bbox ni Ground-Truth): modo de movimiento general
python reconstruction_3d_main.py Img_prueba/Kirby
```

### Salidas (`evidencias_tesis3/<secuencia>/`)

| Archivo | Contenido |
|---------|-----------|
| `reconstruccion_3d.png` | Nube 3D con trayectoria de cámaras y vistas superior, lateral y frontal |
| `trayectoria_vs_gt.png` | Ángulo de giro estimado contra el Ground-Truth y error por imagen |
| `nube_puntos.ply` | Nube con colores (se abre en MeshLab o CloudCompare) |
| `metricas.json` | Métricas de la secuencia |
| `match_inicial_XXX_YYY.jpg` | Correspondencias del par inicial |
| `../resumen_metricas.csv` | Métricas de todas las secuencias |

---

## Pipeline (Tesis III)

```
Imágenes 360°
  1. Máscara del objeto ............ bbox Ground-Truth (o YOLOv8n con --yolo)
  2. SIFT ajustado + RootSIFT ...... contrastThreshold=0.02, edgeThreshold=15
  3. Filtro de puntos estáticos .... elimina el fondo que no gira con el auto
  4. Matching multi-vista .......... ratio de Lowe + verificación mutua + matriz F (RANSAC)
  5. Tracks (Union-Find) ........... un punto físico seguido en muchas imágenes
  6. Cierre de lazo ................ detecta cuántas imágenes tiene una vuelta (N)
  7. Inicialización ................ Matriz Esencial + recoverPose + DLT (par con paralaje suficiente)
  8. Cadena corta con PnP .......... 10 cámaras (solvePnPRansac + refinamiento LM)
  9. Modelo de plataforma giratoria  X_cam = R_c · Rot(a, θ_i) · X + t_c  (1 grado de libertad por imagen)
 10. θ_i = ω·i, ω = 360°/N ......... + triangulación DLT multi-vista con filtros
 11. Bundle Adjustment global ...... θ_i, eje, cámara, focal y puntos (scipy, Jacobiano disperso)
  -> Nube 3D cerrada + métricas contra Ground-Truth
```

Para secuencias tomadas a mano (`--modelo general`, que es el valor por defecto fuera del EPFL) se usa
SfM incremental con PnP en todas las cámaras, corrección por cierre de lazo y Bundle Adjustment general.

### Opciones

| Opción | Efecto |
|--------|--------|
| `--secuencias N ...` | Procesa solo esas secuencias del EPFL |
| `--modelo auto/circular/general` | Modelo de movimiento (por defecto `auto`) |
| `--sin-lazo` | Desactiva el cierre de lazo (ablación) |
| `--sift-default` | SIFT con parámetros por defecto (ablación) |
| `--sin-filtro-estaticos` | No elimina los puntos estáticos (ablación) |
| `--sin-ba` | Sin Bundle Adjustment (ablación) |
| `--focal F` | Focal inicial como fracción del ancho (por defecto 1.0) |
| `--yolo` | Máscara con YOLOv8n cuando no hay bbox |
| `--mostrar` | Abre las figuras |
| `--salida DIR` | Carpeta de salida |

Todos los parámetros están documentados en `config_reconstruction.py`.

---

## Scripts auxiliares

| Script | Uso |
|--------|-----|
| `scripts/evaluar_baseline_tesis2.py <ruta> [--con-mascara]` | Mide el pipeline de Tesis II con las mismas métricas (comparación del Cap. 6) |
| `scripts/demo_error_acumulacion.py` | Demuestra con datos sintéticos el error de la fórmula de acumulación de Tesis II |
| `scripts/data_filtrer.py` | Organiza el dataset EPFL en carpetas por secuencia |
| `scripts/apply_sift_images.py` | Visualiza matches SIFT entre pares |
| `baseline_tesis2/` | Copia íntegra del pipeline de Tesis II (antes) |
| `experiments_archive/` | Versiones anteriores (Tesis I/II, primera versión con PnP) |

---

## Evolución del proyecto

| Fase | Alcance | Resultado |
|------|---------|-----------|
| Tesis I | 3 fotos, prueba de concepto | Triangulación básica |
| Tesis II | Dataset EPFL, segmentación con YOLO / bbox Ground-Truth | Menos ruido, pero deformación tubular |
| Tesis III | Corrección de la acumulación de poses, tracks, PnP, cierre de lazo, modelo circular, Bundle Adjustment | Vuelta cerrada en las 20 secuencias |

## Referencias

- Lowe (2004), *Distinctive Image Features from Scale-Invariant Keypoints*, IJCV.
- Hartley y Zisserman (2004), *Multiple View Geometry in Computer Vision*.
- Fitzgibbon, Cross y Zisserman (1998), *Automatic 3D Model Construction for Turn-Table Sequences*.
- Triggs et al. (2000), *Bundle Adjustment — A Modern Synthesis*.
- Schönberger y Frahm (2016), *Structure-from-Motion Revisited*.
- Özuysal, Lepetit y Fua (2009), *Pose Estimation for Category Specific Multiview Object Localization* (dataset EPFL GIMS08).
