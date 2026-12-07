"""
Configuración del pipeline de reconstrucción 3D (Tesis III).

Todos los parámetros que usa reconstruction_3d_main.py están aquí, para poder
ajustarlos sin tocar el código. Cada parámetro indica qué problema resuelve.
"""

# ============================================================================
# 1. EXTRACCIÓN DE CARACTERÍSTICAS (SIFT)
# ============================================================================

# contrastThreshold: umbral de contraste de SIFT (OpenCV por defecto = 0.04).
# Un valor menor retiene keypoints en zonas de poco contraste (pintura lisa).
SIFT_CONTRAST_THRESHOLD = 0.02

# edgeThreshold: umbral de "borde" de SIFT (OpenCV por defecto = 10).
# Un valor mayor deja pasar más puntos sobre contornos alargados.
SIFT_EDGE_THRESHOLD = 15

# Número máximo de keypoints por imagen (0 = sin límite).
SIFT_NFEATURES = 0

# RootSIFT (Arandjelovic & Zisserman, 2012): normalización L1 + raíz cuadrada
# del descriptor. Mejora el matching sin costo adicional.
USAR_ROOTSIFT = True

# ============================================================================
# 2. MATCHING Y VERIFICACIÓN GEOMÉTRICA
# ============================================================================

# Ratio test de Lowe.
LOWE_RATIO = 0.75

# Cada imagen se empareja con las VENTANA_MATCHING imágenes siguientes
# (no solo con la inmediata). Esto permite tracks largos (un mismo punto
# visto en muchas fotos), que es lo que necesita PnP.
VENTANA_MATCHING = 6

# Detección de cierre de lazo: las últimas VENTANA_CIERRE imágenes se
# emparejan contra las primeras VENTANA_CIERRE. Solo se aceptan los pares
# que pasan la verificación geométrica.
VENTANA_CIERRE = 15

# Umbral (px) de RANSAC para la matriz fundamental en la verificación.
RANSAC_F_UMBRAL = 1.5

# Mínimo de inliers para aceptar un par de imágenes como "conectado".
MIN_INLIERS_PAR = 15

# ============================================================================
# 3. FILTRO DE PUNTOS ESTÁTICOS (fondo dentro del bbox)
# ============================================================================

# La cámara del dataset está fija y el auto gira sobre una plataforma.
# Un keypoint que aparece en la MISMA posición en una imagen lejana
# (SALTO_ESTATICO fotos después) pertenece al fondo/piso, no al auto.
FILTRAR_ESTATICOS = True
SALTO_ESTATICO = 5
UMBRAL_ESTATICO_PX = 1.5

# ============================================================================
# 4. RECONSTRUCCIÓN INCREMENTAL (Matriz Esencial -> PnP -> DLT)
# ============================================================================

# Focal inicial como fracción del ancho de imagen (f = FOCAL_INICIAL * ancho).
# Se refina después con Bundle Adjustment.
FOCAL_INICIAL = 1.0

# Ángulo de triangulación mínimo (grados) para aceptar un punto 3D.
# Evita puntos con paralaje casi nulo (los que "se van al infinito").
ANGULO_TRIANGULACION_MIN = 2.0

# Error de reproyección máximo (px) para aceptar un punto/observación.
ERROR_REPROYECCION_MAX = 4.0

# PnP: mínimo de correspondencias 2D-3D e inliers para registrar una cámara.
MIN_CORRESPONDENCIAS_PNP = 12
MIN_INLIERS_PNP = 10
PNP_UMBRAL_RANSAC = 4.0

# ============================================================================
# 5. BUNDLE ADJUSTMENT
# ============================================================================

USAR_BUNDLE_ADJUSTMENT = True

# Cada cuántas cámaras registradas se hace un BA intermedio.
BA_CADA_N_CAMARAS = 8

# Refinar la focal en el BA final (auto-calibración).
BA_REFINAR_FOCAL = True

# Pérdida robusta (Huber) y su escala en píxeles.
BA_LOSS = 'huber'
BA_F_SCALE = 2.0

# ============================================================================
# 6. SALIDA Y VISUALIZACIÓN
# ============================================================================

OUTPUT_DIR = 'evidencias_tesis3'
FIG_DPI = 200
MARKER_SIZE = 2
COLORMAP = 'viridis'
GUARDAR_PLY = True

# ============================================================================
# 7. MODELO DE MOVIMIENTO
# ============================================================================

# 'circular': plataforma giratoria (cámara fija, objeto gira sobre un eje).
#             Cada imagen tiene 1 grado de libertad (ángulo θ). Es el caso
#             del dataset EPFL GIMS08.
# 'general' : movimiento libre de cámara (6 grados de libertad por imagen),
#             p.ej. fotos tomadas a mano alrededor del objeto.
# 'auto'    : 'circular' para secuencias del EPFL, 'general' para el resto.
MODELO_MOVIMIENTO = 'auto'

# Cámaras que se reconstruyen con el método general antes de ajustar el
# modelo circular (cadena corta = poca deriva).
CAMARAS_INICIALES_CIRCULAR = 10

# Registro circular: ventana de búsqueda de θ alrededor de la predicción (°)
VENTANA_BUSQUEDA_THETA = 3.0
MIN_CORRESPONDENCIAS_CIRCULAR = 6
MIN_INLIERS_CIRCULAR = 5

# Cierre de lazo: mínimo de inliers para aceptar que una imagen del final es
# la misma vista que una del inicio.
MIN_INLIERS_CIERRE = 20

# Prior de velocidad angular constante de la plataforma (suavidad de θ_i).
# Peso del residuo w·(θ_{i+1} - 2θ_i + θ_{i-1}) [px por grado]. 0 = desactivado.
PESO_SUAVIDAD_GIRO = 2.0

# Refinamiento global del modelo circular: umbrales de reproyección (px)
# sucesivos (de permisivo a estricto) para triangular + Bundle Adjustment.
UMBRALES_REFINAMIENTO_CIRCULAR = (20.0, 8.0, 4.0)
