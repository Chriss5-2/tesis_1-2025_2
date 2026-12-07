# Problemas del pipeline anterior, su origen y su solución (Tesis III)

Documento de apoyo para la sustentación. Cada problema sigue el mismo orden:
**qué se observaba → de dónde viene (origen matemático) → evidencia → solución → dónde está en el código**.

Todas las cifras se obtuvieron con los scripts del repositorio sobre las 20 secuencias del
dataset EPFL GIMS08 (ver sección final para reproducirlas).

---

## Resumen en una tabla

| # | Problema | Origen | Solución |
|---|----------|--------|----------|
| 1 | La nube 3D se estiraba en forma de "tubo" | **Error en la fórmula de acumulación de poses** (se usaba la pose mundo→cámara como si fuera cámara→mundo) | Poses absolutas en una sola convención; nunca se encadenan poses relativas a mano |
| 2 | Diagnóstico de "deriva de escala" por traslación unitaria | Se analizó el movimiento desde la cámara fija y no desde el sistema del auto | Re-diagnóstico: en el sistema del auto la cámara recorre un círculo |
| 3 | Puntos del fondo dentro del bbox | La cámara está fija: el fondo no se mueve entre imágenes | Filtro de puntos estáticos |
| 4 | PnP "fallaba" cada 3–5 imágenes | Seguimiento solo entre imágenes consecutivas + reinicio del sistema de coordenadas | Matching multi-vista, tracks (Union-Find) y nube global única |
| 5 | Correspondencias erróneas | Solo ratio test, sin verificación geométrica | Verificación mutua + matriz fundamental con RANSAC + RootSIFT |
| 6 | Puntos "al infinito" (Z > 800) | Triangulación con paralaje casi nulo y sin filtros | Par inicial con paralaje suficiente + DLT multi-vista con filtros |
| 7 | Aun con 1–6 corregidos, la vuelta no cerraba | **Deriva rotacional por la ambigüedad bas-relief** | Cierre de lazo + modelo de plataforma giratoria + Bundle Adjustment global |
| 8 | Focal desconocida | El dataset no trae calibración | f = ancho de imagen, refinada en el Bundle Adjustment |
| 9 | No había forma de medir el resultado | Solo comparación visual | Métricas contra el Ground-Truth de `tripod-seq.txt` |

---

## Problema 1. Error en la fórmula de acumulación de poses (la causa real del "tubo")

### Qué se observaba
En Tesis II la nube empezaba con la forma del frente del auto, pero a medida que avanzaba la
secuencia se abría y se estiraba sin cerrar (la "deformación tubular", con Z > 800).

### Origen
`cv2.recoverPose(E, pts1, pts2, K)` devuelve `(R, t)` que transforman un punto **del sistema de la
cámara 1 al de la cámara 2**:

$$X_{c2} = R\,X_{c1} + t$$

Es decir, `[R | t]` es una pose **mundo→cámara** (si la cámara 1 es el mundo). El script de Tesis II
la acumulaba así:

```python
points_global = R_acc @ pts_3d + t_acc     # usa [R_acc | t_acc] como cámara→mundo
t_acc = t_acc + R_acc @ t                  # pero suma t (mundo→cámara)
R_acc = R_acc @ R                          # y compone R en vez de Rᵀ
```

Para llevar puntos de la cámara *i* al mundo se necesita la transformación **inversa**
(cámara→mundo): rotación $R^T$ y centro de cámara $C = -R^T t$. La fórmula correcta es:

$$C_{i+1} = C_i + R^{wc}_i\,(-R^T t), \qquad R^{wc}_{i+1} = R^{wc}_i\,R^T, \qquad X_{mundo} = R^{wc}_i\,X_{c_i} + C_i$$

Al mezclar convenciones, cada par de imágenes coloca sus puntos 3D en un lugar distinto del
espacio: el mismo punto físico del auto aparece desplazado en cada par.

### Evidencia
`scripts/demo_error_acumulacion.py` simula 72 cámaras en círculo con **datos perfectos, sin ruido**,
calcula las poses relativas exactas con la convención de `recoverPose` y acumula con ambas fórmulas
(figura `evidencias_tesis3/demo_error_acumulacion.png`):

| Fórmula | Dispersión de un mismo punto en los 72 pares |
|---------|---------------------------------------------|
| Tesis II | **7.25** unidades (el objeto mide ~2) |
| Corregida | 2 × 10⁻¹⁴ (error numérico) |

Con datos perfectos la fórmula de Tesis II ya forma un anillo de puntos repetidos alrededor del
objeto. Con datos reales (rotaciones con ruido) ese anillo se abre en espiral: el "tubo".
**No era un problema de SIFT ni de ruido: era la fórmula.**

### Solución
El nuevo pipeline **no encadena poses relativas**. Todas las cámaras se expresan con una sola
convención, la de OpenCV: pose absoluta mundo→cámara $P_i = K[R_i\,|\,t_i]$, centro $C_i=-R_i^T t_i$.
- La primera pareja (Matriz Esencial) define el mundo: $P_1 = K[I|0]$, $P_2 = K[R|t]$.
- Cada cámara nueva se obtiene con PnP, que devuelve directamente la pose absoluta respecto a la nube global.
- Los puntos se triangulan con las matrices de proyección absolutas, así que ya están en el sistema del mundo.

**Código:** `reconstruction_3d_main.py` → `inicializar()`, `registrar_con_pnp()`, `triangular_nuevos()`.

---

## Problema 2. El diagnóstico de "deriva de escala por traslación unitaria" era incompleto

### Qué se decía
"Como la cámara está fija, la traslación real es casi nula; `recoverPose` la fuerza a 1 y la suma de
unos estira el modelo".

### Origen del malentendido
En el dataset la cámara está fija y **el auto gira** sobre una plataforma. Para la reconstrucción solo
importan los puntos del auto (por eso se enmascara), así que el movimiento que hay que estimar es el de
la cámara **vista desde el auto**: la cámara recorre un círculo alrededor del auto. La traslación entre
dos imágenes no es nula: es la cuerda del círculo, $2r\sin(\Delta\theta/2)$.

Si la plataforma gira a velocidad constante, esa cuerda mide lo mismo en todos los pares. Normalizar
$\|t\| = 1$ en cada par multiplica todo por la misma constante, y eso no deforma la reconstrucción.

### Lo que sí es cierto
La escala sí se rompe cuando la reconstrucción se **reinicia** con un sistema de coordenadas nuevo
(problema 4): cada tramo queda con su propia escala. PnP resuelve eso porque hereda la escala de los
puntos 3D ya existentes. Pero la deriva que realmente impedía cerrar la vuelta es **rotacional**
(problema 7), no de escala.

---

## Problema 3. Puntos del fondo dentro del bounding box

### Origen
El bbox Ground-Truth es un rectángulo: además del auto incluye piso, pared y parte de la plataforma.
Como la **cámara está fija**, esos puntos del fondo aparecen exactamente en la misma posición en todas
las imágenes. Para la geometría epipolar son puntos que "dicen" que no hubo movimiento, y contaminan la
matriz esencial y el PnP.

### Evidencia
Entre el 14% y el 22% de los matches dentro del bbox tenían desplazamiento menor a 1 píxel
(secuencias 01 y 20).

### Solución
Filtro de puntos estáticos: cada imagen se empareja con la imagen 5 posiciones más adelante (≥ 15° de
giro). Un keypoint que reaparece en la misma posición (± 1.5 px) es fondo y se descarta. Sobre los
puntos del auto no tiene efecto, porque con 15° de giro se desplazan decenas de píxeles.

**Código:** `filtrar_estaticos()`; parámetros `SALTO_ESTATICO`, `UMBRAL_ESTATICO_PX`.

---

## Problema 4. PnP fallaba cada pocas imágenes y la nube quedaba fragmentada

### Qué se observaba (log de Tesis II, secuencia 20)
```
Inicialización (Par 0-1) completada. Puntos: 45
PnP falló en 4-5: pocos puntos 3D-2D (7).
Intentando inicializar/recuperar en par 5-6 ...
...  (15 reinicializaciones en 75 imágenes)
```

### Origen
Dos fallas de diseño en `experiments_archive/reconstruction_3d_yolo.py`:

1. **Seguimiento solo entre imágenes consecutivas.** El diccionario `track_3d` guardaba únicamente los
   puntos de la imagen anterior. Un punto 3D sobrevivía solo si se volvía a emparejar en **cada** par
   consecutivo. Con 70–100 matches por par, en 3–5 imágenes quedaban menos de 10 y PnP no tenía datos.
   El diagnóstico de Tesis II atribuyó esto a "SIFT no extrae suficientes puntos". En realidad los
   puntos existían; el seguimiento los perdía.
2. **Reinicio del sistema de coordenadas.** Al perder el seguimiento se hacía
   `P_mats[i-1] = K[I|0]`: un sistema de coordenadas nuevo, con su propia escala, pero los puntos se
   agregaban a la **misma** nube. El resultado eran 16 fragmentos superpuestos en sistemas
   distintos, no una reconstrucción.

### Solución
- **Matching multi-vista:** cada imagen se empareja con las 6 siguientes, no solo con la inmediata.
- **Tracks con Union-Find:** todas las correspondencias verificadas se unen en tracks. Un track es la
  lista de observaciones (imagen, keypoint) de un mismo punto físico. Un punto puede seguirse aunque
  falle en un par intermedio.
- **Nube global única:** jamás se reinicia el sistema de coordenadas. Si una imagen no puede
  registrarse, se reintenta cuando la nube haya crecido.

**Código:** `emparejar_secuencia()`, `construir_tracks()`, `registrar_incremental()`.

---

## Problema 5. Correspondencias erróneas sin verificación geométrica

### Origen
Solo se usaba el ratio test de Lowe. Superficies repetitivas (llantas, ventanas, simetría del auto)
generan matches que pasan el ratio test pero son geométricamente imposibles.

### Solución
1. **RootSIFT** (Arandjelović y Zisserman, 2012): normalización L1 y raíz cuadrada del descriptor
   (distancia de Hellinger). Mejora el matching sin costo adicional.
2. **Verificación mutua:** A→B debe coincidir con B→A.
3. **Matriz fundamental con RANSAC:** solo se aceptan matches que cumplen $x'^T F x = 0$ (≤ 1.5 px).

**Código:** `_ratio_matches()`, `_verificar_par()`.

---

## Problema 6. Puntos que "se van al infinito"

### Origen
Con 5° de giro entre imágenes consecutivas, los rayos de las dos cámaras son casi paralelos. Un error
de 1 píxel se convierte en un error enorme de profundidad: el punto sale disparado a Z → ∞. Además no
se comprobaba que el punto quedara delante de las cámaras ni su error de reproyección.

### Solución
- **Par inicial con paralaje suficiente:** entre las primeras imágenes se elige el par con más puntos
  válidos y paralaje mediano ≥ 3° (en la secuencia 20 se eligió 12–14, unos 10° de giro).
- **DLT multi-vista:** cada punto se triangula con **todas** sus observaciones registradas (2 filas de
  $AX=0$ por vista; solución por SVD), no solo con dos.
- **Filtros:** profundidad positiva en todas las vistas, error de reproyección ≤ 4 px y ángulo de
  triangulación ≥ 2°.

**Código:** `inicializar()`, `triangular_dlt()`, `triangular_nuevos()`, `limpiar_observaciones()`.

---

## Problema 7. Deriva rotacional: la ambigüedad bas-relief (el problema de fondo)

### Qué se observaba
Con los problemas 1–6 corregidos (SfM incremental general con PnP + Bundle Adjustment), la
reconstrucción mejoraba mucho pero **la vuelta seguía sin cerrar bien**. En la secuencia 20, la cadena
incremental estimaba **5.82° por imagen cuando el valor real es 5.07°** (+15%). En otras secuencias la
cadena llegaba a invertir el sentido de giro.

### Origen
Con imágenes pequeñas (376×250), un campo de visión moderado y giros de 3–5° por imagen, la proyección
es casi afín (perspectiva débil). En ese régimen existe la **ambigüedad bas-relief** (Belhumeur,
Kriegman y Yuille, 1999): *un giro más grande con un objeto más "plano"* produce casi las mismas imágenes
que *un giro más pequeño con un objeto más profundo*. El error de reproyección casi no distingue entre
las dos soluciones, así que cada par elige una con un pequeño sesgo.

En una cadena incremental ese sesgo se **acumula**: PnP registra la siguiente cámara contra puntos 3D
que ya tienen la profundidad sesgada, hereda el error y lo propaga. PnP elimina la deriva de **escala**
(problema 4), pero no esta deriva de **rotación**. Ninguna cantidad de puntos SIFT la elimina, porque
cada par por separado es casi ambiguo.

### Solución (tres piezas)
1. **Detección de cierre de lazo por similitud de imágenes.** Cada una de las primeras 15 imágenes se
   empareja con la segunda mitad de la secuencia. La imagen con más inliers verificados es la misma
   vista una vuelta después, así que se obtiene **N = imágenes por vuelta**, con refinamiento sub-imagen.
   Un consenso por soporte descarta los emparejamientos falsos a media vuelta (el auto es casi simétrico).
   Esto no usa el Ground-Truth. Sin embargo, coincide con él: por ejemplo, 71.4 detectado contra 71 en
   la secuencia 20, y 136.0 contra 135 en la secuencia 10.
2. **Modelo de plataforma giratoria** (Fitzgibbon, Cross y Zisserman, 1998). La cámara es fija y el
   objeto gira un ángulo $\theta_i$ alrededor de un eje $a$:
   $$X_{cam,i} = R_c\,\mathrm{Rot}(a,\theta_i)\,X + t_c$$
   Cada imagen tiene **1 grado de libertad** en vez de 6: la trayectoria no puede salirse del círculo
   ni invertir el sentido. Los parámetros comunes ($R_c$, $t_c$, $a$) se ajustan con una cadena corta
   de 10 cámaras (Matriz Esencial + PnP), donde la deriva todavía es pequeña.
3. **Inicialización global + Bundle Adjustment.** Con el cierre de lazo se conoce la velocidad angular
   $\omega = 360°/N$. Todas las imágenes se inicializan con $\theta_i = \omega\,(i - i_{ref})$. Así
   **no se acumula error imagen a imagen**. Luego se triangulan todos los tracks, incluidos los de
   cierre de lazo, y un Bundle Adjustment global refina a la vez $\theta_i$, $R_c$, $t_c$, $a$, la focal
   y los puntos, minimizando el error de reproyección con pérdida de Huber y Jacobiano disperso. Un
   término de suavidad $w(\theta_{i+1}-2\theta_i+\theta_{i-1})$ representa que la plataforma gira a
   velocidad casi constante, pero deja que cada $\theta_i$ se ajuste.

**Código:** `detectar_cierre_lazo()`, `convertir_a_circular()`, `reconstruir_circular()`,
`bundle_adjustment_circular()`.

> **Nota honesta para el jurado:** el modelo circular usa un conocimiento del sistema de captura (la
> plataforma giratoria). Es la práctica estándar para este tipo de datos (Fitzgibbon et al., 1998). Para
> secuencias tomadas a mano, el script tiene el modo `general` (SfM incremental con PnP, cierre de lazo
> y Bundle Adjustment). Además, el Ground-Truth del dataset solo indica en qué imagen se completa la
> vuelta; asumir que el giro es uniforme entre imágenes es una aproximación, así que errores de 1–3°
> pueden deberse en parte al propio Ground-Truth.

---

## Problema 8. Focal desconocida

### Origen
El dataset no incluye la matriz de calibración $K$. Se asumía $f = $ ancho de imagen (376 px). Con la
ambigüedad bas-relief, la focal y el ángulo de giro están acoplados: en el modo general, iniciar con
$f = 0.85w$ o $f = 1.3w$ hacía que la cadena incremental se rompiera.

### Solución
Se mantiene $f_0 = w$ como valor inicial. La focal es un parámetro más del Bundle Adjustment final
(auto-calibración). Converge a ~376 px en todas las secuencias, lo que es consistente, aunque la focal
queda débilmente determinada. Para datos propios se recomienda calibrar con un tablero de ajedrez.

---

## Problema 9. No había métrica objetiva

### Origen
Tesis II comparaba solo de forma visual ("Z llegaba a 800"). Pero las unidades de una reconstrucción
monocular son arbitrarias, así que ese número no mide calidad.

### Solución
`tripod-seq.txt` indica, por secuencia, la imagen donde se completa la vuelta de 360° y el sentido de
giro. Con eso se calcula el ángulo esperado de cada imagen. El script reporta:

- **Error de azimut** por imagen (medio, mediano y máximo, en grados) entre el ángulo estimado de cada
  cámara sobre su círculo y el esperado.
- **Ángulo recorrido en una vuelta** (debe ser 360°).
- **RMSE de reproyección** (px): qué tan bien explica el modelo 3D las imágenes.
- **Porcentaje de imágenes registradas**, número de puntos 3D y longitud media de los tracks.

Todo se guarda en `evidencias_tesis3/<secuencia>/metricas.json` y en
`evidencias_tesis3/resumen_metricas.csv`.

---

## Resultados

### Comparación global (20 secuencias, 2299 imágenes)

| Configuración | Imágenes registradas | Error medio de ángulo | Error máximo (promedio) | \|vuelta − 360°\| medio | RMSE reproyección |
|---|---|---|---|---|---|
| Tesis II sin máscara (baseline original) | — | 68.6° | 142.3° | 249° | — |
| Tesis II con máscara bbox | — | 33.2° | 79.7° | 109° | — |
| Tesis III modo general (problemas 1–6 corregidos, sin modelo circular) | 73.2% | 17.9°¹ | 53.7°¹ | 36°² | 0.87 px |
| Tesis III sin cierre de lazo | 95.6% | 19.0° | 51.2° | 63° | 0.87 px |
| Tesis III con SIFT por defecto | 87.8% (2 secuencias fallan) | 6.2°³ | 14.1°³ | 23°³ | 0.82 px |
| Tesis III sin filtro de estáticos | 99.9% | 1.54° | 5.2° | 5.1° | 0.90 px |
| **Tesis III completo** | **99.96% (2298/2299)** | **1.44°** | **4.6°** | **5.0°** | **0.81 px** |

¹ Solo sobre las cámaras registradas, así que subestima el error real: en 10 secuencias la cadena se rompe antes de completar la vuelta.
² Solo en las 10 secuencias que completan la vuelta.
³ Promedio de las 18 secuencias que sí se reconstruyen.

Figura: `evidencias_tesis3/comparacion_tesis2_vs_tesis3.png`
(generada con `scripts/graficar_comparacion.py`).

### Lectura de la tabla (puntos clave para la sustentación)

1. **La máscara (Tesis II, Plan B) sí era necesaria.** Sin máscara, la cadena de Tesis II estima giros
   de casi 0° por imagen (por ejemplo, 0.02° cuando el valor real es 3.75°), porque el fondo estático
   domina los matches y "dice" que no hubo movimiento. Esto confirma el problema 3.
2. **Corregir la geometría (problemas 1–6) no basta.** El modo general registra solo el 73% de las
   imágenes y tiene 18° de error. Sin cierre de lazo el error sigue en 19°. La deriva rotacional
   (problema 7) es el cuello de botella.
3. **El error de reproyección no detecta la deriva.** Todas las configuraciones tienen un RMSE de
   0.81–0.90 px, pero el error de ángulo va de 1.4° a 19°. Por la ambigüedad bas-relief, una
   reconstrucción deformada explica las imágenes casi igual de bien que la correcta. Por eso se
   necesitaba una métrica contra el Ground-Truth.
4. **El ajuste de SIFT (objetivo específico 1) sí aporta.** Con los parámetros por defecto fallan 2
   secuencias, se registra el 87.8% de las imágenes y el error sube de 1.4° a 6.2°. Con el ajuste se
   obtienen 27% más keypoints y se reconstruyen las 20 secuencias.
5. **El filtro de estáticos aporta poco pero de forma consistente** (1.54° → 1.44°, RMSE 0.90 → 0.81
   px), porque con la máscara solo elimina alrededor del 6% de los keypoints.
6. **El cierre de lazo detectado coincide con el Ground-Truth** (columna "N detectado / GT" de la
   tabla siguiente) sin haberlo usado: la diferencia es de 0 a 3.4 imágenes por vuelta (como máximo 3.5%).

### Resultado por secuencia (Tesis III completo)

| Sec. | Cámaras | Puntos 3D | N detectado / GT | Error medio | Error máx. | Vuelta | RMSE (px) |
|---|---|---|---|---|---|---|---|
| 01 | 118/118 | 2574 | 110.5 / 108 | 2.40° | 7.3° | 351.4° | 1.08 |
| 02 | 111/111 | 3569 | 99.4 / 96 | 3.64° | 9.2° | 347.6° | 0.76 |
| 03 | 114/114 | 3273 | 105.6 / 104 | 1.65° | 4.4° | 353.6° | 0.75 |
| 04 | 111/111 | 5570 | 108.6 / 109 | 1.19° | 3.3° | 359.0° | 0.67 |
| 05 | 83/84 | 2188 | 79.3 / 78 | 2.21° | 5.6° | 353.8° | 0.81 |
| 06 | 96/96 | 2130 | 89.6 / 88 | 1.70° | 5.2° | 352.9° | 0.80 |
| 07 | 129/129 | 4394 | 121.0 / 121 | 0.51° | 3.6° | 359.6° | 0.73 |
| 08 | 170/170 | 5278 | 162.9 / 162 | 0.77° | 2.4° | 357.5° | 0.78 |
| 09 | 104/104 | 2473 | 93.9 / 92 | 2.14° | 8.7° | 352.1° | 0.90 |
| 10 | 142/142 | 5176 | 135.9 / 135 | 0.68° | 1.9° | 357.0° | 0.76 |
| 11 | 92/92 | 2569 | 82.3 / 80 | 2.95° | 8.3° | 349.3° | 0.84 |
| 12 | 119/119 | 2305 | 109.3 / 108 | 1.33° | 4.4° | 354.8° | 0.81 |
| 13 | 113/113 | 4838 | 105.3 / 105 | 0.70° | 2.8° | 358.5° | 0.82 |
| 14 | 142/142 | 3181 | 131.6 / 133 | 1.12° | 4.7° | 363.9° | 0.94 |
| 15 | 92/92 | 2713 | 84.0 / 83 | 1.16° | 3.6° | 355.2° | 0.86 |
| 16 | 136/136 | 4630 | 125.5 / 125 | 0.51° | 1.5° | 358.2° | 0.81 |
| 17 | 129/129 | 4643 | 118.3 / 117 | 1.23° | 3.3° | 355.4° | 0.79 |
| 18 | 116/116 | 3431 | 107.8 / 107 | 1.10° | 5.1° | 356.3° | 0.70 |
| 19 | 106/106 | 3212 | 96.0 / 95 | 1.11° | 3.3° | 355.8° | 0.88 |
| 20 | 75/75 | 2453 | 71.4 / 71 | 0.67° | 3.9° | 355.8° | 0.80 |

### Limitaciones (decirlas antes de que las pregunten)

- **La vuelta estimada queda en promedio en 355° (≈ −1.3%).** Se debe a que $N$ se detecta 1–2
  imágenes por encima del Ground-Truth. El Ground-Truth fija la vuelta en una imagen entera y asume giro
  uniforme, así que parte de esta diferencia puede venir de la anotación.
- **La focal queda débilmente determinada** (se mantiene ≈ 376 px). Con datos propios conviene calibrar
  la cámara.
- **El modelo circular supone una plataforma giratoria.** Para fotos tomadas a mano se usa el modo
  general, que funciona pero es menos robusto (sección anterior).
- **La nube es dispersa** (2 000–5 600 puntos). Una nube densa o una malla (MVS, Poisson) queda como
  trabajo futuro.


---

## Cómo reproducir

```bash
# Reconstrucción Tesis III (todas las secuencias o algunas)
python reconstruction_3d_main.py datasets/epfl_gims08/epfl-gims08/tripod-seq
python reconstruction_3d_main.py datasets/epfl_gims08/epfl-gims08/tripod-seq --secuencias 20

# Ablaciones (para mostrar el aporte de cada pieza)
python reconstruction_3d_main.py <ruta> --sin-lazo --salida evidencias_ablacion/sin_lazo
python reconstruction_3d_main.py <ruta> --sift-default --salida evidencias_ablacion/sift_default
python reconstruction_3d_main.py <ruta> --sin-filtro-estaticos --salida evidencias_ablacion/sin_estaticos
python reconstruction_3d_main.py <ruta> --modelo general --salida evidencias_ablacion/general

# Baseline de Tesis II con las mismas métricas
python scripts/evaluar_baseline_tesis2.py <ruta>
python scripts/evaluar_baseline_tesis2.py <ruta> --con-mascara

# Demostración del error de la fórmula de acumulación
python scripts/demo_error_acumulacion.py
```

## Referencias

- Arandjelović, R. y Zisserman, A. (2012). *Three things everyone should know to improve object retrieval* (RootSIFT). CVPR.
- Belhumeur, P., Kriegman, D. y Yuille, A. (1999). *The Bas-Relief Ambiguity*. IJCV 35(1).
- Fitzgibbon, A., Cross, G. y Zisserman, A. (1998). *Automatic 3D Model Construction for Turn-Table Sequences*. SMILE Workshop, LNCS 1506.
- Hartley, R. y Zisserman, A. (2004). *Multiple View Geometry in Computer Vision*, 2.ª ed. Cambridge.
- Lepetit, V., Moreno-Noguer, F. y Fua, P. (2009). *EPnP: An Accurate O(n) Solution to the PnP Problem*. IJCV 81(2).
- Lowe, D. (2004). *Distinctive Image Features from Scale-Invariant Keypoints*. IJCV 60(2).
- Özuysal, M., Lepetit, V. y Fua, P. (2009). *Pose Estimation for Category Specific Multiview Object Localization*. CVPR (dataset EPFL GIMS08).
- Schönberger, J. y Frahm, J.-M. (2016). *Structure-from-Motion Revisited*. CVPR.
- Triggs, B., McLauchlan, P., Hartley, R. y Fitzgibbon, A. (2000). *Bundle Adjustment — A Modern Synthesis*. LNCS 1883.
