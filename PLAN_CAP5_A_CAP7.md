# 📋 Plan de Desarrollo: Capítulos 5 al 7 (Tesis III)

Este documento detalla la hoja de ruta técnica y de redacción para completar la última etapa de la tesis.

---

## 🔒 1. Resguardo del Baseline (Tesis II) — COMPLETADO
Para garantizar que podamos realizar comparaciones objetivas "Antes vs. Después" en el Capítulo 6, se creó una copia de seguridad íntegra del estado de Tesis II:
*   📁 **Ruta de Resguardo:** `baseline_tesis2/`
    *   `reconstruction_3d_main_tesis2.py` (Script anterior con acumulación secuencial de Matriz Esencial)
    *   `config_reconstruction_tesis2.py` (Parámetros anteriores)
    *   `evidencias_tesis2/` (Todas las nubes de puntos con deformación tubular generadas en Tesis II)

---

## 🛠️ 2. Capítulo 5: Desarrollo de la Investigación (Metodología)

### Estado Actual del Texto LaTeX:
*   El archivo `PlantillaTesis_v01/Chapters/Cap5.tex` ya fue actualizado con la descripción formal del **Pipeline Híbrido** y el ajuste de hiperparámetros de SIFT.

### Tareas de Implementación en Código (`reconstruction_3d_main.py`):
1.  **Refactorizar Inicialización SIFT:**
    *   Modificar `cv2.SIFT_create(contrastThreshold=0.02, edgeThreshold=15)` para extraer puntos en superficies lisas del vehículo.
2.  **Integrar Módulo de Seguimiento PnP (`solvePnPRansac`):**
    *   *Fotogramas 0 y 1:* Inicialización clásica (Matriz Esencial + DLT) para crear la primera nube 3D y anclar el sistema de referencia global.
    *   *Fotogramas 2 en adelante:* Mapeo de correspondencias 2D $\rightarrow$ 3D globales y estimación de pose con `cv2.solvePnPRansac`, heredando la escala real.
3.  **Triangulación Continua con DLT:**
    *   Triangular únicamente los nuevos emparejamientos y concatenarlos a la nube global.
4.  **Generación de Nuevas Evidencias:**
    *   Crear la carpeta `evidencias_tesis3/` donde se guardarán las nuevas nubes 3D y capturas de matches.

---

## 📊 3. Capítulo 6: Análisis de Resultados

Este capítulo responderá directamente al **Objetivo Específico 4**: *"Comparar la precisión volumétrica del nuevo pipeline frente a la deformación generada con el pipeline anterior"*.

### Estructura de Secciones a Redactar:
1.  **6.1 Comparación Cualitativa (Visual):**
    *   **Figura "Antes" (Tesis II):** Nube de puntos de `baseline_tesis2/` donde el modelo se estira infinitamente en el eje Z (tubo cónico abierto).
    *   **Figura "Ahora" (Tesis III):** Nube de puntos generada con PnP, mostrando el contorno de 360° cerrado y conservando el volumen del vehículo.
2.  **6.2 Análisis de Retención de Características (SIFT Ajustado):**
    *   Tabla comparativa de número de *inliers* detectados en la carrocería: SIFT por defecto vs. SIFT modificado.
3.  **6.3 Análisis Cuantitativo del Error de Escala:**
    *   Evaluación de la dispersión de coordenadas en el eje Z:
        *   Tesis II: Z alcanzaba valores no acotados ($Z > 800$).
        *   Tesis III: Z se mantiene confinado al radio de rotación real del vehículo.

---

## 🎓 4. Capítulo 7: Conclusiones y Trabajo Futuro

### Contenido de las Conclusiones:
*   Confirmación de la hipótesis: La geometría computacional clásica (SIFT ajustado + DLT + PnP) es capaz de realizar reconstrucciones 3D circulares coherentes sin recurrir a hardware de alto costo ni redes neuronales pesadas.
*   Erradicación exitosa del *Scale Drift* mediante el anclaje global de cámaras vía PnP.
*   Validación de la segmentación por Ground-Truth como alternativa ligera y precisa frente a modelos de segmentación neuronal en entornos controlados.

### Trabajo Futuro:
*   Generación de mallas superficiales densas (mediante algoritmos como *Screened Poisson Surface Reconstruction*).
*   Integración de un módulo de optimización fina global (*Sparse Bundle Adjustment*) al término de la secuencia para minimizar el micro-error residual de reproyección.

---

## 🚀 Próximo Paso Operativo
1. Copiar y pegar el nuevo `Cap4.tex` en Overleaf para la revisión/presentación.
2. Proceder con la modificación de `reconstruction_3d_main.py` para materializar el algoritmo PnP.
