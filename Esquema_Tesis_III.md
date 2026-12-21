# Esquema Maestro - Inicio de Tesis III

Este documento sirve como base para continuar la redacción de tu tesis y para preparar tus próximas exposiciones. Actualiza los conceptos de Tesis II integrando las nuevas investigaciones a fondo.

---

## 1. Actualización de Objetivos

**Objetivo General:**
Implementar un algoritmo de optimización global (Perspective-n-Point) acoplado al pipeline híbrido de visión por computadora para erradicar el error de Deriva de Escala (Scale Drift) en reconstrucciones 3D de 360 grados.

**Objetivos Específicos:**
1. Modificar la arquitectura interna del algoritmo SIFT ajustando umbrales de contraste y bordes para maximizar la retención de características en superficies de difícil extracción.
2. Evaluar métodos de triangulación estéreo, justificando la implementación del método *Direct Linear Transform (DLT)* por su eficiencia computacional.
3. Integrar el algoritmo PnP (Perspective-n-Point) para anclar las nubes de puntos a un sistema de coordenadas global.
4. Comparar la precisión volumétrica del nuevo modelo frente a la deformación tubular de iteraciones pasadas.

---

## 2. Nuevo Planteamiento del Problema (Punto de partida Tesis III)

*   **Logro anterior:** Se eliminó el 95% del ruido usando segmentación (YOLO/Ground-Truth).
*   **Problema actual:** El algoritmo genera un *Scale Drift* (deformación tubular).
*   **Causa Raíz:** SIFT con sus parámetros por defecto no extrae la cantidad suficiente de descriptores *inliers* en la carrocería del automóvil mientras gira. Al perder puntos de referencia, los algoritmos de corrección (PnP) abortan, dejando a la Matriz Esencial sumar pasos unitarios ciegamente.

---

## 3. Metodología y Justificación Teórica (Para el jurado)

### 3.1. Modificación Interna del Algoritmo SIFT
El algoritmo SIFT clásico no es inmutable. Para solucionar la falta de puntos en el vehículo, se modificará el núcleo matemático de OpenCV a través de sus hiperparámetros:
*   **`contrastThreshold`:** Filtra características débiles. Al disminuir este valor, forzaremos a SIFT a extraer puntos en superficies lisas o reflectantes (como la pintura del auto) que antes ignoraba por considerarlas "de bajo contraste".
*   **`edgeThreshold`:** Filtra características que parecen líneas en lugar de esquinas. Al aumentarlo, el algoritmo capturará más información de los contornos aerodinámicos del vehículo.

### 3.2. Justificación del Método de Triangulación
Para transformar los puntos 2D a 3D, existen varias metodologías. En esta investigación se descartan métodos básicos y se justifica el uso de DLT:
1.  **Método del Punto Medio (Mid-point):** Consiste en trazar los rayos de luz desde ambas cámaras y, como nunca intersectan perfectamente por el ruido, buscar el punto medio de la distancia más corta. *Se descarta por ser matemáticamente inestable y muy sensible al ruido.*
2.  **Triangulación Óptima (Hartley-Sturm):** Minimiza el error de reproyección resolviendo un polinomio de grado 6. *Se descarta por su elevadísimo costo computacional, ineficiente para procesar miles de puntos.*
3.  **Direct Linear Transform (DLT):** Plantea la triangulación como un sistema de ecuaciones lineales $AX = 0$ resuelto velozmente mediante Descomposición en Valores Singulares (SVD). **Se elige este método** porque provee una solución algebraica extremadamente rápida y robusta, ideal para generar la nube inicial que luego será afinada por algoritmos de optimización global.

### 3.3. Implementación de PnP (Perspective-n-Point)
Una vez garantizada una masa crítica de puntos 3D robustos gracias a SIFT modificado y DLT, se reemplaza la extracción iterativa basada en Matriz Esencial por **PnP**.
En lugar de calcular el movimiento "paso a paso" (lo que genera el tubo), PnP estima la pose de la nueva cámara observando cómo se proyectan los puntos 3D globales (ya anclados y conocidos) sobre el plano 2D de la nueva imagen. Esto "ancla" el sistema al mundo real, bloqueando matemáticamente el error de escala (*Scale Drift*).
