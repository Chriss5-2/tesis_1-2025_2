"""
Demostración (datos sintéticos, sin ruido) del error de acumulación de poses
de Tesis II.

Se simulan 72 cámaras en un círculo alrededor de un objeto (como el dataset
EPFL visto desde el sistema del auto). Las poses relativas se calculan EXACTAS,
con la convención de cv2.recoverPose (X_cam2 = R·X_cam1 + t, ||t|| = 1).

Luego se observa UN MISMO punto 3D desde los 72 pares y se lleva al sistema
global con:
  (a) la fórmula de Tesis II:  X_g = R_acc·X + t_acc ;  t_acc += R_acc·t ;  R_acc = R_acc·R
  (b) la fórmula correcta:     X_g = R_wc·X + C      ;  C += R_wc·(-Rᵀt) ;  R_wc = R_wc·Rᵀ

Con datos perfectos, (b) devuelve siempre el mismo punto; (a) lo dispersa en
un anillo: el "tubo" no lo causa el ruido ni SIFT, lo causa la fórmula.

Uso:  python scripts/demo_error_acumulacion.py   ->  evidencias_tesis3/demo_error_acumulacion.png
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def main():
    N, radio = 72, 5.0
    R_abs, t_abs = [], []
    for i in range(N + 1):
        a = 2 * np.pi * i / N
        C = np.array([radio * np.sin(a), 0, -radio * np.cos(a)])
        R = rot_y(-a)                      # la cámara mira al centro
        R_abs.append(R)
        t_abs.append(-R @ C)

    rng = np.random.default_rng(0)
    objeto = rng.uniform([-1, -0.4, -0.5], [1, 0.4, 0.5], size=(60, 3))  # "auto"

    nube_tesis2, nube_ok = [], []
    R_acc, t_acc = np.eye(3), np.zeros(3)
    R_wc, C_acc = np.eye(3), np.zeros(3)
    cam_t2, cam_ok = [t_acc.copy()], [C_acc.copy()]
    for i in range(N):
        R_rel = R_abs[i + 1] @ R_abs[i].T
        t_rel = t_abs[i + 1] - R_rel @ t_abs[i]
        escala = 1.0 / np.linalg.norm(t_rel)      # recoverPose normaliza ||t|| = 1
        t_rel = t_rel * escala
        X_cam = ((R_abs[i] @ objeto.T).T + t_abs[i]) * escala  # triangulación del par i

        nube_tesis2.append((R_acc @ X_cam.T).T + t_acc)
        nube_ok.append((R_wc @ X_cam.T).T + C_acc)

        t_acc = t_acc + R_acc @ t_rel
        R_acc = R_acc @ R_rel
        C_acc = C_acc + R_wc @ (-R_rel.T @ t_rel)
        R_wc = R_wc @ R_rel.T
        cam_t2.append(t_acc.copy())
        cam_ok.append(C_acc.copy())

    nube_tesis2, nube_ok = np.vstack(nube_tesis2), np.vstack(nube_ok)
    disp_t2 = np.std(np.stack(np.split(nube_tesis2, N)), axis=0).mean()
    disp_ok = np.std(np.stack(np.split(nube_ok, N)), axis=0).mean()
    print(f"Dispersión media de un mismo punto en los {N} pares:")
    print(f"  fórmula Tesis II : {disp_t2:.3f}")
    print(f"  fórmula correcta : {disp_ok:.2e}")

    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    for a, nube, cams, titulo in [(ax[0], nube_tesis2, np.array(cam_t2), 'Fórmula de Tesis II'),
                                  (ax[1], nube_ok, np.array(cam_ok), 'Fórmula corregida')]:
        a.scatter(nube[:, 0], nube[:, 2], s=2, c=np.repeat(np.arange(N), len(objeto)), cmap='viridis')
        a.plot(cams[:, 0], cams[:, 2], 'r.-', ms=3, lw=0.8, label='cámaras')
        a.set_aspect('equal'); a.grid(alpha=0.3); a.legend(loc='upper right')
        a.set_title(titulo); a.set_xlabel('X'); a.set_ylabel('Z')
    fig.suptitle('Mismos datos perfectos (sin ruido): 72 pares, 60 puntos del objeto\n'
                 f'dispersión de un punto: Tesis II = {disp_t2:.2f}  |  corregida = {disp_ok:.0e}')
    plt.tight_layout()
    os.makedirs('evidencias_tesis3', exist_ok=True)
    salida = os.path.join('evidencias_tesis3', 'demo_error_acumulacion.png')
    plt.savefig(salida, dpi=150)
    print(f"Figura guardada en {salida}")


if __name__ == '__main__':
    main()
