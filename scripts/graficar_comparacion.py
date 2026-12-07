"""
Figura comparativa Tesis II vs Tesis III (Capítulo 6).

Lee:
  evidencias_tesis3/baseline_tesis2.csv               (scripts/evaluar_baseline_tesis2.py)
  evidencias_tesis3/baseline_tesis2_con_mascara.csv   (... --con-mascara)
  evidencias_tesis3/resumen_metricas.csv              (reconstruction_3d_main.py)
Genera:
  evidencias_tesis3/comparacion_tesis2_vs_tesis3.png
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = 'evidencias_tesis3'
SERIES = [  # (archivo, etiqueta, color) - orden fijo de colores categóricos
    ('baseline_tesis2.csv', 'Tesis II (sin máscara)', '#eb6834'),
    ('baseline_tesis2_con_mascara.csv', 'Tesis II (máscara bbox)', '#2a78d6'),
    ('resumen_metricas.csv', 'Tesis III', '#1baf7a'),
]


def leer(nombre):
    with open(os.path.join(D, nombre), encoding='utf-8') as f:
        return {r['secuencia']: r for r in csv.DictReader(f)}


def main():
    datos = [(leer(a), et, c) for a, et, c in SERIES if os.path.exists(os.path.join(D, a))]
    seqs = sorted(set.intersection(*[set(d) for d, _, _ in datos]))
    x = np.arange(len(seqs))
    etiquetas = [s.replace('tripod_seq_', '') for s in seqs]

    fig, ax = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    ancho = 0.8 / len(datos)
    for k, (d, et, c) in enumerate(datos):
        err = [float(d[s]['error_azimut_medio_grados']) for s in seqs]
        ax[0].bar(x + (k - (len(datos) - 1) / 2) * ancho, err, ancho * 0.9, color=c,
                  label=f"{et}  (media {np.mean(err):.1f}°)")
        vuelta = [float(d[s]['angulo_vuelta_estimado_grados']) for s in seqs]
        ax[1].plot(x, vuelta, 'o', color=c, ms=8, mec='white', mew=1.5,
                   label=f"{et}  (|error| medio {np.mean(np.abs(np.array(vuelta) - 360)):.0f}°)")
    ax[0].set_yscale('log')
    ax[0].set_ylabel('Error medio de ángulo por imagen (°, log)')
    ax[0].set_title('Error del ángulo de giro estimado frente al Ground-Truth', pad=26, fontweight='bold')
    ax[0].legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9)
    ax[1].axhline(360, color='#555', lw=1, ls='--')
    ax[1].text(len(seqs) - 0.5, 368, '360° (vuelta completa)', ha='right', color='#555', fontsize=9)
    ax[1].set_ylabel('Ángulo recorrido en una vuelta (°)')
    ax[1].set_title('Cierre de la vuelta', pad=26, fontweight='bold')
    ax[1].legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(etiquetas)
    ax[1].set_xlabel('Secuencia EPFL GIMS08')
    for a in ax:
        a.grid(axis='y', alpha=0.25)
        a.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    salida = os.path.join(D, 'comparacion_tesis2_vs_tesis3.png')
    plt.savefig(salida, dpi=170)
    print(f"Figura guardada en {salida}")


if __name__ == '__main__':
    main()
