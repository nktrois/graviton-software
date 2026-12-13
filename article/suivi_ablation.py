"""Figure et tableau du suivi prédictif (article, section 4) : EQ5 simulée, erreur en AD sur deux tours de
vis suivis en boucle ouverte après l'apprentissage, cinq graines ; avec et sans réseau, avec et sans
filtre de Kalman.

    py -3.11 article/suivi_ablation.py
"""

import dataclasses
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from commun import sortie  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from graviton_planetaire.monture import Autoguideur  # noqa: E402
from graviton_planetaire.pec_simulation import ScenarioEQ5, evaluer_suivi, mesurer_apprentissage  # noqa: E402

GRAINES = range(5)


def rms(sc, tours, neuronal, kalman):
    vals = []
    for g in GRAINES:
        s = dataclasses.replace(sc, graine=g)
        t, er, ed = mesurer_apprentissage(s, tours * s.periode_s)
        if neuronal is None:
            gd = Autoguideur()
            gd.loi_suivi = None
        else:
            gd = Autoguideur()
            gd.apprendre_depuis_mesures(0.0, t, er, ed, s.periode_s, neuronal, s.cycles_elec, 1.0)
        vals.append(evaluer_suivi(gd, s, float(t[-1]), 2 * s.periode_s, adaptatif=kalman and neuronal is not None)["rms_ra"])
    return float(np.mean(vals))


def main():
    base = ScenarioEQ5()
    durs = ((2.1, 0.12, 4.8), (4.6, 0.25, -2.8))
    cas = [("A", "1 turn", base, 1.0), ("B", "2 turns", base, 2.0),
           ("C", "1 turn +\nchange", dataclasses.replace(base, facteur_apres=1.3, dephasage_apres=0.4, t_changement=base.periode_s + 60), 1.0),
           ("D", "half turn", base, 0.5), ("E", "no hard\nspots", dataclasses.replace(base, points_durs=(), amp_elec=0.0), 2.0),
           ("F", "hard spots\n×2", dataclasses.replace(base, points_durs=durs), 2.0),
           ("G", "3 turns,\nhard ×2", dataclasses.replace(base, points_durs=durs), 3.0)]
    res = {}
    for code, nom, sc, tours in cas:
        res[code] = {"nom": nom.replace("\n", " "),
                     "sans": rms(sc, tours, None, False),
                     "harmoniques": rms(sc, tours, False, False), "reseau": rms(sc, tours, True, False),
                     "harmoniques_kalman": rms(sc, tours, False, True), "reseau_kalman": rms(sc, tours, True, True)}
        print(code, {k: round(v, 2) for k, v in res[code].items() if k != "nom"}, flush=True)
    with open(sortie("suivi_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    cles = ("harmoniques", "reseau", "harmoniques_kalman", "reseau_kalman")
    lab = ("harmonics only", "+ network ensemble", "harmonics + Kalman", "network + Kalman")
    col = ("#9aa4b1", "#5b7fa6", "#d9a066", "#c66a1b")
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    x = np.arange(len(cas))
    for k, (c, l, co) in enumerate(zip(cles, lab, col)):
        ax.bar(x + (k - 1.5) * 0.19, [res[cc[0]][c] for cc in cas], 0.19, label=l, color=co)
    ax.plot(x, [res[cc[0]]["sans"] for cc in cas], "kx", ms=7, label="uncompensated")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{cc[0]}\n{cc[1]}" for cc in cas], fontsize=8)
    ax.set_ylabel("RA RMS over 2 worm turns (arcsec)")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=.3)
    ax.legend(fontsize=7.5, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(sortie("res_pec_ablation.png"), dpi=200)


if __name__ == "__main__":
    main()
