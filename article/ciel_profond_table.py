"""Tableau des poses longues simulées sur l'EQ5 (article, section « Deep-sky long exposures »).

Pour chaque méthode de suivi et chaque durée de pose (60, 180, 300 s) : flou médian des étoiles pendant une
pose et décalage maximal du champ sur la séance, moyennés sur trois graines. 16 poses par séance.
"""

import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from commun import sortie  # noqa: E402

from graviton_planetaire.ciel_profond_simulation import Seance, comparer  # noqa: E402

NOMS = {"sideral": "Sidereal rate only", "loi": "Learned law only", "poses": "Law + per-exposure update",
        "guidage": "Classical guiding (2 s, 50%)", "guidage+loi": "Guiding + law (4 s, 30%)"}


def main():
    res = {}
    for pose in (60, 180, 300):
        seance = dataclasses.replace(Seance(), pose_s=float(pose), nb_poses=16)
        res[pose] = comparer(seance=seance)
        print(f"pose {pose} s")
        for m, v in res[pose].items():
            print(f"  {NOMS[m]:32s} flou {v['flou_median']:.2f}\"  dérive max {v['derive_champ_max']:.1f}\"")
    with open(sortie("ciel_profond.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
