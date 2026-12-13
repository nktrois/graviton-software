"""Le script d'analyse de la séance focuser, sur un journal labo produit par le vrai journal et l'autofocus."""

import csv
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outils"))
from test_af_cible_sombre import FOYER, CameraFausse, FocuserFaux  # noqa: E402

import analyse_focuser_terrain as an  # noqa: E402
from graviton_planetaire.autofocus import CameraInversee, autofocus_complet  # noqa: E402
from graviton_planetaire.journal_nuit import JournalNuit  # noqa: E402

JEU = 120


def balayage(chemin, sens, rng):
    pos = list(range(FOYER - 1500, FOYER + 1501, 50))
    if sens == "descendant":
        pos = pos[::-1]
    decal = 0 if sens == "montant" else -JEU          # en descendant, le foyer « lu » est décalé du jeu
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["position", "tenengrad"])
        for p in pos:
            w.writerow([p, round(1000 * np.exp(-((p - FOYER - decal) / 300.0) ** 2) + rng.normal(0, 5), 3)])


class TestAnalyseFocuser(unittest.TestCase):
    def test_seance_complete(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as d:
            j = JournalNuit(d)
            for _ in range(3):
                f = FocuserFaux(FOYER + int(rng.integers(-600, 600)))
                j.debut_autofocus("contraste disque, image inversée")
                r = autofocus_complet(f, CameraInversee(CameraFausse(f)), amplitude=1500, pas=150, images=2,
                                      rappel=lambda k, n, p, s, im: j.point_autofocus(p, s))
                j.fin_autofocus(r.meilleur)
            j.fermer()
            fichiers = []
            for i, sens in enumerate(["montant"] * 3 + ["descendant"] * 3):
                c = os.path.join(d, f"bal_{i}.csv")
                balayage(c, sens, rng)
                fichiers.append(c)
            res, runs, bals = an.analyser(j.dossier, fichiers)
            af = res["autofocus"]["contraste disque, image inversée"]
            self.assertEqual(af["n"], 3)
            self.assertLess(abs(af["moyenne"] - FOYER), 80)
            self.assertAlmostEqual(res["jeu_pas"]["valeur"], JEU, delta=25)
            self.assertEqual(res["balayages"]["montant"]["n"], 3)
            png = os.path.join(d, "fig.png")
            an.figure(runs, bals, png)
            self.assertGreater(os.path.getsize(png), 10000)
            json.dumps(res)


if __name__ == "__main__":
    unittest.main()
