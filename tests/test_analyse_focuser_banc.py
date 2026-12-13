"""Tests unitaires en simulation de l'analyseur de balayages focuser (`analyse_focuser_banc.py`)."""

import json
import os
import tempfile
import unittest

import numpy as np

from graviton_planetaire.analyse_focuser_banc import (
    ajuster_pic_nettete,
    analyser_serie_balayages,
    charger_et_analyser_csv_focuser,
)


def _courbe_nettete_simulee(positions: np.ndarray, pos_vraie: float, largeur: float = 120.0, bruit: float = 0.01, rng=None):
    y = 1.0 / (1.0 + ((positions - pos_vraie) / largeur) ** 2)
    if bruit > 0 and rng is not None:
        y = y + rng.normal(0.0, bruit, size=positions.shape)
    return y


class TestAnalyseFocuserBanc(unittest.TestCase):
    def test_mesure_jeu_repetabilite_et_csv_5_balayages(self):
        rng = np.random.default_rng(2026)
        jeu_vrai = 145.0
        pos_ref = 30000.0
        positions = np.arange(29600, 30601, 40, dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            chemin = os.path.join(tmp, "focuser_banc.csv")
            with open(chemin, "w", encoding="utf-8") as fh:
                fh.write("# origine=simulation\nsweep_id,direction,pos_pas,nettete\n")
                for sid in range(1, 6):
                    # Légère gigue réaliste ~3 pas par balayage
                    p_aller = pos_ref + float(rng.normal(0.0, 3.0))
                    p_retour = p_aller + jeu_vrai + float(rng.normal(0.0, 3.0))
                    for d_nom, p_cible in (("aller", p_aller), ("retour", p_retour)):
                        ys = _courbe_nettete_simulee(positions, p_cible, bruit=0.008, rng=rng)
                        for xp, yp in zip(positions, ys):
                            fh.write(f"{sid},{d_nom},{xp:.1f},{yp:.5f}\n")

            bilan = charger_et_analyser_csv_focuser(chemin, origine="simulation")

        self.assertEqual(bilan.origine, "simulation")
        self.assertEqual(bilan.nb_balayages_valides, 10)
        self.assertEqual(bilan.nb_balayages_rejetes, 0)
        self.assertAlmostEqual(bilan.jeu_moyen_pas, jeu_vrai, delta=10.0)
        self.assertLess(bilan.repetabilite_aller_sigma_pas, 10.0)
        self.assertLess(bilan.repetabilite_retour_sigma_pas, 10.0)
        self.assertEqual(json.loads(bilan.en_json())["origine"], "simulation")

    def test_rejet_balayage_bruit_pur_ou_plat(self):
        pos = np.arange(0, 1000, 50, dtype=np.float64)
        plat = np.ones_like(pos) * 0.5
        res = ajuster_pic_nettete(pos, plat, sweep_id=1, direction="aller")
        self.assertFalse(res.valide)

        # Un balayage linéaire (pas de sommet concave) est aussi rejeté
        lineaire = 0.001 * pos + 0.2
        res_lin = ajuster_pic_nettete(pos, lineaire, sweep_id=2, direction="retour")
        self.assertFalse(res_lin.valide)

    def test_refus_si_moins_de_deux_paires_valides(self):
        pos = np.arange(29600, 30401, 40, dtype=np.float64)
        b1 = ajuster_pic_nettete(pos, _courbe_nettete_simulee(pos, 30000.0, bruit=0.0), sweep_id=1, direction="aller")
        b2 = ajuster_pic_nettete(pos, _courbe_nettete_simulee(pos, 30120.0, bruit=0.0), sweep_id=1, direction="retour")
        with self.assertRaises(ValueError):
            analyser_serie_balayages([b1, b2], origine="simulation")


if __name__ == "__main__":
    unittest.main()
