"""Tests unitaires du calculateur paraxial de tirage & vignettage (`train_optique_calcul.py`)."""

import json
import unittest

from graviton_planetaire.train_optique_calcul import (
    ASI585_DIAGONALE_MM,
    ElementTrainOptique,
    analyser_train_optique_mak150,
    calculer_champ_pleine_lumiere_mm,
)


class TestCalculTrainOptiqueMak150(unittest.TestCase):
    def test_train_defaut_roue_2p_sans_vignettage_et_echelle_033_arcsec_px(self):
        rep = analyser_train_optique_mak150()
        self.assertEqual(rep.origine, "calcul_paraxial")
        self.assertAlmostEqual(rep.diagonale_capteur_mm, ASI585_DIAGONALE_MM, places=2)
        self.assertFalse(rep.vignettage_detecte_natif)

        natif = rep.configurations[0]
        self.assertEqual(natif.nom, "Natif")
        self.assertAlmostEqual(natif.echelle_arcsec_px, 0.3323, places=3)
        self.assertAlmostEqual(natif.rapport_fd, 12.0, places=2)

        # La roue 2" (44 mm libre) offre une très large marge sur la diagonale ASI585MC (12,78 mm)
        roue2p = rep.diaphragmes_natif[1]
        self.assertGreater(roue2p.champ_pleine_lumiere_mm, 35.0)
        self.assertFalse(roue2p.vignettage_coin_capteur)

        # Export JSON balisé "calcul_paraxial"
        self.assertEqual(json.loads(rep.en_json())["origine"], "calcul_paraxial")

    def test_detection_vignettage_sur_diaphragme_etroit_eloigne(self):
        # Un petit diaphragme 18 mm placé à 85 mm du capteur à f/12 donne D_100 = 18 - 85/12 = 10.92 mm < 12.78 mm
        d100 = calculer_champ_pleine_lumiere_mm(18.0, 85.0, 12.0)
        self.assertLess(d100, ASI585_DIAGONALE_MM)

        elems = [
            ElementTrainOptique("Tirage ASI585MC", 12.5, 38.0),
            ElementTrainOptique("Bague etroite test", 72.5, 18.0),
        ]
        rep = analyser_train_optique_mak150(elems, distance_roue_focale_capteur_mm=60.0)
        self.assertTrue(rep.vignettage_detecte_natif)
        self.assertTrue(rep.diaphragmes_natif[1].vignettage_coin_capteur)

    def test_barlow_et_reducteur_produisent_facteurs_coherents(self):
        rep = analyser_train_optique_mak150(
            distance_roue_focale_capteur_mm=60.0, focale_barlow_mm=-100.0, focale_reducteur_mm=200.0
        )
        barlow = [c for c in rep.configurations if c.nom == "Barlow"][0]
        reduct = [c for c in rep.configurations if c.nom == "Reducteur"][0]
        self.assertAlmostEqual(barlow.facteur_k, 1.6, places=4)
        self.assertAlmostEqual(reduct.facteur_k, 0.7, places=4)
        self.assertGreater(rep.ecart_foyer_barlow_reducteur_mm, 0.0)


if __name__ == "__main__":
    unittest.main()
