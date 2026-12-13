"""Tests unitaires de la classification multi-trames CH4 et de l'export Article 3."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from graviton_planetaire.analyse_methane import (
    VITESSE_ROTATION_SYS2_DEG_H,
    generer_paire_jupiter_synthetique,
)
from graviton_planetaire.rapport_methane_jupiter import (
    classifier_candidat_multi_trames,
    generer_rapport_methane_article3,
)


class TestRapportMethaneJupiter(unittest.TestCase):
    def test_confirmation_structure_planetaire_et_exports_article3(self):
        temps_h = [0.0, 0.55, 1.10, 1.65, 2.20]
        paires = []
        for idx, t_h in enumerate(temps_h):
            lon = -40.0 + t_h * VITESSE_ROTATION_SYS2_DEG_H
            ir, ch4 = generer_paire_jupiter_synthetique(
                taille=256,
                r_eq=72.0,
                decalage_ch4_px=(1.0, -0.5),
                gtr_lat_deg=-22.0,
                gtr_lon_deg=lon,
                bruit_sigma=0.3,
                graine=200 + idx,
            )
            paires.append((t_h, ir, ch4))

        with tempfile.TemporaryDirectory() as tmp:
            rep = generer_rapport_methane_article3(
                paires, origine="simulation", lat_cible_deg=-22.0, dossier_sortie=tmp
            )
            self.assertEqual(rep["origine"], "simulation")
            v = rep["verdict_cinematique"]
            self.assertEqual(v["classification"], "structure_planetaire_confirmee")
            self.assertEqual(v["nb_trames_detectees"], 5)
            self.assertLess(v["ecart_sys2_deg_h"], 4.0)
            self.assertGreater(v["deplacement_capteur_px"], 10.0)
            self.assertIsNotNone(rep["ajustement_centre_bord"])

            p_json = Path(tmp) / "rapport_methane_jupiter.json"
            p_csv = Path(tmp) / "profil_meridien_ch4.csv"
            p_tex = Path(tmp) / "tableau_suivi_ch4.tex"
            self.assertTrue(p_json.is_file() and p_csv.is_file() and p_tex.is_file())
            self.assertIn("origine=simulation", p_tex.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(p_json.read_text(encoding="utf-8"))["origine"], "simulation")

    def test_rejet_artefact_fixe_sur_capteur_et_rayon_cosmique_isole(self):
        # 1. Artefact brillant fixe en coordonnées capteur (ex. tache/pixel chaud à lat ~ +20°)
        #    On éloigne la GTR à -35° et on injecte un pic fixe sur toutes les trames à (y=105, x=140)
        temps_h = [0.0, 0.6, 1.2, 1.8]
        paires_fixe = []
        for idx, t_h in enumerate(temps_h):
            ir, ch4 = generer_paire_jupiter_synthetique(
                taille=256,
                r_eq=72.0,
                decalage_ch4_px=(0.0, 0.0),
                gtr_lat_deg=-40.0,
                gtr_lon_deg=-30.0 + t_h * VITESSE_ROTATION_SYS2_DEG_H,
                bruit_sigma=0.25,
                graine=300 + idx,
            )
            yy, xx = np.ogrid[:256, :256]
            artefact = 140.0 * np.exp(-(((yy - 102.0) ** 2 + (xx - 135.0) ** 2) / (2.0 * 3.0 ** 2)))
            ch4_art = ch4 + artefact
            paires_fixe.append((t_h, ir, ch4_art))

        verdict_fixe = classifier_candidat_multi_trames(
            paires_fixe, origine="simulation", lat_cible_deg=+22.0, tol_lat_deg=10.0
        )
        self.assertEqual(verdict_fixe.classification, "artefact_capteur_fixe")
        self.assertLessEqual(verdict_fixe.deplacement_capteur_px, 2.5)

        # 2. Rayon cosmique isolé sur 1 seule trame sur 4 -> transitoire_non_confirme
        paires_cosmo = []
        for idx, t_h in enumerate(temps_h):
            ir, ch4 = generer_paire_jupiter_synthetique(
                taille=256,
                r_eq=72.0,
                decalage_ch4_px=(0.0, 0.0),
                gtr_lat_deg=-40.0,
                gtr_lon_deg=-30.0 + t_h * VITESSE_ROTATION_SYS2_DEG_H,
                bruit_sigma=0.25,
                graine=400 + idx,
            )
            if idx == 1:
                yy, xx = np.ogrid[:256, :256]
                ch4 = ch4 + 160.0 * np.exp(-(((yy - 102.0) ** 2 + (xx - 135.0) ** 2) / (2.0 * 2.5 ** 2)))
            paires_cosmo.append((t_h, ir, ch4))

        verdict_cosmo = classifier_candidat_multi_trames(
            paires_cosmo, origine="simulation", lat_cible_deg=+22.0, tol_lat_deg=10.0
        )
        self.assertEqual(verdict_cosmo.classification, "transitoire_non_confirme")
        self.assertEqual(verdict_cosmo.nb_trames_detectees, 1)


if __name__ == "__main__":
    unittest.main()
