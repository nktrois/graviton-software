"""Tests du suivi de campagne : manifeste, inventaire des données pour les articles, rejeu des mesures."""

import json
import os
import tempfile
import unittest

from graviton_planetaire.banc_essais import ConfigBanc
from graviton_planetaire.campagne import ecrire_manifeste, inventaire, rapport_rejeu, rejouer_mesures
from graviton_planetaire.pec_simulation import ScenarioEQ5, mesurer_apprentissage


class TestCampagne(unittest.TestCase):
    def test_inventaire_distingue_simulation_et_materiel(self):
        with tempfile.TemporaryDirectory() as racine:
            for nom, parties, reel, article in (
                ("labo_1", ["focuser", "pec"], {"monture": False, "focuser": False, "camera": False}, False),
                ("labo_2", ["focuser"], {"monture": False, "focuser": True, "camera": False}, False),
                ("labo_3", ["pec"], {"monture": True, "focuser": False, "camera": True}, False),
            ):
                d = os.path.join(racine, nom)
                os.makedirs(d)
                ecrire_manifeste(d, parties, ConfigBanc(protocole_article=article), reel, [])
            statuts = {b["cle"]: b["statut"] for b in inventaire(racine)}
            self.assertEqual(statuts["focuser"], "materiel")
            # Suivi mesuré sur le matériel, mais pas avec le protocole article (2 tours) : ne compte pas.
            self.assertEqual(statuts["pec"], "simulation")
            self.assertEqual(statuts["multibandes"], "manquant")

    def test_manifeste_lisible(self):
        with tempfile.TemporaryDirectory() as d:
            chemin = ecrire_manifeste(d, ["pec"], ConfigBanc(), {"monture": True, "focuser": False, "camera": True}, ["a/b.csv"])
            with open(chemin, encoding="utf-8") as f:
                m = json.load(f)
            self.assertEqual(m["type"], "materiel")
            self.assertEqual(m["fichiers"], ["b.csv"])

    def test_rejeu_sur_mesures_enregistrees(self):
        sc = ScenarioEQ5(graine=4, courbure_ra=0.0)
        t, er, ed = mesurer_apprentissage(sc, 3.0 * sc.periode_s)
        with tempfile.TemporaryDirectory() as d:
            chemin = os.path.join(d, "mesures_apprentissage.csv")
            with open(chemin, "w", encoding="utf-8") as f:
                f.write(f"# periode_vis_s={sc.periode_s:.4f} simulation=1\n")
                f.write("t_s,erreur_ad_arcsec,erreur_dec_arcsec\n")
                for a, b, c in zip(t, er, ed):
                    f.write(f"{a:.3f},{b:.4f},{c:.4f}\n")
            res = rejouer_mesures(chemin)
        v = res["versions"]
        self.assertLess(v["nouvelle loi"]["rms_ad"], v["version du 17/11"]["rms_ad"])
        self.assertLess(v["nouvelle loi"]["rms_ad"], 0.5 * v["sans compensation"]["rms_ad"])
        self.assertIn("SIMULATION", rapport_rejeu(res))


if __name__ == "__main__":
    unittest.main()
