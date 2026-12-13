"""Tests de la loi de suivi : ensemble ReseauPEC, repliement par phase, apprentissage en continu."""

import json
import math
import os
import tempfile
import unittest

import numpy as np

from graviton_planetaire.monture import PERIODE_VIS_EQ5_S, Autoguideur, ReseauPEC
from graviton_planetaire.pec_simulation import (
    ScenarioEQ5, ajuster_version_17_11, evaluer_suivi, mesurer_apprentissage,
)


class TestReseauPEC(unittest.TestCase):
    def test_periode_vis_eq5(self):
        self.assertAlmostEqual(PERIODE_VIS_EQ5_S, 598.3618, places=3)

    def test_ancien_format_toujours_lisible(self):
        ancien = ReseauPEC(omega=2 * math.pi / 600.0, graine=3)
        d = {k: ancien.vers_dict()[k] for k in ("omega", "echelle_y", "w1", "b1", "w2", "b2")}
        relu = ReseauPEC.depuis_dict(d)
        t = np.linspace(0, 600, 50)
        np.testing.assert_allclose(relu.predire_avec_vitesse(t)[0], ancien.predire_avec_vitesse(t)[0])

    def test_ensemble_aller_retour_json(self):
        w = 2 * math.pi / 120.0
        nn = ReseauPEC(w, n_membres=3, omega_elec=10 * w)
        t = np.arange(0, 360, 0.25)
        nn.entrainer(t, np.sin(3 * w * t) ** 3, epochs=120)
        relu = ReseauPEC.depuis_dict(json.loads(json.dumps(nn.vers_dict())))
        np.testing.assert_allclose(relu.predire_avec_vitesse(t[:40])[0], nn.predire_avec_vitesse(t[:40])[0])
        self.assertEqual(len(relu.membres), 3)

    def test_incertitude_plus_grande_hors_des_donnees(self):
        w = 2 * math.pi / 100.0
        t = np.arange(0, 50, 0.25)          # un demi-tour seulement
        nn = ReseauPEC(w, n_membres=5)
        nn.entrainer(t, np.sin(w * t) + 0.3 * np.sin(4 * w * t), epochs=200, part_validation=0.0)
        vu = float(np.mean(nn.incertitude(np.arange(5, 45, 1.0))))
        jamais_vu = float(np.mean(nn.incertitude(np.arange(55, 95, 1.0))))
        self.assertGreater(jamais_vu, vu)


class TestLoiDeSuivi(unittest.TestCase):
    def _scenario(self, **kw):
        sc = ScenarioEQ5(graine=1, **kw)
        return sc, sc.periode_s

    def test_repliement_par_phase(self):
        t = np.arange(0.0, 1200.0, 0.5)
        y = np.sin(2 * math.pi * t / 600.0)
        tc, ym, n = Autoguideur._replier_par_phase(t, y, 600.0, 60)
        self.assertEqual(len(tc), 60)
        self.assertTrue(np.all(n == 40))
        np.testing.assert_allclose(ym, np.sin(2 * math.pi * tc / 600.0), atol=0.06)

    def test_nouvelle_loi_meilleure_que_version_17_11(self):
        sc, P = self._scenario()
        t, er, ed = mesurer_apprentissage(sc, 2 * P)
        ancien = Autoguideur()
        ajuster_version_17_11(ancien, t, er, ed)
        r_ancien = evaluer_suivi(ancien, sc, float(t[-1]), 2 * P)
        nouveau = Autoguideur()
        info = nouveau.apprendre_depuis_mesures(0.0, t, er, ed, P, True, sc.cycles_elec, 1.0)
        self.assertIn("Harmoniques", info["modele"])
        r_nouveau = evaluer_suivi(nouveau, sc, float(t[-1]), 2 * P, adaptatif=True)
        self.assertLess(r_nouveau["rms_ra"], 0.6 * r_ancien["rms_ra"])
        self.assertLess(r_nouveau["rms_dec"], 0.3)

    def test_apprentissage_continu_ne_degrade_pas_la_declinaison(self):
        sc, P = self._scenario(courbure_ra=0.0)
        t, er, ed = mesurer_apprentissage(sc, P)
        g = Autoguideur()
        g.apprendre_depuis_mesures(0.0, t, er, ed, P, True, sc.cycles_elec, 1.0)
        r = evaluer_suivi(g, sc, float(t[-1]), P, adaptatif=True)
        self.assertLess(r["rms_dec"], 0.3)

    def test_sauvegarde_et_rechargement(self):
        sc, P = self._scenario()
        t, er, ed = mesurer_apprentissage(sc, 2 * P)
        g = Autoguideur()
        g.apprendre_depuis_mesures(0.0, t, er, ed, P, True, sc.cycles_elec, 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            chemin = os.path.join(tmp, "pec.json")
            g.sauver_loi(chemin)
            g2 = Autoguideur()
            self.assertTrue(g2.charger_loi(chemin))
            self.assertEqual(g2.loi_suivi["modele"], g.loi_suivi["modele"])
            self.assertEqual(g2.loi_suivi["horizon_s"], 1.0)
            v1 = g.loi_suivi["fn_v_ra"](123.0)
            v2 = g2.loi_suivi["fn_v_ra"](123.0)
            self.assertAlmostEqual(v1, v2, places=6)

    def test_recalage_de_phase(self):
        sc, P = self._scenario(courbure_ra=0.0)
        t, er, ed = mesurer_apprentissage(sc, 2 * P)
        g = Autoguideur()
        g.apprendre_depuis_mesures(0.0, t, er, ed, P, True, sc.cycles_elec, 1.0)
        # Nouvelle nuit : la vis a tourné de 137 s, la loi rechargée ne le sait pas.
        t_court = np.arange(0.0, 0.4 * P, 0.25)
        vrai_ra, vrai_dec = sc.erreur_vraie(t_court + 2 * P + 137.0)
        rng = np.random.default_rng(9)
        g.loi_suivi["t0"] = 0.0
        r = g.resynchroniser_depuis_mesures(0.0, t_court, vrai_ra + rng.normal(0, 0.5, len(t_court)),
                                            vrai_dec + rng.normal(0, 0.5, len(t_court)))
        ecart = (r["phase_s"] - 137.0 + P / 2) % P - P / 2
        self.assertLess(abs(ecart), 8.0)


if __name__ == "__main__":
    unittest.main()
