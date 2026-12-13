"""Éphémérides (position, taille, vitesse), reconnaissance de la planète et mouvement de la cible dans la loi."""

import dataclasses
import unittest
from datetime import datetime, timezone

import cv2
import numpy as np

from graviton_planetaire.camera import planete_modele
from graviton_planetaire.ephemerides import coordonnees_cible, geometrie_cible, vitesse_apparente
from graviton_planetaire.identification import identifier_planete
from graviton_planetaire.monture import Autoguideur
from graviton_planetaire.pec_simulation import ScenarioEQ5, evaluer_suivi, mesurer_apprentissage

MOMENT = datetime(2026, 11, 18, 23, 0, tzinfo=timezone.utc)


def image_test(nom, taille, couleur, graine=0, flou=1.5):
    rng = np.random.default_rng(graine)
    img = planete_modele(taille, couleur=couleur, cible=nom) * 200.0
    pad = ((120, 120), (120, 120)) + (((0, 0),) if img.ndim == 3 else ())
    img = np.pad(img, pad)
    return cv2.GaussianBlur(img, (0, 0), flou) + rng.normal(0, 2, img.shape).astype(np.float32) + 10.0


class TestEphemerides(unittest.TestCase):
    def test_soleil_en_novembre(self):
        # Mi-novembre, le Soleil est dans la Balance/le Scorpion : AD ~15,5 h, Déc ~ -19°.
        ra, dec = coordonnees_cible("Soleil", MOMENT)
        self.assertAlmostEqual(ra / 15.0, 15.5, delta=0.3)
        self.assertAlmostEqual(dec, -19.0, delta=1.5)

    def test_geometrie_plausible(self):
        g = geometrie_cible("Jupiter", MOMENT)
        self.assertTrue(30.0 < g["diametre_arcsec"] < 50.0)
        s = geometrie_cible("Saturne", MOMENT)
        self.assertGreater(s["largeur_totale_arcsec"], 2.0 * s["diametre_arcsec"])
        # Uranus est à l'opposition fin 2026.
        self.assertGreater(geometrie_cible("Uranus", MOMENT)["elongation_soleil_deg"], 150.0)

    def test_vitesse(self):
        v_ra, v_dec = vitesse_apparente("Jupiter", MOMENT)
        self.assertLess(abs(v_ra), 0.02)
        self.assertEqual(vitesse_apparente("Véga", MOMENT), (0.0, 0.0))
        v_lune, _ = vitesse_apparente("Lune", MOMENT)
        self.assertTrue(0.4 < v_lune < 0.8)


class TestIdentification(unittest.TestCase):
    def test_reconnaissance_couleur_sans_echelle(self):
        for nom in ("Saturne", "Mars", "Uranus", "Neptune"):
            r = identifier_planete(image_test(nom, 220, True), MOMENT)
            self.assertEqual(r["nom"], nom, r["classement"][:3])

    def test_reconnaissance_avec_echelle_reelle(self):
        ech = 0.25
        for nom, frac in (("Jupiter", 1.0), ("Saturne", 0.94), ("Mars", 0.58)):
            t = int(round(geometrie_cible(nom, MOMENT)["largeur_totale_arcsec"] / ech / frac))
            r = identifier_planete(image_test(nom, t, False), MOMENT, echelle_arcsec_px=ech)
            if nom == "Mars":
                # En mono, un petit disque rond reste ambigu : soit Mars, soit une question à l'utilisateur.
                self.assertIn(r["nom"], ("Mars", None))
            else:
                self.assertEqual(r["nom"], nom, r["classement"][:3])

    def test_etoile_et_lune(self):
        self.assertEqual(identifier_planete(image_test("Véga", 220, False), MOMENT)["nom"], "Étoile")
        lune = planete_modele(680, couleur=False, cible="Lune")[170:510, 170:510] * 200.0
        self.assertEqual(identifier_planete(lune, MOMENT)["nom"], "Lune")

    def test_demande_si_ambigu(self):
        # Mono, sans échelle : Uranus et Neptune ne se distinguent pas, il faut demander.
        r = identifier_planete(image_test("Neptune", 220, False), MOMENT)
        self.assertIsNone(r["nom"])
        self.assertTrue(r["classement"])


class TestMouvementCible(unittest.TestCase):
    def test_signe_dans_la_loi(self):
        g = Autoguideur()
        sc = ScenarioEQ5(graine=1, v_cible_ra=0.0)
        t, er, ed = mesurer_apprentissage(sc, sc.periode_s)
        g.apprendre_depuis_mesures(0.0, t, er, ed, sc.periode_s, False, sc.cycles_elec, 1.0)
        c0 = g.predire_compensation_a(100.0)
        g.definir_mouvement_cible("Mars", 0.02, -0.01)
        c1 = g.predire_compensation_a(100.0)
        # La compensation suit la cible : +v en AD, +v en Déc.
        self.assertAlmostEqual(c1[0] - c0[0], 0.02, delta=1e-6)
        self.assertAlmostEqual(c1[1] - c0[1], -0.01, delta=1e-6)

    def test_changer_de_cible_sans_reapprendre(self):
        sc = ScenarioEQ5(graine=2)
        t, er, ed = mesurer_apprentissage(sc, sc.periode_s)
        res = {}
        for ephem in (False, True):
            g = Autoguideur()
            if ephem:
                g.definir_mouvement_cible("Véga", 0.0, 0.0)
            g.apprendre_depuis_mesures(0.0, t, er, ed, sc.periode_s, False, sc.cycles_elec, 1.0)
            if ephem:
                g.definir_mouvement_cible("Lune", 0.55, 0.2)
            lune = dataclasses.replace(sc, v_cible_ra=0.55, v_cible_dec=0.2)
            res[ephem] = evaluer_suivi(g, lune, float(t[-1]), sc.periode_s)["rms_ra"]
        self.assertGreater(res[False], 50.0)
        self.assertLess(res[True], 3.0)


if __name__ == "__main__":
    unittest.main()
