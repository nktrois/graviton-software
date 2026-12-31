import threading
import unittest

import numpy as np
import cv2

from graviton_planetaire.camera import CameraSimulee, planete_modele
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.nettete import nettete, zone_planete
from graviton_planetaire.autofocus import ajuster, autofocus, autofocus_complet


def image_planete(flou: float, echelle: float = 1.0) -> np.ndarray:
    img = np.zeros((480, 640), np.float32)
    m = planete_modele()
    img[130:350, 210:430] = m
    img = cv2.GaussianBlur(img, (0, 0), flou)
    return np.clip(img * 180 * echelle + 6, 0, 255).astype(np.uint8)


class Nettete(unittest.TestCase):
    def test_baisse_avec_le_flou(self):
        scores = [nettete(image_planete(f)) for f in (0.7, 1.5, 3, 6)]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_insensible_a_l_exposition(self):
        a = nettete(image_planete(1.5, 1.0))
        b = nettete(image_planete(1.5, 0.6))
        self.assertLess(abs(a - b) / a, 0.1)

    def test_trouve_la_planete(self):
        x, y, w, h = zone_planete(image_planete(1.0))
        self.assertTrue(190 <= x <= 215 and 110 <= y <= 135)
        self.assertTrue(220 <= w <= 250 and 200 <= h <= 250)

    def test_image_vide(self):
        self.assertEqual(nettete(np.full((100, 100), 6, np.uint8)), 0.0)

    def test_insensible_aux_etoiles_du_fond(self):
        base = image_planete(0.9)
        avec_etoiles = base.copy()
        for y, x in ((35, 40), (70, 580), (430, 560)):
            avec_etoiles[y - 2:y + 3, x - 2:x + 3] = 255
        self.assertLess(abs(nettete(avec_etoiles) - nettete(base)) / max(nettete(base), 1e-6), 0.02)


class Ajustement(unittest.TestCase):
    def test_sommet_d_une_cloche(self):
        pts = [(p, np.exp(-((p - 1234) / 300) ** 2)) for p in range(800, 1801, 100)]
        meilleur, courbe, bord = ajuster(pts)
        self.assertLess(abs(meilleur - 1234), 5)
        self.assertFalse(bord)

    def test_sommet_au_bord(self):
        pts = [(p, np.exp(-((p - 2000) / 300) ** 2)) for p in range(800, 1801, 100)]
        _, _, bord = ajuster(pts)
        self.assertTrue(bord)


class FocuserSim(unittest.TestCase):
    def test_jeu_mecanique(self):
        f = FocuserSimule(1000, vitesse=1e7, jeu=50)
        f.aller_a(1200); f.attendre()
        self.assertAlmostEqual(f.position_optique(), 1200, delta=1)
        f.aller_a(1100); f.attendre()
        self.assertAlmostEqual(f.position_optique(), 1150, delta=1)


class SommetLarge(unittest.TestCase):
    """Sur une planète la courbe est large : tout près du sommet, le balayage fin est presque plat."""

    def _lancer(self, score, stop=None, rappel=None):
        f = FocuserSimule(21000, vitesse=1e7, jeu=0)
        cam = type("Cam", (), {"image": lambda s: np.zeros((4, 4), np.uint8)})()
        r = autofocus_complet(f, cam, images=1, jeu=0, stop=stop, rappel=rappel, mesure_serie=lambda serie, garder: score(f.position_optique()))
        return f, r

    def test_garde_le_sommet_du_balayage_large(self):
        f, r = self._lancer(lambda p: float(np.exp(-((p - 21350) / 800) ** 2)))
        self.assertFalse(r.plat)
        self.assertLess(abs(r.meilleur - 21350), 40)
        self.assertEqual(f.position(), r.meilleur)               # et le focuser y est vraiment

    def test_sans_aucun_sommet_il_le_dit_toujours(self):
        _, r = self._lancer(lambda p: 1.0)
        self.assertTrue(r.plat)

    def test_l_arret_reste_un_arret(self):
        stop, vus = threading.Event(), []

        def rappel(k, n, *_):
            vus.append(k)
            if len(vus) > 25:                                    # pendant le balayage fin
                stop.set()
        _, r = self._lancer(lambda p: float(np.exp(-((p - 21350) / 800) ** 2)), stop, rappel)
        self.assertTrue(r.annule)


class Autofocus(unittest.TestCase):
    def test_converge_sur_plusieurs_nuits(self):
        for graine, depart in [(0, 20800), (1, 21900), (2, 21000), (3, 22100)]:
            with self.subTest(graine=graine):
                f = FocuserSimule(depart, vitesse=1e7, jeu=40)
                cam = CameraSimulee(f, meilleur=21350, seeing=0.8, graine=graine)
                r = autofocus(f, cam, amplitude=1500, pas=150, images=10)
                self.assertFalse(r.annule)
                self.assertLess(abs(f.position_optique() - 21350), 60)

    def test_recentre_si_trop_loin(self):
        f = FocuserSimule(19000, vitesse=1e7, jeu=40)
        cam = CameraSimulee(f, meilleur=21350, seeing=0.8, graine=5)
        autofocus_complet(f, cam, amplitude=1200, pas=150, images=8)
        self.assertLess(abs(f.position_optique() - 21350), 60)

    def test_mauvaise_turbulence(self):
        f = FocuserSimule(20900, vitesse=1e7, jeu=40)
        cam = CameraSimulee(f, meilleur=21350, seeing=1.8, graine=7)
        autofocus(f, cam, amplitude=1500, pas=150, images=20)
        self.assertLess(abs(f.position_optique() - 21350), 120)


if __name__ == "__main__":
    unittest.main()
