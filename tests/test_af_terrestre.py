"""Autofocus sur une cible terrestre de jour qui remplit le champ : mesure Tenengrad sur toute l'image.

De jour, sur des branches sombres sur un ciel couvert, la mesure planétaire (même sur l'image inversée)
n'avait aucun lien avec la netteté (corrélation −0,06 sur 793 points), alors que Tenengrad donnait une cloche
nette à chaque balayage. Ces tests vérifient la mesure sur les vraies images de cette séance, puis
l'autofocus complet avec cette mesure sur une scène synthétique qui remplit le champ.
"""

import os
import unittest

import cv2
import numpy as np

from graviton_planetaire.autofocus import JEU_APPROCHE, autofocus_complet
from graviton_planetaire.nettete import inverser, nettete, tenengrad, tenengrad_serie, zone_planete

IMAGES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "docs", "donnees_terrain", "2026-12-13", "images")
FOYER = 25468


def branches(flou: float, rng, lumiere: float = 1.0) -> np.ndarray:
    """Un treillis de branches sombres sur ciel clair, qui remplit toute l'image."""
    img = np.full((240, 320), 200.0, np.float32)
    r = np.random.default_rng(7)
    for _ in range(60):
        x0, y0 = r.integers(0, 320), r.integers(0, 240)
        x1, y1 = x0 + r.integers(-120, 120), y0 + r.integers(-90, 90)
        cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), 40.0, int(r.integers(1, 4)))
    if flou > 0.05:
        img = cv2.GaussianBlur(img, (0, 0), flou)
    img = img * lumiere + rng.normal(0.0, 3.0, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


class FocuserFaux:
    position_max = 60000

    def __init__(self, p, jeu=0):
        self.p, self.jeu, self.moteur, self.dernier_sens = p, jeu, p, 1

    def aller_a(self, p):
        p = int(p)
        sens = 1 if p >= self.moteur else -1
        if sens != self.dernier_sens:             # jeu : à l'inversion, l'optique ne suit qu'après `jeu` pas
            self.p += sens * max(0, abs(p - self.moteur) - self.jeu)
        else:
            self.p += p - self.moteur
        self.moteur, self.dernier_sens = p, sens

    def position(self):
        return self.moteur

    def en_mouvement(self):
        return False

    def arreter(self):
        pass


class CameraFausse:
    def __init__(self, focuser, lumiere=None):
        self.f, self.rng, self.lumiere, self.k = focuser, np.random.default_rng(3), lumiere, 0
        self.gain = 100

    def image(self):
        self.k += 1
        l = 1.0 if self.lumiere is None else self.lumiere(self.k)
        return branches(0.4 + abs(self.f.p - FOYER) / 150.0, self.rng, l)


@unittest.skipUnless(os.path.isdir(IMAGES), "images de la séance du 13/12 absentes")
class TestImagesReelles(unittest.TestCase):
    def charger(self, nom):
        return cv2.cvtColor(cv2.imread(os.path.join(IMAGES, nom)), cv2.COLOR_BGR2RGB)

    def test_tenengrad_distingue_le_foyer(self):
        foyer = tenengrad(self.charger("foyer_25468_brute.jpg"))
        flou = tenengrad(self.charger("defocalisee_23900_brute.jpg"))
        self.assertGreater(foyer, 5 * flou)

    def test_la_zone_planetaire_couvre_toute_l_image_inversee(self):
        """La cause de l'échec du 13/12 : plus de fond pour estimer le bruit."""
        for nom in ("foyer_25468_brute.jpg", "defocalisee_23900_brute.jpg"):
            img = cv2.cvtColor(self.charger(nom), cv2.COLOR_RGB2GRAY)
            self.assertEqual(zone_planete(inverser(img)), (0, 0, img.shape[1], img.shape[0]))

    def test_identique_a_la_reference_du_terrain(self):
        """Même calcul que balayage_fin.tenengrad (relecture Gemini : flottant avant la réduction)."""
        ref = os.path.join(os.path.dirname(IMAGES), "balayage_fin.py")
        src = open(ref, encoding="utf-8").read()
        debut = src.index("def tenengrad(")
        fin = src.index("\n\n\n", debut)
        espace = {"cv2": cv2, "np": np}
        exec(src[debut:fin], espace)
        for nom in ("foyer_25468_brute.jpg", "defocalisee_23900_brute.jpg"):
            img = self.charger(nom)
            self.assertAlmostEqual(tenengrad(img), espace["tenengrad"](img), delta=1e-3 * espace["tenengrad"](img))

    def test_tenengrad_insensible_a_l_inversion(self):
        img = cv2.cvtColor(self.charger("foyer_25468_brute.jpg"), cv2.COLOR_RGB2GRAY)
        self.assertGreater(tenengrad(inverser(img)), 0.0)


class TestAutofocusTerrestre(unittest.TestCase):
    def test_mesure_planetaire_perdue_tenengrad_en_cloche(self):
        rng = np.random.default_rng(2)
        ecarts = (-900, -450, 0, 450, 900)
        t = [tenengrad(branches(0.4 + abs(d) / 150.0, rng)) for d in ecarts]
        self.assertEqual(int(np.argmax(t)), 2)
        self.assertGreater(t[2], 3 * t[0])
        _, _, w, h = zone_planete(inverser(branches(0.4, rng)))
        self.assertGreater(w * h, 0.75 * 320 * 240)          # presque toute l'image : plus de fond
        self.assertGreaterEqual(nettete(branches(0.4, rng)), 0.0)

    def test_autofocus_complet_trouve_le_foyer(self):
        f = FocuserFaux(FOYER - 700)
        r = autofocus_complet(f, CameraFausse(f), amplitude=1500, pas=150, images=2,
                              mesure_serie=tenengrad_serie)
        self.assertLess(abs(f.p - FOYER), 60)
        self.assertFalse(r.annule)

    def test_jeu_de_257_pas_rattrape(self):
        """Avec le jeu mesuré sur le Mak 150, l'approche par le bas place bien l'optique au foyer."""
        self.assertGreater(JEU_APPROCHE, 257 + 3 * 20)
        f = FocuserFaux(FOYER - 700, jeu=257)
        autofocus_complet(f, CameraFausse(f), amplitude=1500, pas=150, images=2,
                          mesure_serie=tenengrad_serie)
        self.assertLess(abs(f.p - FOYER), 60)

    def test_lumiere_qui_baisse_pendant_le_balayage(self):
        """Ciel qui s'assombrit de 30 % pendant l'autofocus : la normalisation garde le foyer."""
        f = FocuserFaux(FOYER - 700)
        cam = CameraFausse(f, lumiere=lambda k: max(0.7, 1.0 - k * 0.002))
        autofocus_complet(f, cam, amplitude=1500, pas=150, images=2, mesure_serie=tenengrad_serie)
        self.assertLess(abs(f.p - FOYER), 80)


if __name__ == "__main__":
    unittest.main()
