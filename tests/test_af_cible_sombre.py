"""Autofocus sur une cible sombre sur fond clair (clocher sur le ciel de jour) : image inversée."""

import unittest

import cv2
import numpy as np

from graviton_planetaire.autofocus import CameraInversee, autofocus_complet
from graviton_planetaire.nettete import inverser, nettete, zone_planete

FOYER = 26000


def clocher(flou: float, rng) -> np.ndarray:
    """Ciel clair (uint16), clocher sombre avec des détails, flou selon la distance au foyer, bruit."""
    img = np.full((240, 320), 40000.0, np.float32)
    img[60:220, 140:180] = 6000.0                       # tour
    img[30:60, 150:170] = 6000.0                        # flèche
    for y in range(80, 210, 20):                        # abat-sons et fenêtres : les détails
        img[y:y + 6, 148:172] = 14000.0
    if flou > 0.05:
        img = cv2.GaussianBlur(img, (0, 0), flou)
    img += rng.normal(0.0, 300.0, img.shape).astype(np.float32)
    return np.clip(img, 0, 65535).astype(np.uint16)


class FocuserFaux:
    position_max = 60000

    def __init__(self, p):
        self.p = p

    def aller_a(self, p):
        self.p = int(p)

    def position(self):
        return self.p

    def en_mouvement(self):
        return False

    def arreter(self):
        pass


class CameraFausse:
    def __init__(self, focuser):
        self.focuser, self.rng = focuser, np.random.default_rng(3)
        self.gain = 100

    def image(self):
        return clocher(0.3 + abs(self.focuser.p - FOYER) / 150.0, self.rng)


class TestCibleSombre(unittest.TestCase):
    def test_sans_inversion_la_zone_mesuree_est_le_ciel(self):
        """Sans inversion, l'objet « le plus clair » est le ciel : la zone couvre toute l'image et la mesure
        est bien plus faible (sur le terrain du 12/12, elle était même nulle ou instable)."""
        rng = np.random.default_rng(1)
        img = clocher(0.3, rng)
        self.assertEqual(zone_planete(img), (0, 0, 320, 240))
        x, y, w, h = zone_planete(inverser(img))
        self.assertTrue(x <= 140 and x + w >= 180 and w < 120)     # la zone entoure le clocher
        self.assertGreater(nettete(inverser(img)), 10 * nettete(img))

    def test_inversion_donne_un_pic_au_foyer(self):
        rng = np.random.default_rng(2)
        scores = [nettete(inverser(clocher(0.3 + abs(d) / 150.0, rng))) for d in (-900, -450, 0, 450, 900)]
        self.assertEqual(int(np.argmax(scores)), 2)
        self.assertGreater(scores[2], 2 * scores[0])

    def test_inverser_garde_le_type_et_le_fond_pres_de_zero(self):
        img = clocher(0.3, np.random.default_rng(4))
        neg = inverser(img)
        self.assertEqual(neg.dtype, img.dtype)
        self.assertLess(float(np.median(neg)), 0.1 * float(neg.max()))

    def test_autofocus_complet_trouve_le_foyer(self):
        f = FocuserFaux(FOYER + 700)
        r = autofocus_complet(f, CameraInversee(CameraFausse(f)), amplitude=1500, pas=150, images=2, jeu=120)
        self.assertFalse(r.plat)
        self.assertLess(abs(r.meilleur - FOYER), 60)

    def test_camera_inversee_transmet_le_reste(self):
        c = CameraInversee(CameraFausse(FocuserFaux(0)))
        self.assertEqual(c.gain, 100)


class TestFluxInverse(unittest.TestCase):
    """Le flux en direct affiche et mesure le négatif quand la case est cochée."""

    def test_flux_inverse_le_clocher(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        QApplication.instance() or QApplication([])
        from graviton_planetaire.app import Flux

        class Cam:
            def image(self_):
                return clocher(0.3, np.random.default_rng(5))

        recu = []
        f = Flux(Cam())
        f.inverser = True
        f.image_prete.connect(lambda img, zone, score, m: (recu.append((img, zone, score)), setattr(f, "actif", False)))
        f.run()
        img, zone, score = recu[0]
        self.assertLess(float(np.median(img)), 0.1 * float(img.max()))    # fond devenu sombre
        self.assertIsNotNone(zone)
        self.assertGreater(score, 0.0)


if __name__ == "__main__":
    unittest.main()
