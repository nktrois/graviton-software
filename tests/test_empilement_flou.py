"""Empilement et recalage des couleurs sur des images très floues et bruitées (premières observations,
forte turbulence) : là où la corrélation de phase seule se trompe."""

import unittest

import cv2
import numpy as np

from graviton_planetaire.adc import _decalage_subpixel
from graviton_planetaire.camera import planete_modele
from graviton_planetaire.stacking import empiler_planetaire


def detail(im):
    l = im.mean(axis=2) if im.ndim == 3 else im
    b = cv2.GaussianBlur(l, (0, 0), 3) - cv2.GaussianBlur(l, (0, 0), 12)
    m = l > 0.5 * np.percentile(l, 99)
    return float(np.std(b[m]))


class TestEmpilementFlou(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        base = np.pad(planete_modele(240, couleur=True) * 200.0, ((80, 80), (80, 80), (0, 0)))
        self.verite = cv2.GaussianBlur(base, (0, 0), 3.0)
        self.frames = []
        for _ in range(40):
            flou = rng.uniform(5.0, 9.0)
            dx, dy = rng.uniform(-12, 12, 2)
            im = cv2.warpAffine(cv2.GaussianBlur(base, (0, 0), flou), np.float32([[1, 0, dx], [0, 1, dy]]),
                                base.shape[1::-1])
            im = im + rng.normal(0, 9.0, im.shape)
            self.frames.append(np.clip(im, 0, 255).astype(np.float32))

    def test_pile_plus_detaillee_que_la_meilleure_image(self):
        st = empiler_planetaire(self.frames, garder=0.3, taille_ap=48)
        meilleure = max(detail(f) for f in self.frames)
        self.assertGreater(detail(st.image), 0.9 * meilleure)

    def test_couleurs_sur_disque_tres_flou(self):
        a = cv2.GaussianBlur(self.verite[..., 1], (0, 0), 15)
        b = cv2.warpAffine(a, np.float32([[1, 0, 4.0], [0, 1, -3.0]]), a.shape[::-1])
        dx, dy = _decalage_subpixel(a, b)
        self.assertAlmostEqual(dx, 4.0, delta=0.5)
        self.assertAlmostEqual(dy, -3.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
