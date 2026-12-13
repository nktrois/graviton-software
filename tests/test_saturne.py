"""Saturne aux anneaux presque par la tranche (2025-2026) : la ligne des anneaux devant le globe ne doit
pas être prise pour des nuages hauts dans le relief."""

import unittest

import cv2
import numpy as np

from graviton_planetaire.traitement import _separer_anneaux


class TestSaturne(unittest.TestCase):
    def test_separe_globe_et_anneaux_par_la_tranche(self):
        m = np.zeros((400, 400), np.uint8)
        cv2.ellipse(m, (200, 200), (90, 82), 35, 0, 360, 1, -1)
        cv2.line(m, (60, 102), (340, 298), 1, 3)
        globe, bande = _separer_anneaux(m)
        self.assertIsNotNone(bande)
        # La bande suit la ligne des anneaux et couvre peu du globe.
        self.assertGreater(float(bande[200, 200]), 0.9)
        self.assertLess(float(bande[150, 260]), 0.1)
        self.assertLess(float(np.mean(bande[globe > 0] > 0.5)), 0.15)

    def test_disque_seul_inchange(self):
        m = np.zeros((300, 300), np.uint8)
        cv2.circle(m, (150, 150), 100, 1, -1)
        globe, bande = _separer_anneaux(m)
        self.assertIsNone(bande)
        self.assertEqual(int(globe.sum()), int(m.sum()))


if __name__ == "__main__":
    unittest.main()
