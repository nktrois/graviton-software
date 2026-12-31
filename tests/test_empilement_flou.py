"""Empilement et recalage des couleurs sur des images très floues et bruitées (premières observations,
forte turbulence) : là où la corrélation de phase seule se trompe."""

import unittest

import cv2
import numpy as np

from graviton_planetaire.recalage import _decalage_subpixel
from graviton_planetaire.camera import planete_modele
from graviton_planetaire.stacking import empiler_planetaire, trier_frames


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

    def test_tri_sur_toutes_les_scenes(self):
        """Planète, planète sombre, Lune qui remplit l'image : le classement suit le flou. Un nuage finit toujours dernier."""
        rng = np.random.default_rng(5)
        disque = cv2.cvtColor(np.pad(planete_modele(120, couleur=True) * 1.0, ((100, 100), (100, 100), (0, 0))).astype(np.float32), cv2.COLOR_RGB2GRAY)
        lune = np.zeros((700, 700), np.float32)
        for x, y, r, v in zip(rng.integers(0, 700, 400), rng.integers(0, 700, 400), rng.integers(4, 40, 400), rng.uniform(0.3, 1.0, 400)):
            cv2.circle(lune, (int(x), int(y)), int(r), float(v), -1)
        for nom, scene, pic in (("planète", disque, 160.0), ("planète sombre", disque, 45.0), ("Lune", lune, 180.0)):
            flous = rng.permutation(np.linspace(1.2, 4.0, 30))
            images = [cv2.GaussianBlur(scene * pic, (0, 0), float(f)) * rng.uniform(0.9, 1.1) + 4 for f in flous]
            images = [np.clip(i + rng.normal(0, 1, i.shape) * np.sqrt(0.25 * i + 1.5), 0, 255).astype(np.uint8) for i in images]
            images.append(np.clip(4 + rng.normal(0, 1.5, scene.shape), 0, 255).astype(np.uint8))
            rangs = [i for i, _ in trier_frames(images, 1.0)]
            self.assertEqual(rangs[-1], 30, nom)
            accord = np.corrcoef(np.arange(30), np.argsort(np.argsort(flous))[rangs[:-1]])[0, 1]
            self.assertGreater(accord, 0.98, nom)

    def test_tri_d_une_planete_tres_sombre(self):
        """Presque noyée dans le bruit, avec des flous voisins : il faut trier les détails, pas le bruit."""
        disque = cv2.cvtColor(np.pad(planete_modele(140, couleur=True) * 1.0, ((120, 120), (120, 120), (0, 0))).astype(np.float32), cv2.COLOR_RGB2GRAY)
        bonnes = []
        for graine in range(4):
            rng = np.random.default_rng(graine)
            flous = rng.permutation(np.linspace(3.0, 4.5, 60))
            images = [cv2.GaussianBlur(disque * 20, (0, 0), float(f)) * rng.uniform(0.9, 1.1) + 4 for f in flous]     # la transparence varie
            images = [np.clip(i + rng.normal(0, 1, i.shape) * np.sqrt(0.25 * i + 1.5), 0, 255).astype(np.uint8) for i in images]
            bonnes.append(len({i for i, _ in trier_frames(images, 1 / 3)} & set(np.argsort(flous)[:20].tolist())))
        self.assertGreater(np.mean(bonnes), 16)


if __name__ == "__main__":
    unittest.main()
