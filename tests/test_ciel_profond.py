"""Ciel profond : mesure sur plusieurs étoiles, recalage des poses longues et comparaison des méthodes de
suivi en simulation (loi seule, guidage par les poses, guidage classique ou prédictif)."""

import unittest

import cv2
import numpy as np

from graviton_planetaire.camera import planete_modele
from graviton_planetaire.ciel_profond import CentreChamp, GuidageEtoiles, ReglagesGuidage, SuiviEtoiles, qualite_etoiles
from graviton_planetaire.ciel_profond_simulation import Seance, simuler
from graviton_planetaire.pec_simulation import ScenarioEQ5
from graviton_planetaire.stacking import empiler_poses_longues


def champ(dx=0.0, dy=0.0, n=25, graine=1, bruit=2.0, taille=(300, 400), sigma=1.6):
    rng = np.random.default_rng(graine)
    pos = rng.uniform(30, [taille[1] - 30, taille[0] - 30], (n, 2))
    flux = rng.uniform(200, 3000, n)
    yy, xx = np.mgrid[0:taille[0], 0:taille[1]].astype(np.float32)
    img = np.full(taille, 20.0, np.float32)
    for (x, y), f in zip(pos, flux):
        img += f / (2 * np.pi * sigma ** 2) * np.exp(-((xx - x - dx) ** 2 + (yy - y - dy) ** 2) / (2 * sigma ** 2))
    return img + np.random.default_rng(graine + 100).normal(0, bruit, taille).astype(np.float32)


class TestMesureEtoiles(unittest.TestCase):
    def test_decalage_sous_pixel(self):
        s = SuiviEtoiles(champ())
        dx, dy, n = s.mesurer(champ(3.4, -2.7))
        self.assertGreater(n, 10)
        self.assertAlmostEqual(dx, 3.4, delta=0.1)
        self.assertAlmostEqual(dy, -2.7, delta=0.1)

    def test_grand_saut(self):
        # Au-delà du rayon d'appariement (dither, coup de vent) : rattrapé par corrélation de phase.
        s = SuiviEtoiles(champ())
        dx, dy, n = s.mesurer(champ(25.0, 18.0))
        self.assertGreater(n, 5)
        self.assertAlmostEqual(dx, 25.0, delta=0.3)
        self.assertAlmostEqual(dy, 18.0, delta=0.3)

    def test_centre_champ_planete_ou_etoiles(self):
        c = CentreChamp()
        p0 = c(champ())
        p1 = c(champ(2.0, 1.0))
        self.assertAlmostEqual(p1[0] - p0[0], 2.0, delta=0.1)
        self.assertAlmostEqual(p1[1] - p0[1], 1.0, delta=0.1)
        jup = np.pad(planete_modele(120) * 200, 140)
        self.assertIsNotNone(CentreChamp()(jup))

    def test_empilement_recale_sur_les_etoiles(self):
        poses = [champ(dx, dy, graine=1) for dx, dy in ((0, 0), (4.2, -3.1), (-6.5, 2.4))]
        pile = empiler_poses_longues(poses)
        q = qualite_etoiles(pile)
        q0 = qualite_etoiles(poses[0])
        # Bien recalées, les étoiles de la pile restent aussi fines et rondes que sur une pose seule.
        self.assertLess(q["fwhm_px"], 1.15 * q0["fwhm_px"])
        self.assertLess(q["allongement"], 1.2)

    def test_qualite_detecte_le_file(self):
        rond = qualite_etoiles(champ())
        img = sum(champ(k * 0.8, 0.0) for k in range(8)) / 8.0
        # Filé de 5,6 px sur des étoiles de σ = 1,6 px : allongement théorique ~1,4 (constaté 1,33 contre 1,05).
        self.assertGreater(qualite_etoiles(img)["allongement"], rond["allongement"] + 0.2)


class TestSuiviCielProfond(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sc, seance = ScenarioEQ5(), Seance(pose_s=180.0, nb_poses=8)
        cls.r = {m: [simuler(m, sc, seance, g) for g in (0, 1)]
                 for m in ("sideral", "loi", "poses", "guidage", "guidage+loi")}

    def moy(self, m, k):
        return float(np.mean([x[k] for x in self.r[m]]))

    def test_classement_des_methodes(self):
        # Sans suivi corrigé, poses de 3 min inutilisables ; la loi apprise suffit à les rendre nettes.
        self.assertGreater(self.moy("sideral", "flou_median"), 3 * self.moy("loi", "flou_median"))
        # Guidage par les poses : même netteté que la loi seule, mais le champ ne dérive plus.
        self.assertLess(self.moy("poses", "derive_champ_max"), self.moy("loi", "derive_champ_max"))
        # Guidage avec la loi en anticipation : meilleur que le guidage classique.
        self.assertLess(self.moy("guidage+loi", "flou_median"), self.moy("guidage", "flou_median"))
        self.assertLess(self.moy("guidage", "derive_champ_max"), 2.0)

    def test_reglages_par_defaut(self):
        class _Ag:
            matrice_inv = np.eye(2)
            loi_suivi = None
        g = GuidageEtoiles(_Ag(), None, None)
        self.assertEqual(g.r.pose_guidage_s, ReglagesGuidage.classique().pose_guidage_s)


if __name__ == "__main__":
    unittest.main()
