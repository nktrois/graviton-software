"""Darks et flats : maîtres, correction d'un ciel vignetté avec pixels chauds, réglage du temps de flat."""

import os
import tempfile
import unittest

import numpy as np

from graviton_planetaire.calibration import Calibration, exposition_flat, maitre_dark, maitre_flat
from graviton_planetaire.capture import ecrire_fits

H, W = 120, 160
rng = np.random.default_rng(3)
yy, xx = np.mgrid[0:H, 0:W]
VIGNETAGE = 1.0 - 0.35 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 4
TEINTE = np.ones((H, W))
TEINTE[0::2, 0::2], TEINTE[1::2, 1::2] = 0.6, 0.8          # rouge et bleu moins sensibles que le vert
OFFSET = 800.0
LUEUR = 300.0 * np.exp(-xx / 25.0)                          # lueur d'ampli sur le bord gauche
CHAUDS = np.zeros((H, W))
CHAUDS[rng.integers(0, H, 40), rng.integers(0, W, 40)] = 5000.0


def pose(signal, avec_courant=True):
    courant = (LUEUR + CHAUDS) if avec_courant else 0.0
    im = signal * VIGNETAGE * TEINTE + OFFSET + courant + rng.normal(0, 8, (H, W))
    return np.clip(im, 0, 65535).astype(np.uint16)


def ecrire_serie(d, nom, images, hdr):
    chemins = []
    for k, im in enumerate(images):
        c = os.path.join(d, f"{nom}_{k}.fits")
        ecrire_fits(c, im, hdr)
        chemins.append(c)
    return chemins


class TestCalibration(unittest.TestCase):
    def test_ciel_redevient_plat(self):
        hdr = {"EXPTIME": 120.0, "GAIN": 120, "BAYERPAT": "RGGB"}
        with tempfile.TemporaryDirectory() as d:
            darks = ecrire_serie(d, "dark", [pose(0.0) for _ in range(9)], hdr)
            flats = ecrire_serie(d, "flat", [pose(20000.0, avec_courant=False) for _ in range(9)],
                                 {"EXPTIME": 0.5, "BAYERPAT": "RGGB"})
            dflats = ecrire_serie(d, "dflat", [pose(0.0, avec_courant=False) for _ in range(9)], {"EXPTIME": 0.5})
            dark, hd = maitre_dark(darks)
            flat, hf = maitre_flat(flats, dflats)
            cal = Calibration(dark, flat, hd, hf)
            cal.sauver(os.path.join(d, "maitres"))
            cal = Calibration.charger(os.path.join(d, "maitres"))
            self.assertIn("9 poses", cal.resume())
            brute = pose(3000.0)
            corrigee = cal.appliquer(brute, hdr).astype(np.float64)
            # sans correction : vignetage, teinte de la matrice, lueur et pixels chauds
            for canal in ((0, 1), (1, 0)):                     # les deux verts
                c = corrigee[canal[0]::2, canal[1]::2]
                self.assertLess(np.std(c) / np.mean(c), 0.03)
            brut_vert = brute[0::2, 1::2].astype(np.float64) - OFFSET
            self.assertGreater(np.std(brut_vert) / np.mean(brut_vert), 0.08)
            # le flat corrige le vignetage sans toucher à la couleur : les rapports entre canaux restent
            # ceux du capteur (rouge 0,6, bleu 0,8 du vert), la balance des blancs se fait ensuite
            r, v1, v2, b = (np.median(corrigee[a::2, c::2]) for a, c in ((0, 0), (0, 1), (1, 0), (1, 1)))
            self.assertAlmostEqual(r / v1, 0.6, delta=0.03)
            self.assertAlmostEqual(b / v2, 0.8, delta=0.03)
            # pixels chauds partis
            self.assertLess(corrigee[CHAUDS > 0].max(), 1.3 * np.median(corrigee))
            self.assertEqual(corrigee.shape, (H, W))

    def test_dark_d_un_autre_temps_de_pose(self):
        with tempfile.TemporaryDirectory() as d:
            darks = ecrire_serie(d, "dark", [pose(0.0) for _ in range(3)], {"EXPTIME": 60.0})
            cal = Calibration(*maitre_dark(darks)[:1], hdr_dark={"EXPTIME": 60.0})
            brute = pose(3000.0)
            sortie = cal.appliquer(brute, {"EXPTIME": 120.0})
            np.testing.assert_array_equal(sortie, brute)
            self.assertTrue(cal.avertissements)

    def test_temps_de_flat(self):
        class Lineaire:
            def pose_longue(self, t, stop=None):
                return np.full((10, 10), min(65535, 300 + 90 * t), np.uint16)
        t = exposition_flat(Lineaire(), cible=0.45)
        self.assertAlmostEqual(300 + 90 * t, 0.45 * 65535, delta=0.05 * 65535)



class TestSequenceCalibree(unittest.TestCase):
    def test_la_sequence_applique_la_calibration(self):
        from graviton_planetaire.camera import CameraSimulee, generer_catalogue_local
        from graviton_planetaire.capture import lire_fits
        from graviton_planetaire.ephemerides import coordonnees_cible
        from graviton_planetaire.focuser import FocuserSimule
        from graviton_planetaire.monture import MontureSimulee
        from graviton_planetaire.sequenceur import EtapeSequence, Sequenceur
        ra, dec = coordonnees_cible("M51")
        m = MontureSimulee(ra, dec, amplitude_ep_arcsec=0.0)
        cat = generer_catalogue_local(ra, dec, rayon_deg=1.0, nb_etoiles=3000, graine=42)
        cam = CameraSimulee(FocuserSimule(21350), monture=m, cible="M51", catalogue_etoiles=cat,
                            cible_ra_deg=ra, cible_dec_deg=dec)
        piles = []
        for cal in (None, Calibration(flat=np.full((cam.hauteur, cam.largeur), 2.0, np.float32))):
            with tempfile.TemporaryDirectory() as d:
                seq = Sequenceur(cam, None, m, dossier_sortie=d)
                seq.calibration = cal
                et = EtapeSequence(nom="M51", mode="fits", nb_poses=3, exposition_ms=2000, autofocus_debut=False)
                res = seq.executer([et])
                piles.append(float(np.median(res.stacks[0][1])))
                brut = lire_fits(res.fichiers[0])[0]
                self.assertGreater(float(np.median(brut)), 0.8 * piles[0])   # le FITS reste brut
        self.assertAlmostEqual(piles[1] / piles[0], 0.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
