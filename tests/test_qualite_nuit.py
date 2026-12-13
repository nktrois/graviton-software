"""Qualité de chaque pose (nuages, flou), empilement en direct et seeing planétaire."""

import unittest

import numpy as np

from graviton_planetaire.camera import CameraSimulee, generer_catalogue_local
from graviton_planetaire.ephemerides import coordonnees_cible
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.monture import MontureSimulee
from graviton_planetaire.qualite_nuit import EmpilementDirect, Seeing, SuiviQualite


def champ():
    ra, dec = coordonnees_cible("M51")
    m = MontureSimulee(ra, dec, amplitude_ep_arcsec=0.0)
    cat = generer_catalogue_local(ra, dec, rayon_deg=1.0, nb_etoiles=3000, graine=42)
    f = FocuserSimule(21350, vitesse=40000)
    cam = CameraSimulee(f, monture=m, cible="M51", catalogue_etoiles=cat, cible_ra_deg=ra, cible_dec_deg=dec)
    cam.regler(exposition_ms=2000)
    return cam, f


class TestQualite(unittest.TestCase):
    def test_nuages_et_flou(self):
        cam, f = champ()
        q = SuiviQualite()
        notes = [q.evaluer(cam.image()).note for _ in range(4)]
        self.assertEqual(notes[:3], ["référence"] * 3)
        self.assertEqual(notes[3], "bonne")
        # voile nuageux : fond qui monte, étoiles éteintes à 85 %
        im = cam.image().astype(np.float32)
        rng = np.random.default_rng(0)
        voile = np.clip(0.15 * im + 50 + rng.normal(0, 7, im.shape), 0, 255).astype(np.uint8)
        nuage = q.evaluer(voile)
        self.assertEqual(nuage.note, "nuages")
        self.assertFalse(nuage.a_empiler)
        f.aller_a(21350 + 300)              # mise au point qui a glissé
        f.attendre()
        self.assertEqual(q.evaluer(cam.image()).note, "floue")
        self.assertIn("étoiles", nuage.texte())


def bruit(im):
    """Bruit de fond : écart absolu médian après avoir retiré les détails (étoiles, galaxie)."""
    import cv2
    r = im.astype(np.float32) - cv2.medianBlur(im.astype(np.float32), 5)
    return float(np.median(np.abs(r - np.median(r))))


class TestEmpilementDirect(unittest.TestCase):
    def test_le_bruit_baisse_et_le_satellite_part(self):
        cam, _ = champ()
        pile = EmpilementDirect()
        seule = cam.image().astype(np.float32)
        pile.ajouter(seule)
        for k in range(11):
            im = cam.image().astype(np.float32)
            if k == 8:
                im[200:203, :] = 255.0      # traînée de satellite
            pile.ajouter(im)
        img = pile.image()
        self.assertLess(bruit(img), 0.6 * bruit(seule))
        self.assertLess(np.median(img[200:203, 40:-40]), np.median(img) + 15)
        self.assertEqual(pile.n, 12)


class TestSeeing(unittest.TestCase):
    def test_indice(self):
        ra, dec = coordonnees_cible("Jupiter")
        m = MontureSimulee(ra, dec, amplitude_ep_arcsec=0.0)
        cam = CameraSimulee(FocuserSimule(21350), monture=m, cible="Jupiter", cible_ra_deg=ra, cible_dec_deg=dec,
                            echelle_arcsec_px=0.4)
        s = Seeing(tous_les=1)
        cam.seeing = 0.3
        bon = [s.mesurer(cam.image()) for _ in range(5)]
        cam.seeing = 3.0
        mauvais = [s.mesurer(cam.image()) for _ in range(5)]
        self.assertGreater(np.median(bon), np.median(mauvais) + 15)
        self.assertLessEqual(max(bon + mauvais), 100.0)
        self.assertIn("seeing", s.resume())


if __name__ == "__main__":
    unittest.main()
