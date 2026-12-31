"""Fenêtre de capture matérielle (ZWO et simulation) et empilement d'un SER relu depuis le disque."""

import os
import sys
import tempfile
import unittest

import numpy as np

from graviton_planetaire.camera import CameraSimulee, fenetre_capteur
from graviton_planetaire.capture import EnregistreurSER, LecteurSER, lire_ser
from graviton_planetaire.ephemerides import coordonnees_cible
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.monture import MontureSimulee
from graviton_planetaire.nettete import centroide_planete, zone_planete
from graviton_planetaire.sequenceur import EtapeSequence, Sequenceur
from graviton_planetaire.stacking import empiler_ser
from tests.test_camera_zwo import faux_zwoasi


class TestFenetre(unittest.TestCase):
    def test_bornes(self):
        self.assertEqual(fenetre_capteur(3864, 2192, 640, 480), (1612, 856, 640, 480))
        x0, y0, w, h = fenetre_capteur(3864, 2192, 645, 481, cx=10, cy=2190)
        self.assertEqual((x0, y0, w, h), (0, 1712, 640, 480))
        self.assertEqual((w % 8, h % 2, x0 % 2, y0 % 2), (0, 0, 0, 0))

    def test_zwo(self):
        sys.modules["zwoasi"] = sdk = faux_zwoasi()
        try:
            from graviton_planetaire.camera import CameraZWO
            cam = CameraZWO("ASICamera2.dll", couleur=True)
            roi = cam.definir_roi(640, 480, cx=2000, cy=1000)
            self.assertEqual(roi, (1680, 760, 640, 480))
            self.assertEqual(cam._cam.roi[:4], roi)
            self.assertEqual(cam.image().shape, (480, 640, 3))
            self.assertTrue(cam._cam.video)
            cam.deplacer_roi(30, -20)
            self.assertEqual(cam.roi[:2], (1710, 740))
            self.assertIn(("depart", 1710, 740, True), sdk.journal)   # sans couper la vidéo
            pose = cam.pose_longue(500)                              # la pose garde la fenêtre
            self.assertEqual(pose.shape, (480, 640))
            cam.definir_roi(None)
            self.assertEqual((cam.largeur, cam.hauteur), (3864, 2192))
        finally:
            sys.modules.pop("zwoasi", None)


def station_planete(derive=1.2):
    ra, dec = coordonnees_cible("Jupiter")
    m = MontureSimulee(ra, dec, amplitude_ep_arcsec=0.0, derive_ra_arcsec_s=derive, derive_dec_arcsec_s=-derive / 2)
    f = FocuserSimule(21350, vitesse=40000)
    cam = CameraSimulee(f, monture=m, cible="Jupiter", cible_ra_deg=ra, cible_dec_deg=dec, echelle_arcsec_px=0.4,
                        couleur=True, largeur=960, hauteur=720)
    cam.seeing = 0.3
    return cam, f, m


class TestCaptureSER(unittest.TestCase):
    def capture(self, suivi):
        cam, f, m = station_planete()
        with tempfile.TemporaryDirectory() as d:
            seq = Sequenceur(cam, f, m, dossier_sortie=d)
            et = EtapeSequence(nom="Jupiter", mode="ser", nb_poses=400, exposition_ms=8, autofocus_debut=False,
                               roi_taille=(256, 256), suivi_roi=suivi, empiler_apres=True)
            res = seq.executer([et])
            frames, infos = lire_ser(res.fichiers[0])
            centres = [centroide_planete(im, zone_planete(im)) for im in (frames[0], frames[-1])]
            self.assertIsNone(cam.roi)                       # capteur entier rendu à la fin
            return infos, centres, res

    def test_fenetre_qui_suit_la_planete(self):
        infos, (c0, c1), res = self.capture(True)
        self.assertEqual((infos["largeur"], infos["hauteur"]), (256, 256))
        self.assertLess(np.hypot(c1[0] - 128, c1[1] - 128), 20)
        self.assertEqual(len(res.stacks), 1)
        self.assertEqual(res.stacks[0][1].image.shape[:2], (256, 256))

    def test_sans_suivi_la_planete_part(self):
        _, (c0, c1), _ = self.capture(False)
        self.assertGreater(np.hypot(c1[0] - c0[0], c1[1] - c0[1]), 20)


class TestEmpilementDisque(unittest.TestCase):
    def test_budget_memoire(self):
        cam, _, _ = station_planete(derive=0.0)
        with tempfile.TemporaryDirectory() as d:
            chemin = os.path.join(d, "a.ser")
            with EnregistreurSER(chemin, cam.largeur, cam.hauteur, couleur=True, roi_taille=(200, 200)) as ser:
                for _ in range(60):
                    ser.ajouter(cam.image())
            with LecteurSER(chemin) as lec:
                self.assertEqual(len(lec), 60)
                np.testing.assert_array_equal(lec.image(7), lire_ser(chemin)[0][7])
            st = empiler_ser(chemin, garder=0.5)
            self.assertEqual(st.nb_retenues, 30)
            # budget de 2 Mo : une image 200x200x3 en flottants x3 = 1,44 Mo -> une seule retenue
            st1 = empiler_ser(chemin, garder=0.5, budget_mo=2.0)
            self.assertEqual(st1.nb_retenues, 1)
            self.assertEqual(st1.image.shape[:2], (200, 200))



class TestSERBrut(unittest.TestCase):
    def test_bayer_relu_en_vraies_couleurs(self):
        rouge = np.zeros((48, 64, 3), np.uint8)
        rouge[..., 0], rouge[..., 1], rouge[..., 2] = 200, 60, 10
        brut = np.zeros((48, 64), np.uint8)                       # matrice RGGB de la scène rouge
        brut[0::2, 0::2], brut[0::2, 1::2] = 200, 60
        brut[1::2, 0::2], brut[1::2, 1::2] = 60, 10
        with tempfile.TemporaryDirectory() as d:
            chemin = os.path.join(d, "b.ser")
            with EnregistreurSER(chemin, 64, 48, couleur=True, bayer="RGGB") as ser:
                for _ in range(3):
                    ser.ajouter(brut)
            self.assertEqual(os.path.getsize(chemin), 178 + 3 * 64 * 48)   # un octet par pixel
            with LecteurSER(chemin) as lec:
                im = lec.image(1)
                self.assertEqual(lec.motif, "RGGB")
                self.assertEqual(im.shape, (48, 64, 3))
                np.testing.assert_array_equal(im[24, 32], [200, 60, 10])
                self.assertEqual(lec.image(1, dematricer_bayer=False).shape, (48, 64))
            frames, infos = lire_ser(chemin)
            np.testing.assert_array_equal(frames[0][24, 32], [200, 60, 10])
            self.assertEqual(infos["canaux"], 3)

    def test_zwo_capture_ser_en_brut(self):
        sys.modules["zwoasi"] = sdk = faux_zwoasi()
        try:
            from graviton_planetaire.camera import CameraZWO
            cam = CameraZWO("ASICamera2.dll", couleur=True)
            with tempfile.TemporaryDirectory() as d:
                seq = Sequenceur(cam, None, None, dossier_sortie=d)
                et = EtapeSequence(nom="J", mode="ser", nb_poses=10, exposition_ms=1, autofocus_debut=False,
                                   roi_taille=(320, 240), empiler_apres=False)
                res = seq.executer([et])
                with LecteurSER(res.fichiers[0]) as lec:
                    self.assertEqual((lec.motif, lec.largeur, lec.hauteur, len(lec)), ("RGGB", 320, 240, 10))
            self.assertFalse(cam.video_brute)                       # l'aperçu repasse en couleur
            self.assertEqual(cam._cam.roi[5], sdk.ASI_IMG_RGB24)
            self.assertIn(("roi", 320, 240, 1, sdk.ASI_IMG_RAW8), sdk.journal)
        finally:
            sys.modules.pop("zwoasi", None)


if __name__ == "__main__":
    unittest.main()
