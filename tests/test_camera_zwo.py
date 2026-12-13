"""Pilote ZWO contre un faux SDK (mêmes fonctions que zwoasi) et poses longues 16 bits du séquenceur."""

import sys
import tempfile
import threading
import types
import unittest

import numpy as np

from graviton_planetaire.camera import CameraSimulee, generer_catalogue_local
from graviton_planetaire.capture import lire_fits
from graviton_planetaire.ephemerides import coordonnees_cible
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.monture import MontureSimulee
from graviton_planetaire.sequenceur import EtapeSequence, Sequenceur, image_de_mesure


def faux_zwoasi(bayer=0, couleur=True):
    m = types.ModuleType("zwoasi")
    m.ASI_IMG_RAW8, m.ASI_IMG_RGB24, m.ASI_IMG_RAW16, m.ASI_IMG_Y8 = 0, 1, 2, 3
    m.ASI_EXP_IDLE, m.ASI_EXP_WORKING, m.ASI_EXP_SUCCESS, m.ASI_EXP_FAILED = 0, 1, 2, 3
    m.ASI_GAIN, m.ASI_EXPOSURE, m.ASI_BANDWIDTHOVERLOAD, m.ASI_TEMPERATURE = 0, 1, 6, 8
    m.journal = []
    m._init = [0]

    def init(dll):
        m._init[0] += 1
        if m._init[0] > 1:
            raise Exception("Library already initialized")
    m.init = init
    m.get_num_cameras = lambda: 1

    class Camera:
        def __init__(self, index):
            self.roi = (0, 0, 3864, 2192, 1, m.ASI_IMG_RAW8)
            self.video = False
            self.expo_us = 0
            self.statut = m.ASI_EXP_IDLE

        def get_camera_property(self):
            return {"Name": "ZWO ASI715MC", "MaxWidth": 3864, "MaxHeight": 2192, "IsColorCam": couleur,
                    "BayerPattern": bayer, "SupportedBins": [1, 2, 4, 0], "PixelSize": 1.45}

        def get_controls(self):
            return {"BandWidth": {"MinValue": 40, "MaxValue": 100}}

        def get_dropped_frames(self):
            return 0

        def set_control_value(self, c, v, auto=False):
            m.journal.append(("ctrl", c, v))
            if c == m.ASI_EXPOSURE:
                self.expo_us = v

        def get_control_value(self, c):
            return (215, False) if c == m.ASI_TEMPERATURE else (0, False)

        def set_roi(self, start_x=None, start_y=None, width=None, height=None, bins=None, image_type=None):
            assert not self.video, "set_roi pendant la vidéo"
            assert width % 8 == 0 and height % 2 == 0
            self.roi = (start_x, start_y, width, height, bins, image_type)
            m.journal.append(("roi", width, height, bins, image_type))

        def set_roi_start_position(self, x, y):
            assert x % 2 == 0 and y % 2 == 0
            _, _, w, h, b, t = self.roi
            assert x + w <= 3864 // b and y + h <= 2192 // b
            self.roi = (x, y, w, h, b, t)
            m.journal.append(("depart", x, y, self.video))

        def start_video_capture(self):
            self.video = True

        def stop_video_capture(self):
            self.video = False

        def capture_video_frame(self, timeout=None):
            _, _, w, h, _, t = self.roi
            assert self.video and t in (m.ASI_IMG_RAW8, m.ASI_IMG_RGB24)
            n = w * h * (3 if t == m.ASI_IMG_RGB24 else 1)
            return bytearray(np.full(n, 40, np.uint8).tobytes())

        def start_exposure(self, is_dark=False):
            assert not self.video and self.roi[5] == m.ASI_IMG_RAW16
            self.statut = m.ASI_EXP_WORKING
            self.attente = 2

        def get_exposure_status(self):
            if self.statut == m.ASI_EXP_WORKING:
                self.attente -= 1
                if self.attente <= 0:
                    self.statut = m.ASI_EXP_SUCCESS
            return self.statut

        def stop_exposure(self):
            self.statut = m.ASI_EXP_IDLE

        def get_data_after_exposure(self, buffer_=None):
            _, _, w, h, _, _ = self.roi
            return bytearray(np.arange(w * h, dtype=np.uint16).tobytes())

        def close(self):
            pass

    m.Camera = Camera
    return m


class TestCameraZWO(unittest.TestCase):
    def setUp(self):
        self.sdk = faux_zwoasi()
        sys.modules["zwoasi"] = self.sdk

    def tearDown(self):
        sys.modules.pop("zwoasi", None)

    def test_apercu_pose_binning(self):
        from graviton_planetaire.camera import CameraZWO
        cam = CameraZWO("ASICamera2.dll", couleur=True, binning=2)
        self.assertEqual(cam.binning, 2)
        self.assertEqual((cam.largeur, cam.hauteur), (1928, 1096))
        self.assertEqual(cam.motif_bayer, "RGGB")
        im = cam.image()
        self.assertEqual(im.shape, (1096, 1928, 3))
        self.assertEqual(im.dtype, np.uint8)
        pose = cam.pose_longue(1000)
        self.assertEqual(pose.dtype, np.uint16)
        self.assertEqual(pose.shape, (1096, 1928))
        # l'aperçu reprend en 8 bits, même binning, même temps de pose qu'avant
        self.assertTrue(cam._cam.video)
        self.assertEqual(cam._cam.roi[5], self.sdk.ASI_IMG_RGB24)
        self.assertEqual(cam._cam.expo_us, 8000)
        self.assertEqual(cam.image().shape, (1096, 1928, 3))
        self.assertAlmostEqual(cam.temperature_c(), 21.5)
        cam.definir_binning(1)
        self.assertEqual((cam.largeur, cam.hauteur), (3864, 2192))
        # deuxième caméra : la bibliothèque déjà chargée ne bloque pas
        CameraZWO("ASICamera2.dll", couleur=False)

    def test_reconnexion(self):
        from graviton_planetaire.camera import CameraZWO
        cam = CameraZWO("ASICamera2.dll", couleur=True, binning=2)
        cam.regler(exposition_ms=500.0, gain=200)
        ancienne = cam._cam
        cam.reconnecter()
        self.assertIsNot(cam._cam, ancienne)
        self.assertEqual(cam._cam.roi[4], 2)
        self.assertEqual(cam._cam.roi[5], self.sdk.ASI_IMG_RGB24)
        self.assertTrue(cam._cam.video)
        self.assertEqual(cam._cam.expo_us, 500000)
        self.assertEqual(cam.image().shape, (1096, 1928, 3))
        self.sdk.get_num_cameras = lambda: 0
        with self.assertRaises(RuntimeError):
            cam.reconnecter()

    def test_pose_interrompue(self):
        from graviton_planetaire.camera import CameraZWO
        cam = CameraZWO("ASICamera2.dll", couleur=True)
        stop = threading.Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            cam.pose_longue(120000, stop)
        self.assertTrue(cam._cam.video)


class TestPosesLongues16Bits(unittest.TestCase):
    def test_fits_16_bits_et_entete(self):
        ra, dec = coordonnees_cible("M51")
        m = MontureSimulee(ra, dec)
        f = FocuserSimule(21350)
        cat = generer_catalogue_local(ra, dec, rayon_deg=1.0, nb_etoiles=3000, graine=42)
        cam = CameraSimulee(f, monture=m, cible="M51", catalogue_etoiles=cat, cible_ra_deg=ra, cible_dec_deg=dec)
        with tempfile.TemporaryDirectory() as d:
            seq = Sequenceur(cam, f, m, dossier_sortie=d)
            seq.entete_commune = {"FOCALLEN": 1800, "XPIXSZ": 2.9}
            vus = []
            seq.apres_pose = lambda chemin, im, k, n: vus.append((k, n))
            et = EtapeSequence(nom="M51", filtre="L", mode="fits", nb_poses=3, exposition_ms=2000,
                               autofocus_debut=False, empiler_apres=True)
            res = seq.executer([et])
            self.assertEqual(len(res.fichiers), 3)
            self.assertEqual(vus, [(1, 3), (2, 3), (3, 3)])
            img, hdr = lire_fits(res.fichiers[0])
            self.assertEqual(img.dtype, np.uint16)
            self.assertEqual(int(hdr["FOCALLEN"]), 1800)
            self.assertIn("DATE-OBS", hdr)
            self.assertEqual(len(res.stacks), 1)

    def test_mesure_efface_le_damier(self):
        damier = np.zeros((40, 40), np.uint16)
        damier[::2, ::2] = 1000
        lisse = image_de_mesure(damier, "RGGB")
        self.assertLess(float(lisse[5:-5, 5:-5].std()), 1.0)
        self.assertIs(image_de_mesure(damier, None), damier)


if __name__ == "__main__":
    unittest.main()
