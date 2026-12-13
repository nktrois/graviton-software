"""ASCOM Alpaca : client, pilotes monture / focuser / caméra / roue, contre le serveur simulé."""

import threading
import unittest

import numpy as np

from graviton_planetaire.alpaca import ClientAlpaca, ErreurAlpaca, decouvrir, ecrire_imagebytes, lire_imagebytes
from graviton_planetaire.alpaca_simule import ServeurAlpacaSimule
from graviton_planetaire.appareils_alpaca import (CameraAlpaca, FocuserAlpaca, MontureAlpaca, RoueAlpaca,
                                                  V_SID_DEG_S)
from graviton_planetaire.catalogue_ciel import precesser


class TestImageBytes(unittest.TestCase):
    def test_aller_retour(self):
        for img in (np.arange(12, dtype=np.uint16).reshape(3, 4),
                    np.arange(24, dtype=np.uint8).reshape(2, 4, 3)):
            np.testing.assert_array_equal(lire_imagebytes(ecrire_imagebytes(img)), img)


class TestAlpaca(unittest.TestCase):
    def setUp(self):
        self.serveur = ServeurAlpacaSimule().demarrer()
        self.etat = self.serveur.etat
        self.client = ClientAlpaca("127.0.0.1", self.serveur.port)

    def tearDown(self):
        self.serveur.arreter()

    def test_liste_et_erreurs(self):
        types = sorted(a["DeviceType"] for a in self.client.appareils())
        self.assertEqual(types, ["Camera", "Filterwheel", "Focuser", "Telescope"])
        with self.assertRaises(ErreurAlpaca):
            self.client.lire("telescope", 0, "inexistant")
        with self.assertRaises(ErreurAlpaca):
            ClientAlpaca("127.0.0.1", 1, delai_s=0.5).appareils()

    def test_monture(self):
        m = MontureAlpaca(self.client)
        self.assertTrue(self.etat.connecte["telescope"])
        m.aller_a(150.0, 30.0)                       # sort du parc, lance le suivi, pointe
        self.assertFalse(self.etat.parquee)
        self.assertTrue(self.etat.suivi)
        self.assertTrue(m.en_mouvement())
        m.attendre(5)
        ra, dec = m.position()
        self.assertAlmostEqual(ra, 150.0, places=6)
        self.assertAlmostEqual(dec, 30.0, places=6)
        m.impulsion_guidage("w", 250)
        m.impulsion_guidage("n", 100)
        self.assertEqual(self.etat.impulsions, [(3, 250), (0, 100)])
        m.vitesse_manuelle(16, -8)
        self.assertAlmostEqual(self.etat.vitesses_axes[0], 16 * V_SID_DEG_S)
        self.assertAlmostEqual(self.etat.vitesses_axes[1], -8 * V_SID_DEG_S)
        m.arreter()
        self.assertEqual(self.etat.vitesses_axes, {0: 0.0, 1: 0.0})
        m.suivi("lunar")
        self.assertEqual(self.etat.vitesse_suivi, 1)
        m.suivi("off")
        self.assertFalse(self.etat.suivi)
        self.assertEqual(m.definir_site_heure(48.0, 2.0), 3)
        self.assertIn(m.cote_pilier(), ("est", "ouest"))
        self.assertTrue(m.parquer(2.0))
        self.assertTrue(self.etat.parquee)
        m.fermer()
        self.assertFalse(self.etat.connecte["telescope"])

    def test_monture_j2000(self):
        self.etat.j2000 = True
        m = MontureAlpaca(self.client)
        m.synchroniser(83.0, 22.0)                   # coordonnées de la date → la monture reçoit du J2000
        ra_j2000 = self.etat.ra_h * 15.0
        self.assertNotAlmostEqual(ra_j2000, 83.0, places=2)
        ra, dec = precesser(ra_j2000, self.etat.dec)
        self.assertAlmostEqual(ra, 83.0, places=4)
        ra, dec = m.position()                       # et la relecture revient en coordonnées de la date
        self.assertAlmostEqual(ra, 83.0, places=4)
        self.assertAlmostEqual(dec, 22.0, places=4)

    def test_focuser(self):
        f = FocuserAlpaca(self.client)
        f.aller_a(30000)
        self.assertTrue(f.en_mouvement())
        f.attendre(5)
        self.assertEqual(f.position(), 30000)
        f.aller_a(99999)                             # borné à MaxStep
        self.assertEqual(self.etat.foc_pos, 50000)
        self.assertEqual(f.telemetrie()["pos"], 50000)

    def test_roue(self):
        r = RoueAlpaca(self.client)
        self.assertEqual(r.filtres(), ["L", "R", "G", "B"])
        r.aller_a(2)                                 # attend la fin de rotation (position -1 entre-temps)
        self.assertEqual(r.courant(), 2)

    def test_camera(self):
        c = CameraAlpaca(self.client)
        self.assertEqual((c.largeur, c.hauteur), (64, 48))
        self.assertEqual(c.motif_bayer, "RGGB")
        self.assertAlmostEqual(c.taille_pixel_um, 2.9)
        img = c.pose_longue(50)
        self.assertEqual(img.shape, (48, 64))
        self.assertEqual(img.dtype, np.uint16)
        self.assertEqual(int(img[5, 7]), 7 + 100 * 5)   # bonne orientation : ligne = y, colonne = x
        c.definir_roi(16, 8, cx=40, cy=20)
        self.assertEqual(self.etat.cadre["numx"], 16)
        img = c.pose_longue(10)
        self.assertEqual(img.shape, (8, 16))
        self.assertEqual(int(img[0, 0]), 32 + 100 * 16)
        self.assertEqual(c.image().shape, (8, 16, 3))   # aperçu dématricé
        c.definir_roi()
        self.assertEqual(c.definir_binning(2), 2)
        self.assertEqual((c.largeur, c.hauteur), (32, 24))
        c.regler(gain=250)
        self.assertEqual(self.etat.gain, 250)
        c.regler_refroidissement(True, -10)
        e = c.refroidissement()
        self.assertTrue(e["actif"])
        self.assertEqual(e["consigne"], -10.0)

    def test_image_en_bandes(self):
        """Une grosse image coupée en route (antivirus) est redemandée en bandes et recollée."""
        complete = self.etat.image()
        img, en_bandes = self.client._image(0, "1/4")
        self.assertTrue(en_bandes)
        np.testing.assert_array_equal(img, complete[12:24])
        vraie, appels = self.client._image, []

        def coupee(numero, bande=None):
            appels.append(bande)
            if bande is None or len(appels) == 3:      # l'image entière, puis une bande, sont coupées
                raise ConnectionResetError("coupé")
            return vraie(numero, bande)
        self.client._image = coupee
        np.testing.assert_array_equal(self.client.image_binaire(0, 4 * 2 ** 20 * 3), complete)
        self.assertEqual(appels, [None, "0/3", "1/3", "1/3", "2/3"])

    def test_pose_interrompue(self):
        c = CameraAlpaca(self.client)
        stop = threading.Event()
        threading.Timer(0.2, stop.set).start()
        with self.assertRaises(InterruptedError):
            c.pose_longue(10000, stop)
        self.assertFalse(self.etat.pose_lancee)


class TestFenetreAlpaca(unittest.TestCase):
    def test_connexion_par_alpaca(self):
        import os
        import time
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ["GRAVITON_SANS_DIALOGUE"] = "1"
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from graviton_planetaire import app as a
        erreurs = []
        avertir = a.QMessageBox.warning
        a.QMessageBox.warning = lambda *x: erreurs.append(x[1:])     # une boîte modale bloquerait le test
        s = ServeurAlpacaSimule().demarrer()
        try:
            w = a.Fenetre()
            w.ed_alpaca.setText(f"127.0.0.1:{s.port}")
            w._lire_serveur_alpaca(w.ed_alpaca.text())
            for cb in w.cb_alpaca.values():
                self.assertEqual(cb.count(), 2)
                self.assertEqual(cb.currentIndex(), 1)
            w.mode.setCurrentIndex(0)
            w._connecter()
            self.assertIsInstance(w.monture, MontureAlpaca)
            self.assertIsInstance(w.focuser, FocuserAlpaca)
            self.assertIsInstance(w.camera, CameraAlpaca)
            self.assertIsInstance(w.roue, RoueAlpaca)
            self.assertEqual(erreurs, [])
            self.assertFalse(w.bt_capture_distante.isEnabled())   # serveur sans capture sur place
            for _ in range(20):                      # le flux d'images tourne par le réseau
                app.processEvents()
                time.sleep(0.05)
            self.assertTrue(s.etat.pose_lancee)
            w._deconnecter()
            self.assertFalse(s.etat.connecte["camera"])
            self.assertFalse(s.etat.connecte["telescope"])
        finally:
            a.QMessageBox.warning = avertir
            s.arreter()




class TestDecouverte(unittest.TestCase):
    def test_decouverte(self):
        try:
            s = ServeurAlpacaSimule(decouverte=True, port_decouverte=32299).demarrer()
        except OSError:
            self.skipTest("port UDP indisponible")
        try:
            import graviton_planetaire.alpaca as a
            ancien, a.PORT_DECOUVERTE = a.PORT_DECOUVERTE, 32299
            try:
                trouves = decouvrir(1.0, "127.0.0.1")
            finally:
                a.PORT_DECOUVERTE = ancien
            self.assertIn(s.port, [p for _, p in trouves])
        finally:
            s.arreter()


if __name__ == "__main__":
    unittest.main()
