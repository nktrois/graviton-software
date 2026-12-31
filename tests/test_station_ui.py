import os
import tempfile
import unittest

import numpy as np

from graviton_planetaire.station_ui import PROFILS_DEFAUT, ProfilOptique, charger_profils, etirer_auto, sauver_profils


class TestProfils(unittest.TestCase):
    def test_mak_planetaire(self):
        p = PROFILS_DEFAUT[0]
        self.assertAlmostEqual(p.rapport_f, 12.0)
        self.assertAlmostEqual(p.echelle_arcsec_px, 0.332, places=3)
        self.assertAlmostEqual(p.pouvoir_separateur_arcsec, 0.92, places=2)

    def test_binning_ne_change_pas_le_champ(self):
        a, b = PROFILS_DEFAUT[0], PROFILS_DEFAUT[1]
        self.assertAlmostEqual(b.echelle_arcsec_px, 2 * a.echelle_arcsec_px)
        self.assertAlmostEqual(a.champ_deg[0], b.champ_deg[0])

    def test_sauver_puis_charger(self):
        with tempfile.TemporaryDirectory() as d:
            chemin = os.path.join(d, "profils.json")
            perso = PROFILS_DEFAUT + [ProfilOptique("Lunette 80/480", 480, 80, 3.76, 6248, 4176, "ciel_profond")]
            sauver_profils(perso, chemin)
            relus = charger_profils(chemin)
            self.assertEqual([p.nom for p in relus], [p.nom for p in perso])
            self.assertAlmostEqual(relus[-1].focale_mm, 480)


class TestEtirement(unittest.TestCase):
    def test_fond_amene_vers_le_gris(self):
        rng = np.random.default_rng(0)
        img = rng.normal(1000, 20, (200, 300)).clip(0, 65535).astype(np.uint16)
        img[100, 150] = 40000
        out = etirer_auto(img)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(40 < np.median(out) < 100)
        self.assertGreater(out[100, 150], 240)



class TestRaquette(unittest.TestCase):
    def test_vitesses_de_la_monture(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QWidget
        from graviton_planetaire.monture import MontureLX200, MontureSimulee
        from graviton_planetaire.station_ui import Raquette
        app = QApplication.instance() or QApplication([])
        r = Raquette(QWidget())
        self.assertEqual(r._multiplicateur(), 16.0)
        r.maj_vitesses(MontureLX200.VITESSES_MANUELLES)
        self.assertEqual(r.cb_vitesse.count(), 4)
        self.assertEqual(r._multiplicateur(), 16.0)
        self.assertEqual(r.cb_vitesse.itemText(0), "1× (guidage)")
        self.assertEqual(r.cb_vitesse.itemText(3), "360× (rapide)")
        r.cb_vitesse.setCurrentIndex(3)
        r.maj_vitesses(MontureSimulee.VITESSES_MANUELLES)
        self.assertEqual(r._multiplicateur(), 400.0)
        self.assertEqual(r.cb_vitesse.itemText(0), "0,5× (guidage)")


class TestRaquetteFocus(unittest.TestCase):
    def test_perte_de_focus_et_pole(self):
        """Fenêtre qui perd le focus pendant un appui : le mouvement s'arrête. N au pôle : message."""
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QMainWindow
        from graviton_planetaire.monture import MontureSimulee
        from graviton_planetaire.station_ui import Raquette
        app = QApplication.instance() or QApplication([])
        f = QMainWindow()
        f.monture = MontureSimulee(100.0, 30.0, amplitude_ep_arcsec=0.0)
        r = Raquette(f)
        r.boutons["O"].setDown(True)
        r._bouger("O")
        self.assertNotEqual(f.monture._man_ra, 0.0)
        r.relacher_si_appuye()
        self.assertEqual(f.monture._man_ra, 0.0)
        self.assertFalse(r.boutons["O"].isDown())
        f.monture.synchroniser(100.0, 90.0)
        r._bouger("N")
        r._relacher()
        self.assertIn("pôle", f.statusBar().currentMessage())


class TestMascotte(unittest.TestCase):
    def test_humeur_de_fond_et_passagere(self):
        import os
        import time
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from graviton_planetaire.station_ui import Mascotte
        app = QApplication.instance() or QApplication([])
        etat = {"h": "dodo"}
        m = Mascotte(lambda: etat["h"])
        m._tic(forcer=True)
        self.assertEqual(m.humeur, "dodo")
        etat["h"] = "surpris"
        m._tic(forcer=True)
        self.assertEqual(m.humeur, "surpris")
        m.signaler("heureux", duree_ms=150, detail="centré")
        self.assertEqual(m.humeur, "heureux")
        self.assertIn("centré", m.toolTip())
        time.sleep(0.2)
        m._tic(forcer=True)
        self.assertEqual(m.humeur, "surpris")
        for h in Mascotte.HUMEURS:          # chaque humeur se dessine sans erreur
            m.humeur = h
            m.grab()


class TestGestionnaireProfils(unittest.TestCase):
    def test_creer_depuis_la_camera(self):
        import os as _os
        _os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from graviton_planetaire.station_ui import DialogueProfils
        app = QApplication.instance() or QApplication([])

        class Cam:
            nom, taille_pixel_um, largeur_max, hauteur_max = "ZWO ASI678MC", 2.0, 3840, 2160
            largeur, hauteur = 3840, 2160
        d = DialogueProfils(PROFILS_DEFAUT, Cam(), nouveau_depuis_camera=True)
        d.e_focale.setValue(2032); d.e_diam.setValue(203)
        d._garder()
        p = d.profils[-1]
        self.assertEqual((p.pixel_um, p.largeur_px, p.focale_mm), (2.0, 3840, 2032.0))
        self.assertIn("ASI678MC", p.nom)
        self.assertEqual(len(d.profils), len(PROFILS_DEFAUT) + 1)
        d.liste.setCurrentRow(0); d._supprimer()
        self.assertEqual(len(d.profils), len(PROFILS_DEFAUT))
        self.assertTrue(all(q.nom.startswith("Exemple") for q in PROFILS_DEFAUT))


if __name__ == "__main__":
    unittest.main()
