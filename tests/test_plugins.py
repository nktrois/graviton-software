"""Plugins (chargement, plugin en erreur isolé, événements), plugins Muon, bascule planétaire/ciel profond."""

import os
import tempfile
import unittest
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["GRAVITON_SANS_DIALOGUE"] = "1"
from PySide6.QtWidgets import QApplication  # noqa: E402

from graviton_planetaire.plugins import charger_plugins  # noqa: E402

app = QApplication.instance() or QApplication([])


class TestPlugins(unittest.TestCase):
    def test_chargement_et_erreurs(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "bon.py"), "w", encoding="utf-8").write(
                "NOM='Bon'\nVU=[]\ndef actions(ctx):\n    return [('A', lambda: None)]\n"
                "def evenement(ctx, t, v):\n    VU.append(t)\n")
            open(os.path.join(d, "casse.py"), "w", encoding="utf-8").write("import inexistant_xyz\n")
            open(os.path.join(d, "plante.py"), "w", encoding="utf-8").write(
                "NOM='Plante'\ndef evenement(ctx, t, v):\n    raise RuntimeError('boum')\n")
            open(os.path.join(d, "_prive.py"), "w", encoding="utf-8").write("raise SystemExit\n")
            pls = {p.nom: p for p in charger_plugins([d])}
            self.assertEqual(set(pls), {"Bon", "casse", "Plante"})
            self.assertFalse(pls["casse"].actif)
            self.assertIn("inexistant_xyz", pls["casse"].erreur)
            for p in pls.values():
                p.appeler("evenement", None, "pose", 1)
            self.assertEqual(pls["Bon"].module.VU, ["pose"])
            self.assertFalse(pls["Plante"].actif)
            self.assertIn("boum", pls["Plante"].erreur)
            self.assertIsNone(pls["Plante"].appeler("evenement", None, "pose", 2))   # arrêté, plus appelé


class TestMuonEtMode(unittest.TestCase):
    def setUp(self):
        from graviton_planetaire import app as a
        self.w = a.Fenetre()

    def test_page_plugins_et_adresses_muon(self):
        noms = [p.nom for p in self.w.plugins]
        self.assertIn("Muon Ciel profond", noms)
        self.assertIn("Muon Planétaire", noms)
        cp = next(p for p in self.w.plugins if p.nom == "Muon Ciel profond").module
        pl = next(p for p in self.w.plugins if p.nom == "Muon Planétaire").module
        ctx = self.w.contexte_plugins
        i = [k for k in range(self.w.cb_cible.count()) if self.w.cb_cible.itemText(k).startswith("M51")][0]
        self.w.cb_cible.setCurrentIndex(i)
        q = parse_qs(urlparse(cp.adresse(ctx)).query)
        p = ctx.profil()
        self.assertAlmostEqual(float(q["focal"][0]), p.focale_mm, places=0)
        self.assertAlmostEqual(float(q["pixelUm"][0]), p.pixel_um)
        self.assertAlmostEqual(float(q["ra"][0]), 202.47, delta=0.5)
        self.w.cb_cible.setCurrentText("Saturne")
        q = parse_qs(urlparse(pl.adresse(ctx)).query)
        self.assertEqual(q["targetId"], ["saturn"])

    def test_panneaux_muon(self):
        w = self.w
        pl = {p.nom: p.module for p in w.plugins}
        mp, mc = pl["Muon Planétaire"], pl["Muon Ciel profond"]
        from graviton_planetaire.station_ui import ProfilOptique
        w.profils.append(ProfilOptique("Essai Mak 585", 1800, 150, 2.9, 3840, 2160, "planetaire"))
        w.profils.append(ProfilOptique("Essai Newton 294", 1000, 200, 4.63, 4144, 2822, "ciel_profond"))
        w.cb_profil.addItems(["Essai Mak 585", "Essai Newton 294"])
        w.cb_profil.setCurrentIndex(len(w.profils) - 2)
        w.cb_cible.setCurrentText("Jupiter")
        r = mp.calculer(w.contexte_plugins)
        self.assertAlmostEqual(r["echelle"], 0.332, places=3)
        self.assertAlmostEqual(r["pixels"], r["diametre"] / r["echelle"])
        self.assertEqual(r["fenetre"][0] % 32, 0)
        self.assertGreaterEqual(r["fenetre"][0], 1.6 * r["pixels"])
        self.assertIn("px", mp._panneau["label"].text())           # panneau mis à jour par l'événement
        mp._appliquer_fenetre(w.contexte_plugins)
        self.assertEqual(w.roi_capture, r["fenetre"])
        w.cb_profil.setCurrentIndex(len(w.profils) - 1)
        k = [x for x in range(w.cb_cible.count()) if w.cb_cible.itemText(x).startswith("M31 ")][0]
        w.cb_cible.setCurrentIndex(k)
        r = mc.calculer(w.contexte_plugins)
        self.assertIn("mosaique", r)
        self.assertGreaterEqual(r["mosaique"][0], 3)
        self.assertIn("mosaïque", mc._panneau["label"].text())
        w.cb_cible.setCurrentText("Jupiter")
        self.assertIn("erreur", mc.calculer(w.contexte_plugins))

    def test_bascule_rend_profil_et_reglages(self):
        w = self.w
        w._changer_mode(0)
        prof_plan = w.cb_profil.currentIndex()
        w.gain.setValue(377)
        w.chk_roi.setChecked(False)
        w._changer_mode(1)
        self.assertEqual(w.profils[w.cb_profil.currentIndex()].mode, "ciel_profond")
        self.assertTrue(w.rb_longue.isChecked())
        self.assertEqual(w.cb_mode_suivi.currentIndex(), 2)
        w.gain.setValue(111)
        w._changer_mode(0)
        self.assertEqual(w.cb_profil.currentIndex(), prof_plan)
        self.assertEqual(w.gain.value(), 377)            # réglages laissés en planétaire rendus
        self.assertFalse(w.chk_roi.isChecked())
        self.assertTrue(w.rb_rapide.isChecked())
        w._changer_mode(1)
        self.assertEqual(w.gain.value(), 111)


if __name__ == "__main__":
    unittest.main()
