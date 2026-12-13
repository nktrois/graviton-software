"""Langue de l'interface : bascule FR/EN en direct, le code continue de lire les libellés français."""

import json
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["GRAVITON_SANS_DIALOGUE"] = "1"
from PySide6.QtWidgets import QApplication  # noqa: E402

from graviton_planetaire import langue  # noqa: E402

app = QApplication.instance() or QApplication([])
langue.installer()


class TestLangue(unittest.TestCase):
    def tearDown(self):
        langue.definir_langue("fr")

    def test_toute_l_interface_traduite(self):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "outils"))
        from extraire_textes import FICHIER_EN, textes_interface
        en = json.load(open(FICHIER_EN, encoding="utf-8"))
        manquants = [t for t in textes_interface() if not en.get(t)]
        self.assertEqual(manquants, [], "textes sans traduction anglaise (outils/extraire_textes.py --ecrire)")

    def test_bascule_en_direct(self):
        from graviton_planetaire import app as a
        w = a.Fenetre()
        self.assertEqual(w.bouton_connexion.text(), "Connecter")
        w.cb_langue.setCurrentIndex(1)
        self.assertEqual(w.bouton_connexion.text(), "Connect")
        self.assertEqual(w.navigation.item(0).text(), "Equipment")
        self.assertEqual(w.port_mnt.currentText(), "Simulation EQ5")       # le code lit le français
        self.assertEqual(w.port_mnt.findText("Simulation EQ5"), 0)
        w._connecter()
        self.assertEqual(w.bouton_connexion.text(), "Disconnect")           # texte posé après coup
        w._deconnecter()
        w.cb_langue.setCurrentIndex(0)
        self.assertEqual(w.bouton_connexion.text(), "Connecter")
        self.assertEqual(w.navigation.item(0).text(), "Équipement")

    def test_tr(self):
        langue.definir_langue("en")
        self.assertEqual(langue.tr("Ciel profond"), "Deep sky")
        self.assertEqual(langue.tr("texte inconnu"), "texte inconnu")
        langue.definir_langue("fr")
        self.assertEqual(langue.tr("Ciel profond"), "Ciel profond")

    def test_messages_composes(self):
        """Les messages avec des valeurs se traduisent par modèle à trous, valeurs gardées."""
        langue.definir_langue("en")
        try:
            self.assertEqual(langue.tr("Netteté : 12.4"), "Sharpness: 12.4")
            self.assertEqual(langue.tr("Filtre actif : CH4 (compensation 180 pas)"),
                             "Active filter: CH4 (offset 180 steps)")              # trou vide à la fin
            self.assertEqual(langue.tr("Pose 3/20 : Monture"), "Frame 3/20: Mount")   # valeur traduite aussi
            self.assertEqual(langue.tr("rien à voir 12"), "rien à voir 12")
        finally:
            langue.definir_langue("fr")
        self.assertEqual(langue.tr("Netteté : 12.4"), "Netteté : 12.4")


if __name__ == "__main__":
    unittest.main()
