"""Réglages de l'interface gardés d'un lancement à l'autre."""

import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QLineEdit, QSpinBox  # noqa: E402

from graviton_planetaire.reglages_ui import restaurer, sauver  # noqa: E402

app = QApplication.instance() or QApplication([])


class Fenetre:
    def __init__(self):
        self.gain = QSpinBox(); self.gain.setRange(0, 600)
        self.expo = QDoubleSpinBox(); self.expo.setRange(0, 1e6)
        self.port_mnt = QComboBox(); self.port_mnt.addItems(["Simulation EQ5", "COM14"])
        self.chk_roi = QCheckBox()
        self.ed_astap = QLineEdit()


class TestReglages(unittest.TestCase):
    def test_aller_retour(self):
        with tempfile.TemporaryDirectory() as d:
            chemin = os.path.join(d, "r.json")
            a = Fenetre()
            a.gain.setValue(420); a.expo.setValue(12.5); a.port_mnt.setCurrentText("COM14")
            a.chk_roi.setChecked(True); a.ed_astap.setText(r"C:\astap\astap.exe")
            sauver(a, chemin)
            b = Fenetre()
            self.assertEqual(restaurer(b, chemin), 5)
            self.assertEqual((b.gain.value(), b.expo.value(), b.port_mnt.currentText(), b.chk_roi.isChecked(),
                              b.ed_astap.text()), (420, 12.5, "COM14", True, r"C:\astap\astap.exe"))

    def test_port_absent_et_fichier_manquant(self):
        with tempfile.TemporaryDirectory() as d:
            chemin = os.path.join(d, "r.json")
            a = Fenetre(); a.port_mnt.setCurrentText("COM14"); sauver(a, chemin)
            b = Fenetre(); b.port_mnt.clear(); b.port_mnt.addItems(["Simulation EQ5"])   # ESP32 débranché
            restaurer(b, chemin)
            self.assertEqual(b.port_mnt.currentText(), "Simulation EQ5")
            self.assertEqual(restaurer(Fenetre(), os.path.join(d, "absent.json")), 0)


if __name__ == "__main__":
    unittest.main()
