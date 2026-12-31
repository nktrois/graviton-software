"""Fin de séquence : parcage à l'aube ou cible trop basse, rien de plus après une séquence normale, et file de
cibles qui enchaîne sur la suivante."""

import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["GRAVITON_SANS_DIALOGUE"] = "1"
from PySide6.QtWidgets import QApplication  # noqa: E402

from graviton_planetaire.sequenceur import ResultatSequence  # noqa: E402

app = QApplication.instance() or QApplication([])


class MontureReelle:
    """Monture « réelle » factice : on note seulement ce qu'on lui demande."""

    def __init__(self):
        self.parcs, self.suivis = [], []

    def parquer(self, lon):
        self.parcs.append(lon)
        return True

    def suivi(self, mode):
        self.suivis.append(mode)

    def en_mouvement(self):
        return False


def fenetre():
    from graviton_planetaire import app as a
    w = a.Fenetre()
    w.monture = MontureReelle()
    w._verif_moteurs_ok = True
    return w


class TestFinDeNuit(unittest.TestCase):
    def test_aube_parque(self):
        w = fenetre()
        w._fin_seq(ResultatSequence(fichiers=["a"], arret="aube (Soleil à moins de 12° sous l'horizon)"))
        self.assertEqual(len(w.monture.parcs), 1)

    def test_sequence_normale_ne_parque_pas(self):
        w = fenetre()
        w._fin_seq(ResultatSequence(fichiers=["a"]))
        self.assertEqual(w.monture.parcs, [])

    def test_file_passe_a_la_suivante_sans_parquer(self):
        w = fenetre()
        suivantes = []
        w._cible_suivante = lambda: suivantes.append(1)
        w._file_active = True
        w._file_nuit_cibles = [{"nom": "M31 · Galaxie d'Andromède", "pose_s": 60, "nb": 10, "dither": 3, "hfr": 15}]
        w._fin_seq(ResultatSequence(fichiers=["a"], arret="cible sous 20° de hauteur"))
        t = time.time()
        while not suivantes and time.time() - t < 6:
            app.processEvents()
            time.sleep(0.02)
        self.assertEqual(suivantes, [1])
        self.assertEqual(w.monture.parcs, [])

    def test_aube_arrete_la_file(self):
        w = fenetre()
        w._file_active = True
        w._file_nuit_cibles = [{"nom": "M31", "pose_s": 60, "nb": 10, "dither": 3, "hfr": 15}]
        w._fin_seq(ResultatSequence(fichiers=["a"], arret="aube"))
        self.assertFalse(w._file_active)
        self.assertEqual(len(w.monture.parcs), 1)

    def test_fin_de_file_normale_parque(self):
        w = fenetre()
        w._file_active = True
        w._file_nuit_cibles = []
        w._fin_seq(ResultatSequence(fichiers=["a"]))
        self.assertEqual(len(w.monture.parcs), 1)


if __name__ == "__main__":
    unittest.main()
