"""Une seule version partout : paquet, CITATION.cff (lu par Zenodo pour le DOI), journal des versions."""

import os
import re
import unittest

import graviton_planetaire
from graviton_planetaire import __version__

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestPublication(unittest.TestCase):
    def test_version_coherente(self):
        self.assertRegex(__version__, r"^\d+\.\d+\.\d+$")
        cff = open(os.path.join(RACINE, "CITATION.cff"), encoding="utf-8").read()
        self.assertIn(f'version: "{__version__}"', cff)
        self.assertIn("license: PolyForm-Noncommercial-1.0.0", cff)
        self.assertIn(graviton_planetaire.DEPOT, cff)
        journal = open(os.path.join(RACINE, "CHANGELOG.md"), encoding="utf-8").read()
        self.assertIn(f"## {__version__}", journal)

    def test_pas_d_adresse_mail(self):
        cff = open(os.path.join(RACINE, "CITATION.cff"), encoding="utf-8").read()
        self.assertIsNone(re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", cff))

    def test_reference_a_citer(self):
        from graviton_planetaire.station_ui import texte_citation
        t = texte_citation()
        self.assertIn(__version__, t)
        self.assertIn("Lefer, H.", t)


if __name__ == "__main__":
    unittest.main()
