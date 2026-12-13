"""Journal de nuit et filtres dans la station avec interrogation asynchrone.

Aucun appareil réel : mode simulation, Qt hors écran et fichiers temporaires.
"""
import csv
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ['GRAVITON_SANS_DIALOGUE'] = '1'

from PySide6.QtWidgets import QApplication
from graviton_planetaire import app as station
from graviton_planetaire.journal_nuit import JournalNuit
from graviton_planetaire.telemetrie import EnregistreurSession

APP = QApplication.instance() or QApplication([])


class TestIntegrationStation(unittest.TestCase):
    def _attendre_telemetrie(self, journal):
        fin = time.monotonic() + 2.0
        while time.monotonic() < fin:
            APP.processEvents()
            if journal.moteurs is not None and journal.moteurs.nb_echantillons:
                return
            time.sleep(0.01)
        self.fail('La télémétrie passive ne parvient pas au journal.')

    def test_journal_connecte_une_seule_fois_avec_la_roue_et_sans_second_polling(self):
        with tempfile.TemporaryDirectory() as dossier, patch.object(
            EnregistreurSession, 'demarrer_echantillonnage'
        ) as polling:
            journal = JournalNuit(dossier)
            fen = station.Fenetre()
            try:
                fen.journal = journal
                fen.mode.setCurrentIndex(0)
                fen._connecter()
                self._attendre_telemetrie(journal)
                session = json.loads((Path(journal.dossier) / 'session.json').read_text(encoding='utf-8'))
                self.assertEqual(session['roue'], 'RoueFiltresSimulee')
                self.assertEqual(session['focuser'], 'FocuserSimule')
                with (Path(journal.dossier) / 'evenements.csv').open(encoding='utf-8') as f:
                    connexions = [r for r in csv.DictReader(f) if r['type'] == 'connexion']
                self.assertEqual(len(connexions), 1)
                polling.assert_not_called()
            finally:
                fen._deconnecter()
                fen.close()
                journal.fermer()

    def test_activation_journal_apres_connexion_conserve_la_telemetrie_passive(self):
        with tempfile.TemporaryDirectory() as dossier, patch.object(
            EnregistreurSession, 'demarrer_echantillonnage'
        ) as polling:
            journal = JournalNuit(dossier)
            fen = station.Fenetre()
            try:
                fen.mode.setCurrentIndex(0)
                fen._connecter()
                with patch.object(station, 'JournalNuit', return_value=journal):
                    fen.chk_journal.setChecked(True)
                self._attendre_telemetrie(journal)
                polling.assert_not_called()
                fen.chk_journal.setChecked(False)
                self.assertIsNone(fen.journal)
            finally:
                fen._deconnecter()
                fen.close()
                journal.fermer()
