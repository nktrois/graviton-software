"""Tests en simulation de la séquence complète de nuit de mesure (`nuit_mesure.py`).

Aucune commande ne doit partir vers le vrai matériel pendant ces tests.
"""

import csv
import json
import os
import tempfile
import threading
import unittest
from unittest.mock import patch

from graviton_planetaire.camera import CameraSimulee
from graviton_planetaire.capture import LecteurSER
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.monture import MontureSimulee
from graviton_planetaire.nuit_mesure import (
    FORMAT_VERSION_MANIFESTE,
    PHASES_ORDRE,
    ConfigNuitMesure,
    SequenceNuitMesure,
    _artefacts_phase_presents,
    main,
    simuler_nuit_mesure,
)


class TestNuitMesure(unittest.TestCase):
    def _bloquer_materiel(self, *_, **__):
        raise AssertionError("Appel interdit vers un pilote matériel réel pendant les tests !")

    def test_nuit_mesure_complete_en_simulation_sans_materiel(self):
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch("graviton_planetaire.monture.MontureLX200", side_effect=self._bloquer_materiel),
                patch("graviton_planetaire.focuser.FocuserMoonlite", side_effect=self._bloquer_materiel),
                patch("graviton_planetaire.camera.CameraZWO", side_effect=self._bloquer_materiel),
            ):
                res = simuler_nuit_mesure(tmp, rapide=True)

            self.assertEqual(res.origine, "simulation")
            self.assertEqual(res.phases_executees, list(PHASES_ORDRE))
            self.assertEqual(res.phases_reprises, [])
            self.assertTrue(os.path.isfile(res.manifeste_path))

            with open(res.manifeste_path, encoding="utf-8") as f:
                man = json.load(f)
            self.assertEqual(man["format_version"], FORMAT_VERSION_MANIFESTE)
            self.assertEqual(man["origine"], "simulation")
            for ph in PHASES_ORDRE:
                self.assertEqual(man["phases"][ph]["statut"], "ok")

            # Journal complet présent
            j_dirs = os.listdir(os.path.join(tmp, "journal"))
            self.assertEqual(len(j_dirs), 1)
            j_path = os.path.join(tmp, "journal", j_dirs[0])
            for nom in ("session.json", "images.csv", "guidage.csv", "autofocus.csv", "evenements.csv"):
                self.assertTrue(os.path.isfile(os.path.join(j_path, nom)), f"Journal manquant : {nom}")

            # Suivi brut + prédictif via validation_suivi
            self.assertTrue(os.path.isfile(os.path.join(tmp, "01_suivi_brut", "suivi_brut_frames.csv")))
            for nom in ("suivi_eq5_mesures.csv", "suivi_eq5_fft.csv", "suivi_eq5_resume.json", "fig_suivi_eq5.png"):
                self.assertTrue(os.path.isfile(os.path.join(tmp, "02_suivi_predictif", nom)))
            with open(os.path.join(tmp, "02_suivi_predictif", "suivi_eq5_resume.json"), encoding="utf-8") as f:
                r_suivi = json.load(f)
            self.assertEqual(r_suivi["origine"], "simulation")
            self.assertGreater(r_suivi["reduction_rms_ra_pct"], 30.0)

            # Focuser (V-curve + répétabilité + AF consécutifs) via validation_focuser (en pas par défaut)
            for nom in (
                "focuser_validation.csv",
                "focuser_resume.json",
                "fig_focuser_caracterisation.png",
                "autofocus_repetabilite.csv",
            ):
                self.assertTrue(os.path.isfile(os.path.join(tmp, "03_focuser", nom)))
            with open(os.path.join(tmp, "03_focuser", "focuser_resume.json"), encoding="utf-8") as f:
                r_foc = json.load(f)
            self.assertEqual(r_foc["origine"], "simulation")
            self.assertEqual(r_foc["unite_focuser"], "pas")

            # Jupiter IR685 / CH4 alternés en SER v3 lisible + CSV
            alt_csv = os.path.join(tmp, "04_jupiter_ch4", "jupiter_alternance.csv")
            with open(alt_csv, encoding="utf-8") as f:
                lignes = list(csv.DictReader(f))
            self.assertEqual(len(lignes), 6)  # 3 cycles × 2 filtres en rapide
            self.assertEqual([r["filtre"] for r in lignes], ["IR685", "CH4"] * 3)
            for r in lignes:
                p_ser = os.path.join(tmp, "04_jupiter_ch4", r["fichier_ser"])
                self.assertTrue(os.path.isfile(p_ser))
                with LecteurSER(p_ser) as lec:
                    self.assertEqual(len(lec), 6)

    def test_reprise_et_confirmation_manuelle_filtres_et_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Exécute les deux premières phases seulement
            r1 = simuler_nuit_mesure(tmp, rapide=True, phases=("suivi_brut", "suivi_predictif"))
            self.assertEqual(r1.phases_executees, ["suivi_brut", "suivi_predictif"])

            # 2. Reprend la nuit complète avec confirmation manuelle des filtres
            appels_filtres = []
            r2 = simuler_nuit_mesure(
                tmp,
                rapide=True,
                reprendre=True,
                confirmer_filtre_fn=lambda flt: (appels_filtres.append(flt) or True),
            )
            self.assertEqual(r2.phases_reprises, ["suivi_brut", "suivi_predictif"])
            self.assertEqual(r2.phases_executees, ["focuser", "jupiter_ch4"])
            self.assertEqual(appels_filtres, ["IR685", "CH4"] * 3)

            # 3. CLI --sim --rapide
            with tempfile.TemporaryDirectory() as tmp_cli:
                rc = main(["--sim", "--rapide", "--sortie", tmp_cli])
                self.assertEqual(rc, 0)
                self.assertTrue(os.path.isfile(os.path.join(tmp_cli, "manifeste.json")))

    def test_reprise_refuse_origine_incompatible_et_reexecute_artefact_manquant(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Nuit simulée initiale
            simuler_nuit_mesure(tmp, rapide=True, phases=("suivi_brut",))

            # Tenter de reprendre ce dossier avec origine="mesure" doit échouer sans écraser le manifeste
            foc_ref = FocuserSimule(position=21350, vitesse=1e7, jeu=40)
            seq_mes = SequenceNuitMesure(
                MontureSimulee(),
                CameraSimulee(foc_ref),
                foc_ref,
                dossier_sortie=tmp,
                config=ConfigNuitMesure(origine="mesure"),
            )
            with self.assertRaises(ValueError):
                seq_mes.executer(phases=("suivi_brut", "suivi_predictif"), reprendre=True)
            with open(os.path.join(tmp, "manifeste.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["origine"], "simulation")

            # 2. Suppression du CSV produit par suivi_brut -> la reprise ré-exécute la phase au lieu de la sauter
            os.remove(os.path.join(tmp, "01_suivi_brut", "suivi_brut_frames.csv"))
            r2 = simuler_nuit_mesure(tmp, rapide=True, phases=("suivi_brut", "suivi_predictif"), reprendre=True)
            self.assertEqual(r2.phases_reprises, [])
            self.assertEqual(r2.phases_executees, ["suivi_brut", "suivi_predictif"])
            self.assertTrue(os.path.isfile(os.path.join(tmp, "01_suivi_brut", "suivi_brut_frames.csv")))

    def test_interruption_en_cours_de_phase_marque_interrompu_et_reprend(self):
        with tempfile.TemporaryDirectory() as tmp:
            simuler_nuit_mesure(tmp, rapide=True, phases=("suivi_brut", "suivi_predictif", "focuser"))

            stop = threading.Event()
            filtres_vus = []

            def _confirm_et_stop(flt: str) -> bool:
                filtres_vus.append(flt)
                if len(filtres_vus) >= 2:
                    stop.set()
                return True

            foc = FocuserSimule(position=21350, vitesse=1e7, jeu=40)
            cam = CameraSimulee(foc)
            mnt = MontureSimulee(ra_deg=120.0, dec_deg=22.0, amplitude_ep_arcsec=0.0, vitesse_slew_deg_s=1000.0)
            cfg = ConfigNuitMesure(
                origine="simulation",
                simulation_rapide=True,
                nb_cycles_repetabilite=4,
                nb_autofocus_repetabilite=3,
                nb_cycles_jupiter=3,
                images_par_ser_jupiter=4,
            )
            seq = SequenceNuitMesure(
                mnt, cam, foc, dossier_sortie=tmp, config=cfg,
                confirmer_filtre_fn=_confirm_et_stop,
                attendre_fn=lambda _s: None,
            )
            r_int = seq.executer(reprendre=True, stop=stop)
            self.assertTrue(r_int.interrompue)
            self.assertEqual(r_int.phases_executees, [])
            with open(os.path.join(tmp, "manifeste.json"), encoding="utf-8") as f:
                man = json.load(f)
            self.assertEqual(man["phases"]["jupiter_ch4"]["statut"], "interrompu")

            # La reprise ultérieure relance bien jupiter_ch4 et la termine en "ok"
            r_fin = simuler_nuit_mesure(tmp, rapide=True, reprendre=True)
            self.assertFalse(r_fin.interrompue)
            self.assertEqual(r_fin.phases_reprises, ["suivi_brut", "suivi_predictif", "focuser"])
            self.assertEqual(r_fin.phases_executees, ["jupiter_ch4"])

    def test_reprise_refuse_config_instrument_ou_origine_vide_et_invalide_aval(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Exécute suivi_brut + suivi_predictif complets
            r1 = simuler_nuit_mesure(tmp, rapide=True, phases=("suivi_brut", "suivi_predictif"))
            self.assertEqual(r1.phases_executees, ["suivi_brut", "suivi_predictif"])

            foc_ref = FocuserSimule(position=21350, vitesse=1e7, jeu=40)

            # 2. Instrument différent ou pixel_um différent -> reprise refusée
            seq_autre_inst = SequenceNuitMesure(
                MontureSimulee(),
                CameraSimulee(foc_ref),
                foc_ref,
                dossier_sortie=tmp,
                config=ConfigNuitMesure(origine="simulation", simulation_rapide=True, instrument="Instrument B"),
            )
            with self.assertRaises(ValueError):
                seq_autre_inst.executer(phases=("suivi_brut", "suivi_predictif"), reprendre=True)

            seq_autre_px = SequenceNuitMesure(
                MontureSimulee(),
                CameraSimulee(foc_ref),
                foc_ref,
                dossier_sortie=tmp,
                config=ConfigNuitMesure(origine="simulation", simulation_rapide=True, pixel_um=6.0),
            )
            with self.assertRaises(ValueError):
                seq_autre_px.executer(phases=("suivi_brut", "suivi_predictif"), reprendre=True)

            # 3. Suppression du CSV suivi_brut seul alors que suivi_predictif est "ok" ->
            # ré-exécute suivi_brut ET invalide/ré-exécute suivi_predictif (pas de comparaison périmée)
            os.remove(os.path.join(tmp, "01_suivi_brut", "suivi_brut_frames.csv"))
            r2 = simuler_nuit_mesure(tmp, rapide=True, phases=("suivi_brut", "suivi_predictif"), reprendre=True)
            self.assertEqual(r2.phases_reprises, [])
            self.assertEqual(r2.phases_executees, ["suivi_brut", "suivi_predictif"])

            # 4. Origine vide ou absente dans manifeste.json -> refusée
            man_path = os.path.join(tmp, "manifeste.json")
            with open(man_path, encoding="utf-8") as f:
                man = json.load(f)
            man["origine"] = ""
            with open(man_path, "w", encoding="utf-8") as f:
                json.dump(man, f)
            with self.assertRaises(ValueError):
                simuler_nuit_mesure(tmp, rapide=True, phases=("suivi_brut",), reprendre=True)

    def test_artefacts_vides_ou_corrompus_ne_valident_pas_reprise(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Fichiers de 0 octet pour jupiter_ch4 (CSV + SER) -> rejetés
            d_jup = os.path.join(tmp, "04_jupiter_ch4")
            os.makedirs(d_jup, exist_ok=True)
            alt_vide = os.path.join(d_jup, "jupiter_alternance.csv")
            ser_vide = os.path.join(d_jup, "jupiter_c01_IR685.ser")
            open(alt_vide, "wb").close()
            open(ser_vide, "wb").close()
            etat_jup = {
                "statut": "ok",
                "resultat": {
                    "dossier": d_jup,
                    "csv_alternance": alt_vide,
                    "captures": [{"cycle": 1, "filtre": "IR685", "fichier_ser": ser_vide, "nb_images": 6}],
                },
            }
            self.assertFalse(_artefacts_phase_presents("jupiter_ch4", etat_jup, tmp))

            # CSV suivi_brut de 0 octet -> rejeté
            d_brut = os.path.join(tmp, "01_suivi_brut")
            os.makedirs(d_brut, exist_ok=True)
            csv_vide = os.path.join(d_brut, "suivi_brut_frames.csv")
            open(csv_vide, "wb").close()
            self.assertFalse(
                _artefacts_phase_presents("suivi_brut", {"statut": "ok", "resultat": {"csv_frames": csv_vide}}, tmp)
            )


if __name__ == "__main__":
    unittest.main()
