"""Tests complets d'intégration de la roue à filtres motorisée (5 positions, série/simu, offsets AF, UI, séquences)."""

import csv
import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["GRAVITON_SANS_DIALOGUE"] = "1"

import numpy as np
from PySide6.QtWidgets import QApplication  # noqa: E402

from graviton_planetaire import langue  # noqa: E402
from graviton_planetaire.camera import CameraSimulee  # noqa: E402
from graviton_planetaire.focuser import FocuserMoonlite, FocuserSimule  # noqa: E402
from graviton_planetaire.journal_nuit import JournalNuit  # noqa: E402
from graviton_planetaire.roue_filtres import (  # noqa: E402
    POSITIONS_ROUE_GRAVITON,
    GestFiltres,
    ProfilFiltre,
    RoueFiltresSerie,
    RoueFiltresSimulee,
    charger_profils_filtres,
)
from graviton_planetaire.sequenceur import (  # noqa: E402
    EtapeSequence,
    Sequenceur,
    construire_sequence_planetaire,
)

app = QApplication.instance() or QApplication([])
langue.installer()


class FauxPortSerieRoue:
    """Émule en mémoire le protocole ESP32-C3 Graviton (W?/W1..W5/WH/WS/WF + événements @)."""

    def __init__(self, injecter_pos_asynchrone: bool = False):
        self.slot = 1
        self.pas = 0
        self.origine_ok = True
        self.calib = {i: (i - 1) * 2048 for i in range(1, 6)}
        self.rx: list[bytes] = []
        self.commandes: list[str] = []
        self.injecter_pos_asynchrone = injecter_pos_asynchrone
        self.ferme = False

    def write(self, data: bytes) -> None:
        cmd = data.decode("ascii").strip()
        self.commandes.append(cmd)
        if cmd == "W?":
            if self.injecter_pos_asynchrone:
                self.injecter_pos_asynchrone = False
                self.rx.append(f"@POS {self.slot} {self.pas}\n".encode("ascii"))
            self.rx.append(f"OK W {self.slot} {self.pas} 0 {1 if self.origine_ok else 0}\n".encode("ascii"))
        elif len(cmd) == 2 and cmd[0] == "W" and cmd[1].isdigit():
            cible = int(cmd[1])
            if not 1 <= cible <= 5:
                self.rx.append(b"ERR FILTRE_INVALIDE\n")
                return
            self.slot = cible
            self.pas = self.calib[cible]
            self.rx.append(f"OK GOTO {cible}\n".encode("ascii"))
            self.rx.append(f"@POS {self.slot} {self.pas}\n".encode("ascii"))
        elif cmd == "WH":
            self.slot = 1
            self.pas = self.calib[1]
            self.origine_ok = True
            self.rx.append(b"OK HOMING\n")
            self.rx.append(b"@HOME OK\n")
        elif cmd == "WS":
            self.rx.append(b"OK STOP\n")
        elif cmd.startswith("WF "):
            _, idx_s, pas_s = cmd.split()
            idx = int(idx_s)
            pas = int(pas_s) % 10240
            self.calib[idx] = pas
            self.rx.append(f"OK CAL {idx} {pas}\n".encode("ascii"))
        else:
            self.rx.append(b"ERR CMD\n")

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        return self.rx.pop(0) if self.rx else b""

    def close(self) -> None:
        self.ferme = True


class FauxPortMoonlite:
    """Émule un focuser Moonlite série pour vérifier les ordres :SNxxxx#:FG#."""

    def __init__(self, pos_init: int = 20000):
        self.pos = int(pos_init)
        self.cible = int(pos_init)
        self.commandes: list[str] = []
        self._tampon = ""
        self._rx = b""

    def reset_input_buffer(self) -> None:
        self._rx = b""

    def write(self, data: bytes) -> None:
        self._tampon += data.decode("ascii")
        while "#" in self._tampon:
            cmd, self._tampon = self._tampon.split("#", 1)
            cmd = cmd.lstrip(":")
            self.commandes.append(cmd)
            if cmd == "GP":
                self._rx += f"{self.pos:04X}#".encode("ascii")
            elif cmd.startswith("SN"):
                self.cible = int(cmd[2:], 16)
            elif cmd == "FG":
                self.pos = self.cible
            elif cmd == "GI":
                self._rx += b"00#"
            elif cmd == "GN":
                self._rx += f"{self.cible:04X}#".encode("ascii")

    def read_until(self, _term: bytes = b"#") -> bytes:
        idx = self._rx.find(b"#")
        if idx < 0:
            return b""
        out = self._rx[: idx + 1]
        self._rx = self._rx[idx + 1 :]
        return out

    def close(self) -> None:
        pass


class TestRoueFiltresLogiciel(unittest.TestCase):
    def test_pilote_serie_5_positions_et_asynchrones(self):
        port = FauxPortSerieRoue(injecter_pos_asynchrone=True)
        roue = RoueFiltresSerie(ligne_serie=port)
        self.assertEqual(tuple(roue.filtres()), POSITIONS_ROUE_GRAVITON)
        st = roue.etat()
        self.assertEqual(st["slot"], 1)
        self.assertEqual(st["filtre"], "UV/IR-Cut")

        roue.aller_a(2)  # CH4 889 nm -> W3
        self.assertEqual(roue.courant(), 2)
        self.assertEqual(port.slot, 3)
        self.assertEqual(port.pas, 4096)

        cal = roue.calibrer_pas(4, 8210)
        self.assertEqual(cal, 8210)
        self.assertTrue(roue.origine())
        self.assertEqual(roue.courant(), 0)
        roue.arreter()
        self.assertIn("WS", port.commandes)
        roue.fermer()
        self.assertTrue(port.ferme)

    def test_simulation_5_positions_et_dark(self):
        foc = FocuserSimule(20000, vitesse=1e7, jeu=0)
        cam = CameraSimulee(foc, meilleur=20000, seeing=0.6, couleur=False)
        roue = RoueFiltresSimulee.graviton_5_positions(camera=cam)
        self.assertEqual(tuple(roue.filtres()), POSITIONS_ROUE_GRAVITON)
        roue.aller_a(0)
        im_claire = cam.image()
        roue.aller_a(4)  # DARK
        self.assertTrue(roue.est_dark())
        self.assertEqual(cam.filtre_transmission, 0.0)
        im_dark = cam.image()
        self.assertGreater(float(np.max(im_claire)), float(np.max(im_dark)) * 3.0)
        self.assertTrue(roue.origine())
        self.assertEqual(roue.courant(), 0)

    def test_offsets_appris_et_focuser_moonlite(self):
        with tempfile.TemporaryDirectory() as tmp:
            chemin_json = os.path.join(tmp, "filtres.json")
            roue = RoueFiltresSimulee.graviton_5_positions()
            profils = {n: ProfilFiltre(n, offset_pas=0) for n in POSITIONS_ROUE_GRAVITON}
            gf = GestFiltres(roue, profils, chemin_sauvegarde=chemin_json)

            # Apprentissage depuis autofocus : ref UV/IR-Cut à 20500, CH4 889 nm à 20675 => +175 pas
            self.assertEqual(gf.apprendre_autofocus("UV/IR-Cut", 20500), 0)
            self.assertEqual(gf.apprendre_autofocus("CH4 889 nm", 20675), 175)
            relus = charger_profils_filtres(chemin_json)
            self.assertEqual(relus["CH4 889 nm"].offset_pas, 175)

            # Application automatique sur un FocuserMoonlite
            faux_moon = FauxPortMoonlite(pos_init=20500)
            foc_m = FocuserMoonlite.__new__(FocuserMoonlite)
            import threading
            foc_m._ligne = faux_moon
            foc_m._verrou = threading.Lock()

            delta = gf.changer("CH4 889 nm", focuser=foc_m)
            self.assertEqual(delta, 175)
            self.assertEqual(foc_m.position(), 20675)
            self.assertIn("SN50C3", faux_moon.commandes)  # 20675 = 0x50C3

    def test_sequence_planetaire_offsets_et_journal(self):
        foc = FocuserSimule(21350, vitesse=1e7, jeu=0)
        cam = CameraSimulee(foc, meilleur=21350, seeing=0.6, couleur=True, graine=11)
        offsets_sim = {"UV/IR-Cut": 0, "IR685": 110, "CH4 889 nm": 175, "Libre": 0, "DARK": 0}
        roue = RoueFiltresSimulee.graviton_5_positions(camera=cam, offsets=offsets_sim)
        profils = {n: ProfilFiltre(n, offset_pas=0) for n in POSITIONS_ROUE_GRAVITON}
        gf = GestFiltres(roue, profils)

        etapes = construire_sequence_planetaire(
            "Jupiter",
            ("RGB", "CH4"),
            profils=profils,
            nb_poses=8,
            autofocus_debut=True,
            empiler_apres=False,
            inclure_dark=True,
        )
        self.assertEqual([e.filtre for e in etapes], ["UV/IR-Cut", "CH4 889 nm", "DARK"])
        self.assertFalse(etapes[-1].autofocus_debut)

        with tempfile.TemporaryDirectory() as tmp:
            j = JournalNuit(tmp, infos={"cible": "Jupiter"})
            seq = Sequenceur(cam, foc, None, None, gf, dossier_sortie=tmp)
            seq.cible = "Jupiter"
            seq.journal = j
            res = seq.executer(etapes, reglage_af=dict(amplitude=1200, pas=240, images=3))
            j.fermer()

            self.assertFalse(res.annulee)
            self.assertEqual(len(res.fichiers), 2 + 8)  # 2 SER + 8 FITS DARK
            # Offset appris automatiquement pour CH4 889 nm proche de 175 pas
            self.assertLess(abs(gf.profils["CH4 889 nm"].offset_pas - 175), 90)

            with open(os.path.join(j.dossier, "sequences.csv"), encoding="utf-8") as f:
                lignes_seq = list(csv.DictReader(f))
            self.assertEqual([l["filtre"] for l in lignes_seq], ["UV/IR-Cut", "CH4 889 nm", "DARK"])

            with open(os.path.join(j.dossier, "evenements.csv"), encoding="utf-8") as f:
                types_ev = [l["type"] for l in csv.DictReader(f)]
            self.assertIn("filtre", types_ev)
            self.assertIn("offset_filtre", types_ev)
            self.assertIn("capture", types_ev)

    def test_interface_pyside_raquette_et_boutons(self):
        from graviton_planetaire import app as a

        w = a.Fenetre()
        try:
            self.assertEqual(w.port_roue.itemText(0), "Simulation roue (5 pos.)")
            self.assertEqual(len(w.boutons_roue), 5)
            w.mode.setCurrentIndex(0)
            w._connecter()
            try:
                self.assertEqual(tuple(w.roue.filtres()), POSITIONS_ROUE_GRAVITON)
                self.assertEqual(w.raquette.cb_filtre.count(), 5)
                pos0 = w.focuser.position()
                w.gest_filtres.memoriser_offset("CH4 889 nm", 160)
                w.profils_filtres["CH4 889 nm"].offset_pas = 160

                # Changement depuis la raquette -> filtre CH4 889 nm + décalage focuser
                w._selectionner_filtre_raquette("CH4 889 nm")
                self.assertEqual(w.roue.courant(), 2)
                self.assertEqual(w.focuser.position(), pos0 + 160)
                self.assertEqual(w.raquette.cb_filtre.currentText(), "CH4 889 nm")
                self.assertIn("CH4 889 nm", w.voyants["Roue"].text())

                # Préréglage Planétaire RVB -> CH4
                w._vider_seq()
                w._preset_planetaire()
                self.assertEqual([e.filtre for e in w.etapes_seq], ["UV/IR-Cut", "CH4 889 nm"])
            finally:
                w._deconnecter()
        finally:
            w.close()

    def test_garde_thermique_et_age_apprentissage_autofocus(self):
        roue = RoueFiltresSimulee.graviton_5_positions()
        profils = {
            "UV/IR-Cut": ProfilFiltre("UV/IR-Cut", offset_pas=0),
            "IR685": ProfilFiltre("IR685", offset_pas=100),
            "CH4 889 nm": ProfilFiltre("CH4 889 nm", offset_pas=150),
            "Libre": ProfilFiltre("Libre", offset_pas=0),
            "DARK": ProfilFiltre("DARK", offset_pas=0),
        }
        gf = GestFiltres(roue, profils, age_max_ref_min=15.0, ecart_temp_max_c=0.5)
        t0 = 1_700_000_000.0
        gf.definir_reference("UV/IR-Cut", 20000, temperature_c=12.0, instant_s=t0)
        self.assertIsNone(gf.dernier_refus_apprentissage)
        self.assertIsNone(gf.dernier_avertissement_apprentissage)

        # Référence fraîche (5 min) et stable (0,2 °C) -> apprentissage accepté sans avertissement
        off_ch4 = gf.apprendre_autofocus("CH4 889 nm", 20175, temperature_c=11.8, instant_s=t0 + 5 * 60.0)
        self.assertEqual(off_ch4, 175)
        self.assertEqual(gf.profils["CH4 889 nm"].offset_pas, 175)
        self.assertIsNone(gf.dernier_refus_apprentissage)
        self.assertIsNone(gf.dernier_avertissement_apprentissage)

        # Référence trop ancienne (20 min > 15 min) -> refusé sans altérer l'offset existant
        off_age = gf.apprendre_autofocus("IR685", 20140, temperature_c=11.9, instant_s=t0 + 20 * 60.0)
        self.assertIsNone(off_age)
        self.assertEqual(gf.profils["IR685"].offset_pas, 100)
        self.assertIn("ancienne", gf.dernier_refus_apprentissage)

        # Dérive thermique excessive (1,1 °C > 0,5 °C) -> refusé
        off_temp = gf.apprendre_autofocus("IR685", 20140, temperature_c=10.9, instant_s=t0 + 3 * 60.0)
        self.assertIsNone(off_temp)
        self.assertEqual(gf.profils["IR685"].offset_pas, 100)
        self.assertIn("thermique", gf.dernier_refus_apprentissage)

        # Seuils élargis explicitement -> accepté
        off_ok = gf.apprendre_autofocus(
            "IR685", 20140, temperature_c=10.9, instant_s=t0 + 20 * 60.0,
            age_max_ref_min=30.0, ecart_temp_max_c=1.5,
        )
        self.assertEqual(off_ok, 140)
        self.assertEqual(gf.profils["IR685"].offset_pas, 140)
        self.assertIsNone(gf.dernier_refus_apprentissage)

        # Température inconnue (None) -> non ignorée en silence : avertissement explicite tracé
        off_sans_t = gf.apprendre_autofocus("IR685", 20145, temperature_c=None, instant_s=t0 + 2 * 60.0)
        self.assertEqual(off_sans_t, 145)
        self.assertIsNotNone(gf.dernier_avertissement_apprentissage)
        self.assertIn("température inconnue", gf.dernier_avertissement_apprentissage)

        gf.definir_reference("UV/IR-Cut", 20000, temperature_c=None, instant_s=t0)
        self.assertIsNotNone(gf.dernier_avertissement_apprentissage)
        self.assertIn("température", gf.dernier_avertissement_apprentissage)


if __name__ == "__main__":
    unittest.main()
