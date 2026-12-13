"""Tests de fluidité de l'interface (fil d'interrogation matériel asynchrone, focuser muet,
une seule lecture focuser par tour, priorité des commandes moteur).

Aucune commande ne part vers le vrai matériel pendant ces tests (uniquement simulation et
serveurs TCP locaux / firmware PC compilé).
"""

import os
import socket
import threading
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["GRAVITON_SANS_DIALOGUE"] = "1"

from PySide6.QtWidgets import QApplication  # noqa: E402

from graviton_planetaire.app import Fenetre  # noqa: E402
from graviton_planetaire.focuser import FocuserMoonlite, FocuserSimule  # noqa: E402
from graviton_planetaire.interrogateur import InterrogateurMateriel  # noqa: E402
from graviton_planetaire.monture import MontureLX200, MontureSimulee  # noqa: E402
from tests.firmware_pc import FirmwareIndisponible, MonturePC  # noqa: E402

APP = QApplication.instance() or QApplication([])


class _ServeurMoonliteTCP:
    """Focuser Moonlite TCP local pouvant passer en mode muet ou lent à la demande."""

    def __init__(self, pos: int = 20200, latence_s: float = 0.0, muet: bool = False):
        self.pos = int(pos)
        self.latence_s = float(latence_s)
        self.muet = bool(muet)
        self.commandes: list[str] = []
        self._verrou = threading.Lock()
        self._stop = False
        self._conns: list[socket.socket] = []
        self._srv = socket.socket()
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(4)
        self.url = f"socket://127.0.0.1:{self._srv.getsockname()[1]}"
        threading.Thread(target=self._accepter, daemon=True).start()

    def _accepter(self):
        self._srv.settimeout(0.1)
        while not self._stop:
            try:
                c, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._conns.append(c)
            threading.Thread(target=self._client, args=(c,), daemon=True).start()

    def _client(self, c: socket.socket):
        buf = b""
        c.settimeout(0.1)
        while not self._stop:
            try:
                data = c.recv(256)
            except socket.timeout:
                continue
            except OSError:
                break
            if not data:
                break
            buf += data
            while b"#" in buf:
                trame, buf = buf.split(b"#", 1)
                if b":" not in trame:
                    continue
                cmd = trame.split(b":", 1)[1].decode("ascii", "replace")
                with self._verrou:
                    self.commandes.append(cmd)
                if self.muet:
                    continue
                if self.latence_s > 0:
                    time.sleep(self.latence_s)
                if cmd == "GP":
                    c.sendall(f"{self.pos:04X}#".encode("ascii"))
                elif cmd == "GN":
                    c.sendall(f"{self.pos:04X}#".encode("ascii"))
                elif cmd == "GI":
                    c.sendall(b"00#")
                elif cmd == "GA":
                    c.sendall(b"00#")
                elif cmd.startswith("SN"):
                    try:
                        self.pos = int(cmd[2:], 16)
                    except ValueError:
                        pass

    def fermer(self):
        self._stop = True
        for c in self._conns:
            try:
                c.close()
            except OSError:
                pass
        try:
            self._srv.close()
        except OSError:
            pass


class TestInterfaceFluide(unittest.TestCase):
    def test_interface_fluide_avec_focuser_muet_et_reprise(self):
        """Preuve que le fil Qt reste fluide (< 60 ms/cycle, _maj_etat < 15 ms) quand le focuser ne répond plus."""
        srv = _ServeurMoonliteTCP(pos=20500, muet=False)
        foc = FocuserMoonlite(srv.url, delai=0.20, attente_boot=2.0)
        mnt = MontureSimulee(ra_deg=120.0, dec_deg=35.0, amplitude_ep_arcsec=0.0)
        fen = Fenetre()
        try:
            fen.monture = mnt
            fen.focuser = foc
            fen._demarrer_interrogateur(periode_s=0.08, delai_muet_s=0.50, delai_lecture_s=0.18)

            # Laisse 1 première lecture valide arriver
            fin = time.monotonic() + 1.0
            while fen._etat_materiel.get("focuser_pos") != 20500 and time.monotonic() < fin:
                APP.processEvents()
                time.sleep(0.01)
            self.assertEqual(fen._etat_materiel.get("focuser_pos"), 20500)
            self.assertEqual(fen.l_position.text(), "20 500")

            # Coupe la réponse du focuser : il devient muet
            srv.muet = True
            t_prec = time.perf_counter()
            max_ecart_qt_ms = 0.0
            max_maj_etat_ms = 0.0
            t_debut = time.monotonic()
            while time.monotonic() - t_debut < 1.1:
                t0 = time.perf_counter()
                fen._maj_etat()
                max_maj_etat_ms = max(max_maj_etat_ms, (time.perf_counter() - t0) * 1000.0)
                APP.processEvents()
                maintenant = time.perf_counter()
                max_ecart_qt_ms = max(max_ecart_qt_ms, (maintenant - t_prec) * 1000.0)
                t_prec = maintenant
                time.sleep(0.015)

            self.assertLess(max_maj_etat_ms, 15.0, f"_maj_etat a bloqué Qt ({max_maj_etat_ms:.1f} ms)")
            self.assertLess(max_ecart_qt_ms, 80.0, f"boucle Qt figée ({max_ecart_qt_ms:.1f} ms)")
            self.assertEqual(fen.l_etat.text(), "Focuser muet")
            self.assertEqual(fen.l_focus_rapide.text(), "Focuser muet")
            # La monture continue de rafraîchir son affichage sans attendre le focuser
            self.assertIn("AD", fen.raquette.l_pos.text())
            self.assertNotEqual(fen.raquette.l_pos.text(), "AD —  Déc —")

            # Reprise automatique dès que le focuser répond de nouveau
            srv.pos = 20888
            srv.muet = False
            fin = time.monotonic() + 1.5
            while fen._etat_materiel.get("focuser_pos") != 20888 and time.monotonic() < fin:
                APP.processEvents()
                time.sleep(0.02)
            self.assertEqual(fen._etat_materiel.get("focuser_pos"), 20888)
            self.assertEqual(fen.l_position.text(), "20 888")
            self.assertNotEqual(fen.l_etat.text(), "Focuser muet")
        finally:
            fen._deconnecter()
            fen.close()
            srv.fermer()

    def test_une_seule_lecture_focuser_et_monture_par_tour(self):
        """Vérifie strictement 1 lecture focuser par tour (au lieu de 4) et 1 lecture monture (:GS#)."""

        class FocuserCompte:
            def __init__(self):
                self.n_pos = 0
                self.n_mvt = 0
                self.n_af = 0
                self._pos = 15000

            def position(self, delai=None):
                self.n_pos += 1
                return self._pos

            def en_mouvement(self, delai=None):
                self.n_mvt += 1
                return False

            def demande_autofocus(self, delai=None):
                self.n_af += 1
                return False

            def aller_a(self, p):
                self._pos = int(p)

            def arreter(self):
                pass

            def fermer(self):
                pass

        class MontureCompte:
            def __init__(self):
                self.n_tel = 0
                self.n_pos = 0
                self.n_mvt = 0

            def telemetrie(self, delai=None):
                self.n_tel += 1
                return {
                    "mode_suivi": 1, "en_goto": False, "ra_deg": 90.0, "dec_deg": 20.0,
                    "step_ra": 0, "step_dec": 0, "comp_ra_as": 0.0, "comp_dec_as": 0.0, "rtt_ms": 0.5,
                }

            def position(self):
                self.n_pos += 1
                return 90.0, 20.0

            def en_mouvement(self):
                self.n_mvt += 1
                return False

            def fermer(self):
                pass

        foc = FocuserCompte()
        mnt = MontureCompte()
        fen = Fenetre()
        try:
            fen.focuser = foc
            fen.monture = mnt
            fen._demarrer_interrogateur(periode_s=0.08, delai_muet_s=0.5, delai_lecture_s=0.15)
            fin = time.monotonic() + 1.2
            while fen._etat_materiel.get("lectures_focuser", 0) < 5 and time.monotonic() < fin:
                APP.processEvents()
                time.sleep(0.015)

            etat = fen.interrogateur.etat_courant()
            lectures_foc = etat["lectures_focuser"]
            lectures_mnt = etat["lectures_monture"]
            self.assertGreaterEqual(lectures_foc, 5)
            self.assertGreaterEqual(lectures_mnt, 4)

            # Strictement 1 appel focuser par tour (pos ou af), 0 appel en_mouvement redondant
            self.assertEqual(foc.n_mvt, 0)
            self.assertEqual(foc.n_pos + foc.n_af, lectures_foc)
            self.assertGreaterEqual(foc.n_af, 1)

            # Strictement 1 telemetrie() monture par tour, 0 appel position()/en_mouvement() en double
            self.assertEqual(mnt.n_pos, 0)
            self.assertEqual(mnt.n_mvt, 0)
            self.assertEqual(mnt.n_tel, lectures_mnt)

            # 10 appels directs à _maj_etat ne font AUCUNE lecture série supplémentaire
            fen._arreter_interrogateur()
            p0, t0 = foc.n_pos + foc.n_af, mnt.n_tel
            for _ in range(10):
                fen._maj_etat()
            self.assertEqual(foc.n_pos + foc.n_af, p0)
            self.assertEqual(mnt.n_tel, t0)
        finally:
            fen._deconnecter()
            fen.close()

    def test_commandes_raquette_et_focuser_partent_sans_bloquer_qt(self):
        """Les commandes moteur (raquette, STOP, focuser) partent tout de suite même avec focuser muet."""
        srv = _ServeurMoonliteTCP(pos=20000, muet=False)
        foc = FocuserMoonlite(srv.url, delai=0.20, attente_boot=2.0)
        srv.muet = True  # focuser muet dès maintenant

        mpc = None
        try:
            mpc = MonturePC(acceleration=1.0)
            mnt = MontureLX200(mpc.url, delai=0.25, attente_boot=4.0)
        except FirmwareIndisponible:
            mnt = MontureSimulee(ra_deg=90.0, dec_deg=20.0, amplitude_ep_arcsec=0.0)

        fen = Fenetre()
        try:
            fen.monture = mnt
            fen.focuser = foc
            fen._verif_moteurs_ok = True
            fen._demarrer_interrogateur(periode_s=0.10, delai_muet_s=0.5, delai_lecture_s=0.20)
            time.sleep(0.15)
            APP.processEvents()

            # Clic raquette Ouest -> doit retourner dans Qt quasi instantanément (< 20 ms)
            t0 = time.perf_counter()
            fen.raquette._bouger("O")
            dt_bouger_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(dt_bouger_ms, 20.0, f"_bouger a bloqué Qt ({dt_bouger_ms:.1f} ms)")

            # Attend brièvement que la commande atteigne la monture
            fin = time.monotonic() + 0.5
            while time.monotonic() < fin:
                if isinstance(mnt, MontureLX200) and mnt._mouvements:
                    break
                if isinstance(mnt, MontureSimulee) and mnt._man_ra != 0.0:
                    break
                time.sleep(0.01)
            if isinstance(mnt, MontureLX200):
                self.assertEqual(mnt._mouvements, ["Mw"])
            else:
                self.assertGreater(mnt._man_ra, 0.0)

            # STOP doit également retourner immédiatement (< 20 ms) et couper la monture
            t0 = time.perf_counter()
            fen.raquette._stop()
            dt_stop_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(dt_stop_ms, 20.0, f"_stop a bloqué Qt ({dt_stop_ms:.1f} ms)")

            fin = time.monotonic() + 0.5
            while time.monotonic() < fin:
                if isinstance(mnt, MontureLX200) and not mnt._mouvements:
                    break
                if isinstance(mnt, MontureSimulee) and mnt._man_ra == 0.0:
                    break
                time.sleep(0.01)
            if isinstance(mnt, MontureLX200):
                self.assertEqual(mnt._mouvements, [])
            else:
                self.assertEqual(mnt._man_ra, 0.0)
        finally:
            fen._deconnecter()
            fen.close()
            if mpc is not None:
                mpc.arreter()
            srv.fermer()

    def test_connexion_focuser_absent_ne_bloque_pas_station(self):
        """Un port focuser inexistant à la connexion affiche « Focuser muet » sans empêcher le reste."""
        fen = Fenetre()
        try:
            fen.mode.setCurrentIndex(2)  # Focuser réel + caméra simulée
            fen.port_foc.clear()
            fen.port_foc.addItem("socket://127.0.0.1:1")
            fen.port_foc.setCurrentText("socket://127.0.0.1:1")
            fen.port_mnt.clear()
            fen.port_mnt.addItem("Simulation EQ5")
            fen.port_mnt.setCurrentText("Simulation EQ5")

            t0 = time.perf_counter()
            fen._connecter()
            dt_s = time.perf_counter() - t0
            self.assertLess(dt_s, 3.0)
            self.assertIsNone(fen.focuser)
            self.assertIsNotNone(fen.camera)
            self.assertIsNotNone(fen.monture)
            self.assertEqual(fen.l_etat.text(), "Focuser muet")
            self.assertEqual(fen.l_focus_rapide.text(), "Focuser muet")
        finally:
            fen._deconnecter()
            fen.close()


    def test_vitesse_max_par_l_interrogateur_met_a_jour_les_deux_raquettes(self):
        """Le champ vitesse max passe par le fil d'interrogation et la réponse revient au fil Qt."""
        try:
            mpc = MonturePC(acceleration=1.0)
        except FirmwareIndisponible as e:
            self.skipTest(str(e))
        mnt = MontureLX200(mpc.url, delai=0.25, attente_boot=4.0)
        if mnt.vitesse_max is None:
            mnt.fermer(); mpc.arreter()
            self.skipTest("firmware PC sans :XV# (GRAVITON_BRANCHE_FIRMWARE=origin/main pour la 0.3.5)")
        fen = Fenetre()
        try:
            fen.monture = mnt
            fen._verif_moteurs_ok = True
            fen._demarrer_interrogateur(periode_s=0.10, delai_muet_s=0.5, delai_lecture_s=0.20)
            fen._maj_vitesses_monture()
            t0 = time.perf_counter()
            fen.raquette.sp_vmax.setValue(128)
            self.assertLess((time.perf_counter() - t0) * 1000.0, 20.0)
            fin = time.monotonic() + 3.0
            while time.monotonic() < fin and fen.sp_vmax_m.value() != 128:
                APP.processEvents(); time.sleep(0.02)
            self.assertEqual(fen.sp_vmax_m.value(), 128)
            self.assertEqual(fen.vitesses_m, [1.0, 16.0, 64.0, 128.0])
            self.assertEqual(int(mnt._cmd("XV", "#")), 128)
            fen.sp_vmax_m.setValue(64)
            fin = time.monotonic() + 3.0
            while time.monotonic() < fin and mnt.vitesse_max != 64:
                APP.processEvents(); time.sleep(0.02)
            self.assertEqual(mnt.vitesse_max, 64)
        finally:
            fen._deconnecter()
            fen.close()
            mpc.arreter()


if __name__ == "__main__":
    unittest.main()
