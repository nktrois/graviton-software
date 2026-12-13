"""Interrogation asynchrone du matériel (monture + focuser) et file prioritaire de commandes.

Évite tout blocage du fil Qt :
- un fil de lecture indépendant par appareil (un focuser muet ne ralentit jamais la monture ni l'UI) ;
- une seule lecture focuser par tour (alternance :GP# / :GA#, mouvement déduit de la position) ;
- une seule lecture monture par tour (:GS# via telemetrie()) ;
- les commandes de mouvement (raquette, STOP, focuser) passent en priorité devant les lectures ;
- un appareil muet passe en repli (backoff) et remonte « Focuser muet » / « Monture muette ».
"""

from collections import deque
import threading
import time

from PySide6.QtCore import QThread, Signal


class InterrogateurMateriel(QThread):
    """QThread qui interroge monture et focuser à son rythme et publie l'état par signal Qt."""

    etat_pret = Signal(dict)
    erreur_commande = Signal(str, str)  # (appareil, message)

    def __init__(
        self,
        monture=None,
        focuser=None,
        *,
        periode_s: float = 0.25,
        delai_muet_s: float = 2.0,
        delai_lecture_s: float = 0.25,
        tours_par_af: int = 4,
        journal=None,
        parent=None,
    ):
        super().__init__(parent)
        self._monture = monture
        self._focuser = focuser
        self.periode_s = max(0.05, float(periode_s))
        self.delai_muet_s = max(0.2, float(delai_muet_s))
        self.delai_lecture_s = max(0.05, float(delai_lecture_s))
        self.tours_par_af = max(1, int(tours_par_af))
        self._journal = journal

        self._stop = threading.Event()
        self._verrou_etat = threading.Lock()
        self._etat: dict = {
            "monture_presente": monture is not None,
            "monture_ok": False,
            "monture_muette": False,
            "monture_erreur": "",
            "ra_deg": None,
            "dec_deg": None,
            "monture_en_mouvement": False,
            "mode_suivi": None,
            "monture_tel": None,
            "focuser_present": focuser is not None,
            "focuser_ok": False,
            "focuser_muet": False,
            "focuser_erreur": "",
            "focuser_pos": None,
            "focuser_en_mouvement": False,
            "demande_af": False,
            "focuser_tel": None,
            "lectures_focuser": 0,
            "lectures_monture": 0,
        }

        # Files de commandes prioritaires indépendantes (monture et focuser)
        self._verrou_cmd_mnt = threading.Lock()
        self._file_cmd_mnt: deque = deque()
        self._reveil_mnt = threading.Event()

        self._verrou_cmd_foc = threading.Lock()
        self._file_cmd_foc: deque = deque()
        self._reveil_foc = threading.Event()
        self._cible_focuser: int | None = None

        self._change = threading.Event()
        self._th_mnt: threading.Thread | None = None
        self._th_foc: threading.Thread | None = None

    def definir_journal(self, journal) -> None:
        """Branche/débranche le journal sans créer un autre lecteur du matériel."""
        with self._verrou_etat:
            self._journal = journal

    def _enregistrer_telemetrie(self, *, tm=None, tf=None) -> None:
        with self._verrou_etat:
            journal = self._journal
        if journal is not None and hasattr(journal, "enregistrer_telemetrie_moteurs"):
            try:
                journal.enregistrer_telemetrie_moteurs(tm=tm, tf=tf)
            except Exception:
                pass

    def etat_courant(self) -> dict:
        """Retourne un instantané thread-safe du dernier état lu (0 appel série)."""
        with self._verrou_etat:
            return dict(self._etat)

    def definir_cible_focuser(self, cible: int | None) -> None:
        with self._verrou_cmd_foc:
            self._cible_focuser = None if cible is None else int(cible)

    def commander_monture(
        self,
        fn,
        *,
        cle_fusion: str | None = None,
        vider_file: bool = False,
        rappel_ok=None,
        rappel_erreur=None,
    ) -> None:
        """Enfile une commande monture prioritaire (retour immédiat dans le fil Qt)."""
        if self._monture is None or self._stop.is_set():
            return
        if hasattr(self._monture, "signaler_commande_prioritaire"):
            try:
                self._monture.signaler_commande_prioritaire()
            except Exception:
                pass
        with self._verrou_cmd_mnt:
            if vider_file:
                self._file_cmd_mnt.clear()
            elif cle_fusion is not None:
                self._file_cmd_mnt = deque(
                    item for item in self._file_cmd_mnt if item[0] != cle_fusion
                )
            self._file_cmd_mnt.append((cle_fusion, fn, rappel_ok, rappel_erreur))
        self._reveil_mnt.set()

    def commander_focuser(
        self,
        fn,
        *,
        cle_fusion: str | None = None,
        vider_file: bool = False,
        cible: int | None = None,
        rappel_ok=None,
        rappel_erreur=None,
    ) -> None:
        """Enfile une commande focuser prioritaire (retour immédiat dans le fil Qt)."""
        if self._focuser is None or self._stop.is_set():
            return
        if hasattr(self._focuser, "signaler_commande_prioritaire"):
            try:
                self._focuser.signaler_commande_prioritaire()
            except Exception:
                pass
        with self._verrou_cmd_foc:
            if vider_file:
                self._file_cmd_foc.clear()
            elif cle_fusion is not None:
                self._file_cmd_foc = deque(
                    item for item in self._file_cmd_foc if item[0] != cle_fusion
                )
            if cible is not None:
                self._cible_focuser = int(cible)
            elif vider_file:
                self._cible_focuser = None
            self._file_cmd_foc.append((cle_fusion, fn, rappel_ok, rappel_erreur))
        self._reveil_foc.set()

    def _vider_commandes_monture(self) -> bool:
        executee = False
        while not self._stop.is_set():
            with self._verrou_cmd_mnt:
                if not self._file_cmd_mnt:
                    break
                _, fn, rappel_ok, rappel_erreur = self._file_cmd_mnt.popleft()
            executee = True
            try:
                res = fn(self._monture)
                if rappel_ok is not None:
                    try:
                        rappel_ok(res)
                    except Exception:
                        pass
            except Exception as exc:
                if rappel_erreur is not None:
                    try:
                        rappel_erreur(exc)
                    except Exception:
                        pass
                self.erreur_commande.emit("monture", str(exc))
        return executee

    def _vider_commandes_focuser(self) -> bool:
        executee = False
        while not self._stop.is_set():
            with self._verrou_cmd_foc:
                if not self._file_cmd_foc:
                    break
                _, fn, rappel_ok, rappel_erreur = self._file_cmd_foc.popleft()
            executee = True
            try:
                res = fn(self._focuser)
                if rappel_ok is not None:
                    try:
                        rappel_ok(res)
                    except Exception:
                        pass
            except Exception as exc:
                if rappel_erreur is not None:
                    try:
                        rappel_erreur(exc)
                    except Exception:
                        pass
                self.erreur_commande.emit("focuser", str(exc))
        return executee

    def _lire_monture_une_fois(self) -> None:
        m = self._monture
        if m is None:
            return
        try:
            t0 = time.perf_counter()
            if hasattr(m, "telemetrie"):
                try:
                    tm = m.telemetrie(delai=self.delai_lecture_s)
                except TypeError:
                    tm = m.telemetrie()
            else:
                ra, dec = m.position()
                tm = {
                    "mode_suivi": 1,
                    "en_goto": False,
                    "ra_deg": ra,
                    "dec_deg": dec,
                    "step_ra": 0,
                    "step_dec": 0,
                    "comp_ra_as": 0.0,
                    "comp_dec_as": 0.0,
                    "rtt_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            if not isinstance(tm, dict) or tm.get("ra_deg") is None or tm.get("dec_deg") is None:
                raise IOError("télémétrie monture incomplète")
            with self._verrou_etat:
                self._etat["monture_ok"] = True
                self._etat["monture_muette"] = False
                self._etat["monture_erreur"] = ""
                self._etat["ra_deg"] = float(tm["ra_deg"])
                self._etat["dec_deg"] = float(tm["dec_deg"])
                self._etat["monture_en_mouvement"] = bool(tm.get("en_goto", False))
                self._etat["mode_suivi"] = tm.get("mode_suivi")
                self._etat["monture_tel"] = tm
                self._etat["lectures_monture"] += 1
            self._change.set()
            self._enregistrer_telemetrie(tm=tm, tf=None)
        except Exception as exc:
            with self._verrou_etat:
                self._etat["monture_ok"] = False
                self._etat["monture_muette"] = True
                self._etat["monture_erreur"] = str(exc)
                self._etat["monture_tel"] = None
            self._change.set()

    def _lire_focuser_une_fois(self, tour: int, pos_prec: int | None, stable_tours: int) -> tuple[int | None, int]:
        """Effectue au plus UNE seule lecture série focuser par tour (position ou demande AF)."""
        foc = self._focuser
        if foc is None:
            return pos_prec, stable_tours
        try:
            t0 = time.perf_counter()
            verifier_af = (tour % self.tours_par_af == (self.tours_par_af - 1)) and pos_prec is not None
            if verifier_af:
                try:
                    demande_af = bool(foc.demande_autofocus(delai=self.delai_lecture_s))
                except TypeError:
                    demande_af = bool(foc.demande_autofocus())
                with self._verrou_etat:
                    self._etat["focuser_ok"] = True
                    self._etat["focuser_muet"] = False
                    self._etat["focuser_erreur"] = ""
                    self._etat["demande_af"] = demande_af
                    self._etat["lectures_focuser"] += 1
                self._change.set()
                return pos_prec, stable_tours

            try:
                pos = int(foc.position(delai=self.delai_lecture_s))
            except TypeError:
                pos = int(foc.position())
            rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            with self._verrou_cmd_foc:
                cible = self._cible_focuser
                if cible is not None and pos == cible:
                    self._cible_focuser = None
                    cible = None

            if pos_prec is not None and pos != pos_prec:
                bouge = True
                stable_tours = 0
            else:
                stable_tours = stable_tours + 1 if pos_prec is not None else 0
                if cible is not None and pos != cible and stable_tours < 2:
                    bouge = True
                else:
                    bouge = False
                    if stable_tours >= 2:
                        with self._verrou_cmd_foc:
                            self._cible_focuser = None

            tf = {
                "pos": pos,
                "cible": cible if cible is not None else pos,
                "en_mouvement": bouge,
                "optique": float(pos),
                "jeu": 0,
                "rtt_ms": rtt_ms,
            }
            with self._verrou_etat:
                self._etat["focuser_ok"] = True
                self._etat["focuser_muet"] = False
                self._etat["focuser_erreur"] = ""
                self._etat["focuser_pos"] = pos
                self._etat["focuser_en_mouvement"] = bouge
                self._etat["demande_af"] = False
                self._etat["focuser_tel"] = tf
                self._etat["lectures_focuser"] += 1
            self._change.set()
            self._enregistrer_telemetrie(tm=None, tf=tf)
            return pos, stable_tours
        except Exception as exc:
            with self._verrou_etat:
                self._etat["focuser_ok"] = False
                self._etat["focuser_muet"] = True
                self._etat["focuser_erreur"] = str(exc)
                self._etat["focuser_en_mouvement"] = False
                self._etat["demande_af"] = False
                self._etat["focuser_tel"] = None
            self._change.set()
            return pos_prec, 0

    def _boucle_monture(self) -> None:
        prochain_poll = 0.0
        while not self._stop.is_set():
            self._reveil_mnt.clear()
            a_cmd = self._vider_commandes_monture()
            maintenant = time.monotonic()
            # Si des commandes ont été traitées, on exécute immédiatement toute autre commande en attente
            if a_cmd and self._file_cmd_mnt:
                continue
            if maintenant >= prochain_poll:
                self._lire_monture_une_fois()
                with self._verrou_etat:
                    muette = self._etat["monture_muette"]
                prochain_poll = time.monotonic() + (self.delai_muet_s if muette else self.periode_s)
            attente = max(0.01, min(self.periode_s, prochain_poll - time.monotonic()))
            self._reveil_mnt.wait(attente)

    def _boucle_focuser(self) -> None:
        prochain_poll = 0.0
        tour = 0
        pos_prec: int | None = None
        stable_tours = 0
        while not self._stop.is_set():
            self._reveil_foc.clear()
            a_cmd = self._vider_commandes_focuser()
            if a_cmd:
                # Après une commande focuser, on force une relecture position au tour suivant
                prochain_poll = 0.0
                if self._file_cmd_foc:
                    continue
            maintenant = time.monotonic()
            if maintenant >= prochain_poll:
                pos_prec, stable_tours = self._lire_focuser_une_fois(tour, pos_prec, stable_tours)
                tour += 1
                with self._verrou_etat:
                    muet = self._etat["focuser_muet"]
                prochain_poll = time.monotonic() + (self.delai_muet_s if muet else self.periode_s)
            attente = max(0.01, min(self.periode_s, prochain_poll - time.monotonic()))
            self._reveil_foc.wait(attente)

    def run(self) -> None:
        if self._stop.is_set():
            return
        if self._monture is not None:
            self._th_mnt = threading.Thread(target=self._boucle_monture, daemon=True)
            self._th_mnt.start()
        if self._focuser is not None:
            self._th_foc = threading.Thread(target=self._boucle_focuser, daemon=True)
            self._th_foc.start()

        while not self._stop.is_set():
            if self._change.wait(self.periode_s):
                self._change.clear()
                snap = self.etat_courant()
                self.etat_pret.emit(snap)
                if snap.get("demande_af"):
                    with self._verrou_etat:
                        self._etat["demande_af"] = False

        for th in (self._th_mnt, self._th_foc):
            if th is not None and th.is_alive():
                th.join(timeout=1.5)

    def arreter(self) -> None:
        self._stop.set()
        self._reveil_mnt.set()
        self._reveil_foc.set()
        self._change.set()
