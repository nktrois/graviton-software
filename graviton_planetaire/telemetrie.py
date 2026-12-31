"""Enregistrement des positions des moteurs (monture et focuser) pour le journal de nuit."""

from collections import deque
import csv
import os
import threading
import time


class EnregistreurSession:
    """Écrit dans un CSV les positions lues sur la monture et le focuser."""

    def __init__(self, dossier: str, max_tampon: int = 4000):
        self.dossier = dossier
        os.makedirs(dossier, exist_ok=True)
        self.chemin_tel = os.path.join(dossier, "telemetrie_moteurs.csv")
        self._t0 = time.monotonic()
        self.phase = "init"
        self._verrou = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.tampon_tel = deque(maxlen=max_tampon)
        self.nb_echantillons = 0
        self._derniere_tel = {}

        self._f_tel = open(self.chemin_tel, "w", newline="", encoding="utf-8")
        self._w_tel = csv.writer(self._f_tel)
        self._w_tel.writerow([
            "t_rel_s", "phase", "mode_suivi", "ra_deg", "dec_deg",
            "step_ra", "step_dec",
            "foc_pos", "foc_cible", "foc_optique", "foc_mouvement",
            "err_ra_as", "err_dec_as", "rtt_mnt_ms", "rtt_foc_ms",
        ])

    def definir_phase(self, nom: str) -> None:
        self.phase = str(nom)

    def enregistrer_mesure(self, tm: dict | None = None, tf: dict | None = None,
                           err_ra_as: float = None, err_dec_as: float = None) -> dict:
        """Enregistre une mesure déjà lue par l'interrogateur sans ré-interroger les ports série."""
        t_rel = time.monotonic() - self._t0
        tm = tm or {}
        tf = tf or {}
        row = {
            "t_rel_s": round(t_rel, 4),
            "phase": self.phase,
            "mode_suivi": tm.get("mode_suivi", ""),
            "ra_deg": tm.get("ra_deg", ""),
            "dec_deg": tm.get("dec_deg", ""),
            "step_ra": tm.get("step_ra", ""),
            "step_dec": tm.get("step_dec", ""),
            "foc_pos": tf.get("pos", ""),
            "foc_cible": tf.get("cible", ""),
            "foc_optique": tf.get("optique", ""),
            "foc_mouvement": int(bool(tf.get("en_mouvement", False))) if tf else "",
            "err_ra_as": "" if err_ra_as is None else round(float(err_ra_as), 4),
            "err_dec_as": "" if err_dec_as is None else round(float(err_dec_as), 4),
            "rtt_mnt_ms": tm.get("rtt_ms", ""),
            "rtt_foc_ms": tf.get("rtt_ms", ""),
        }
        with self._verrou:
            if not self._f_tel.closed:
                self._w_tel.writerow(list(row.values()))
            self.tampon_tel.append(row)
            self.nb_echantillons += 1
            self._derniere_tel = row
        return row

    def echantillonner_une_fois(self, monture=None, focuser=None,
                               err_ra_as: float = None, err_dec_as: float = None) -> dict:
        tm = {}
        tf = {}
        if monture is not None:
            try:
                tm = monture.telemetrie()
            except Exception:
                tm = {}
        if focuser is not None:
            try:
                tf = focuser.telemetrie()
            except Exception:
                tf = {}
        return self.enregistrer_mesure(tm=tm, tf=tf, err_ra_as=err_ra_as, err_dec_as=err_dec_as)

    def demarrer_echantillonnage(self, monture=None, focuser=None, freq_hz: float = 5.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        periode = max(0.05, 1.0 / max(freq_hz, 0.5))

        def boucle():
            while not self._stop.is_set():
                self.echantillonner_une_fois(monture=monture, focuser=focuser)
                self._stop.wait(periode)

        self._thread = threading.Thread(target=boucle, daemon=True)
        self._thread.start()

    def arreter_echantillonnage(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def fermer(self) -> None:
        self.arreter_echantillonnage()
        with self._verrou:
            if not self._f_tel.closed:
                self._f_tel.close()
