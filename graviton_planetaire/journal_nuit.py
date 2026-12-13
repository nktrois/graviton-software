"""Journal de nuit (mode labo) : tout ce que la station mesure pendant une vraie nuit, en direct, pour l'article.

Un dossier par nuit (`captures/nuit_AAAAMMJJ_HHMMSS/`) :

- `session.json`        profil optique, matériel, réglages, version du logiciel ;
- `images.csv`          une ligne par image affichée : pose, gain, focuser, netteté, étoiles, FWHM, HFR ;
- `guidage.csv`         erreur mesurée AD/Déc, impulsions envoyées, compensation prédite par la loi ;
- `autofocus.csv`       chaque point de chaque balayage (méthode, position, mesure) et le résultat ;
- `evenements.csv`      GOTO, résolution astrométrique, changement de cible ou de profil, dithering ;
- `telemetrie_moteurs.csv`, `commandes_moteurs.csv`  télémétrie des moteurs à 5 Hz (`telemetrie.py`).

Les fichiers sont vidés sur le disque à chaque ligne : une coupure de courant ne perd que la dernière.
"""

import csv
import json
import os
import subprocess
import threading
import time
from datetime import datetime, timezone

from .telemetrie import EnregistreurSession


def _version_logiciel() -> str:
    """Version du paquet, suivie du commit exact quand on tourne depuis le dépôt (pas dans Graviton.exe)."""
    from . import __version__
    try:
        racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=racine, capture_output=True,
                                text=True, timeout=3).stdout.strip()
    except Exception:
        commit = ""
    return f"{__version__} ({commit})" if commit else __version__


class JournalNuit:
    ENTETES = {
        "images": ["t_utc", "t_rel_s", "cible", "mode", "pose_ms", "gain", "filtre", "focuser",
                   "nettete", "etoiles", "fwhm_px", "fwhm_arcsec", "hfr_px", "allongement"],
        "guidage": ["t_utc", "t_rel_s", "source", "dx_px", "dy_px", "err_ra_as", "err_dec_as",
                    "impulsion_ra_as", "impulsion_dec_as", "loi_ra_as_s", "loi_dec_as_s"],
        "autofocus": ["t_utc", "t_rel_s", "balayage", "methode", "filtre", "position", "mesure", "resultat"],
        "evenements": ["t_utc", "t_rel_s", "type", "detail"],
        "sequences": ["t_utc", "t_rel_s", "cible", "filtre", "mode", "poses", "pose_ms", "gain",
                      "focuser", "offset_pas", "seeing", "fichier"],
    }

    def __init__(self, dossier_racine: str = "captures", infos: dict = None):
        self.dossier = os.path.join(dossier_racine, datetime.now().strftime("nuit_%Y%m%d_%H%M%S"))
        os.makedirs(self.dossier, exist_ok=True)
        self._t0 = time.monotonic()
        self._verrou = threading.Lock()
        self._fichiers, self._ecrivains = {}, {}
        for nom, entete in self.ENTETES.items():
            f = open(os.path.join(self.dossier, f"{nom}.csv"), "w", newline="", encoding="utf-8")
            w = csv.writer(f)
            w.writerow(entete)
            f.flush()
            self._fichiers[nom], self._ecrivains[nom] = f, w
        self.compteurs = {nom: 0 for nom in self.ENTETES}
        self.balayage = 0
        self.moteurs = None
        session = {"debut_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "logiciel": _version_logiciel()}
        session.update(infos or {})
        self._session = session
        self._ecrire_session()

    def _ecrire_session(self):
        with open(os.path.join(self.dossier, "session.json"), "w", encoding="utf-8") as f:
            json.dump(self._session, f, indent=2, ensure_ascii=False, default=str)

    def completer_session(self, **infos) -> None:
        self._session.update(infos)
        self._ecrire_session()

    def _ligne(self, nom: str, valeurs: list) -> None:
        t = [datetime.now(timezone.utc).isoformat(timespec="milliseconds"), f"{time.monotonic() - self._t0:.3f}"]
        with self._verrou:
            f = self._fichiers.get(nom)
            if f is None or f.closed:
                return
            self._ecrivains[nom].writerow(t + ["" if v is None else v for v in valeurs])
            f.flush()
            self.compteurs[nom] += 1

    # ---------- ce que la station appelle ----------

    def image(self, cible, mode, pose_ms, gain, filtre, focuser, nettete, etoiles=None, fwhm_px=None,
              echelle=None, hfr_px=None, allongement=None) -> None:
        fwhm_as = fwhm_px * echelle if (fwhm_px is not None and echelle) else None
        self._ligne("images", [cible, mode, pose_ms, gain, filtre, focuser, _r(nettete), etoiles, _r(fwhm_px),
                               _r(fwhm_as), _r(hfr_px), _r(allongement)])

    def guidage(self, source, dx_px, dy_px, err_ra, err_dec, impulsion=None, loi=None) -> None:
        imp = impulsion or (None, None)
        loi = loi or (None, None)
        self._ligne("guidage", [source, _r(dx_px), _r(dy_px), _r(err_ra), _r(err_dec),
                                _r(imp[0]), _r(imp[1]), _r(loi[0], 5), _r(loi[1], 5)])

    def debut_autofocus(self, methode: str, filtre: str = "") -> int:
        self.balayage += 1
        self._af = (methode, filtre)
        self.evenement("autofocus", f"début, méthode {methode}")
        return self.balayage

    def point_autofocus(self, position, mesure) -> None:
        methode, filtre = getattr(self, "_af", ("", ""))
        self._ligne("autofocus", [self.balayage, methode, filtre, position, _r(mesure, 5), ""])

    def fin_autofocus(self, meilleur, detail: str = "") -> None:
        methode, filtre = getattr(self, "_af", ("", ""))
        self._ligne("autofocus", [self.balayage, methode, filtre, meilleur, "", detail or "meilleure position"])
        self.evenement("autofocus", f"fin : {meilleur} {detail}".strip())

    def evenement(self, type_: str, detail: str = "") -> None:
        self._ligne("evenements", [type_, detail])

    def changement_filtre(self, ancien: str, nouveau: str, offset_pas: int = 0, position_focuser: int = None) -> None:
        pos_txt = f" · focuser {position_focuser}" if position_focuser is not None else ""
        prefix = f"{ancien} -> " if ancien else ""
        self.evenement("filtre", f"{prefix}{nouveau} ({int(offset_pas):+d} pas{pos_txt})")

    def decalage_appris(self, filtre: str, offset_pas: int, position_focuser: int) -> None:
        self.evenement("offset_filtre", f"{filtre} : {int(offset_pas):+d} pas (focuser {int(position_focuser)})")

    def capture_sequence(
        self,
        cible: str,
        filtre: str,
        mode: str,
        poses: int,
        pose_ms: float,
        gain: int,
        focuser: int = None,
        offset_pas: int = 0,
        seeing: str = "",
        fichier: str = "",
    ) -> None:
        self._ligne("sequences", [cible, filtre, mode, int(poses), _r(pose_ms, 2), int(gain),
                                  focuser, int(offset_pas), seeing, fichier])
        self.evenement("capture", f"{cible} [{filtre}] {mode.upper()} {poses}x ({fichier})")

    def demarrer_moteurs(self, monture, focuser, freq_hz: float = 5.0, passif: bool = False) -> None:
        """Télémétrie des moteurs (positions, vitesses, latences) dans le même dossier.

        Si `passif=True`, aucun fil d'interrogation concurrent n'est lancé : les mesures
        sont fournies par `enregistrer_telemetrie_moteurs` (depuis `InterrogateurMateriel`).
        """
        if self.moteurs is None:
            self.moteurs = EnregistreurSession(self.dossier)
            self.moteurs.definir_phase("nuit")
        if not passif:
            self.moteurs.demarrer_echantillonnage(monture, focuser, freq_hz)

    def enregistrer_telemetrie_moteurs(self, tm: dict | None = None, tf: dict | None = None) -> None:
        if self.moteurs is not None:
            self.moteurs.enregistrer_mesure(tm=tm, tf=tf)

    def arreter_moteurs(self) -> None:
        if self.moteurs is not None:
            self.moteurs.arreter_echantillonnage()

    def fermer(self) -> None:
        self.arreter_moteurs()
        if self.moteurs is not None:
            self.moteurs.fermer()
        self.completer_session(fin_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               lignes={k: v for k, v in self.compteurs.items()})
        with self._verrou:
            for f in self._fichiers.values():
                f.close()


def _r(v, n: int = 4):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return v
    return None if v != v else round(v, n)
