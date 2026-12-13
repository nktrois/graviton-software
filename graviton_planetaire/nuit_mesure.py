"""Séquence guidée de nuit de mesure complète (4 à 5 h) pour débloquer les articles 1, 2 et 3.

Orchestre en une seule session reproductible, avec reprise sur coupure (`--reprendre`) :
1. `suivi_brut`      : erreur AD/Déc brute en suivi sidéral ouvert (>= 2 tours de vis de 598,4 s) ;
2. `suivi_predictif` : même durée avec suivi prédictif (`:Tc#` + Kalman), puis comparaison via
                       `validation_suivi.comparer_suivi_predictif` / `exporter_validation_suivi` ;
3. `focuser`         : courbes en V aller/retour (jeu mécanique), répétabilité mécanique aller-retour,
                       répétabilité de N autofocus consécutifs sur étoile et décalages filtres via
                       `validation_focuser` (en pas par défaut, ou µm uniquement si `pas_um` calibré) ;
4. `jupiter_ch4`     : boucle Jupiter en filtres `IR685` / `CH4` alternés (changement via roue à filtres
                       ou confirmation manuelle), enregistrée intégralement en `.ser` + CSV + `JournalNuit`.

Tout est journalisé dans des formats stables (JSON v1.0, CSV UTF-8, FITS 16 bits, SER v3, PNG 300 dpi).
En simulation, `origine` vaut strictement `"simulation"` et aucune commande matérielle réelle n'est envoyée.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
import threading
import time
from typing import Callable, Iterable

import numpy as np

from .autofocus import autofocus_etoiles
from .camera import CameraSimulee, generer_catalogue_local
from .capture import EnregistreurSER, LecteurSER, ecrire_fits
from .focuser import FocuserSimule
from .journal_nuit import JournalNuit
from .monture import PERIODE_VIS_EQ5_S, Autoguideur, MontureSimulee
from .nettete import nettete as mesurer_nettete, zone_planete
from .pec_simulation import ScenarioEQ5
from .roue_filtres import RoueFiltresSimulee
from .validation_focuser import (
    exporter_validation_focuser,
    mesurer_decalage_filtres,
    mesurer_hfr_source,
    mesurer_jeu_focuser,
    mesurer_repetabilite_focuser,
)
from .validation_suivi import (
    ARCSEC_TO_URAD,
    _simuler_trajectoire,
    comparer_suivi_predictif,
    exporter_validation_suivi,
    mesurer_derive_images,
)

FORMAT_VERSION_MANIFESTE = "1.0"
PHASES_ORDRE = ("suivi_brut", "suivi_predictif", "focuser", "jupiter_ch4")
PHASES_AVAL = {"suivi_brut": ("suivi_predictif",)}
CLES_CONFIG_IDENTITE = ("focale_mm", "pixel_um", "pas_um", "duree_suivi_s", "simulation_rapide")


@dataclass
class ConfigNuitMesure:
    """Paramètres complets de la nuit de mesure de 4 à 5 h."""

    # Phases 1 & 2 : erreur périodique brute puis suivi prédictif (>= 2 tours de vis = 1196,8 s)
    duree_suivi_s: float = 2.0 * PERIODE_VIS_EQ5_S
    dt_suivi_s: float = 2.0
    pose_suivi_ms: float = 2000.0
    gain_suivi: int = 200
    focale_mm: float = 1800.0
    pixel_um: float = 2.9

    # Phase 3 : courbes en V, répétabilité focuser et répétabilité autofocus étoile
    amplitude_v_pas: int = 960
    pas_v: int = 120
    images_par_pas_v: int = 2
    nb_cycles_repetabilite: int = 10
    recul_repetabilite_pas: int = 400
    nb_autofocus_repetabilite: int = 5
    amplitude_af_pas: int = 960
    pas_af: int = 120
    pose_af_ms: float = 2000.0
    gain_af: int = 150
    jeu_focuser_pas: int = 40
    pas_um: float | None = None
    mesurer_filtres_focuser: bool = False
    filtres_focuser: tuple[str, ...] = ("UV/IR-Cut", "IR685", "CH4")

    # Phase 4 : Jupiter en IR685 / CH4 alternés (16 démarrages espacés de 8 min = 15 intervalles = 2 h 00 + dernière paire)
    filtres_jupiter: tuple[str, ...] = ("IR685", "CH4")
    nb_cycles_jupiter: int = 16
    images_par_ser_jupiter: int = 1500
    intervalle_jupiter_s: float = 480.0
    pose_ir685_ms: float = 10.0
    gain_ir685: int = 300
    pose_ch4_ms: float = 45.0
    gain_ch4: int = 420
    recentrer_planete: bool = True

    # Identité et provenance
    instrument: str = "Mak 150/1800 + EQ5 Graviton + ASI585MC"
    origine: str = "mesure"
    simulation_rapide: bool = False


@dataclass
class ResultatNuitMesure:
    dossier: str
    manifeste_path: str
    origine: str
    phases_executees: list[str] = field(default_factory=list)
    phases_reprises: list[str] = field(default_factory=list)
    suivi: dict = field(default_factory=dict)
    focuser: dict = field(default_factory=dict)
    jupiter: dict = field(default_factory=dict)
    interrompue: bool = False


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ecrire_json(chemin: str, donnees: dict) -> None:
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    tmp = f"{chemin}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(donnees, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, chemin)


def _valeurs_config_compatibles(v_exist, v_nouv) -> bool:
    if v_exist is None or v_nouv is None:
        return v_exist is None and v_nouv is None
    if isinstance(v_exist, bool) or isinstance(v_nouv, bool):
        return bool(v_exist) == bool(v_nouv)
    if isinstance(v_exist, (int, float)) and isinstance(v_nouv, (int, float)):
        return abs(float(v_exist) - float(v_nouv)) <= 1e-9
    return v_exist == v_nouv


def _charger_manifeste(chemin: str, origine: str, cfg: ConfigNuitMesure, *, reprendre: bool = False) -> dict:
    if os.path.isfile(chemin):
        with open(chemin, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("format_version") != FORMAT_VERSION_MANIFESTE:
            if reprendre:
                raise ValueError("Reprise refusée : manifeste existant invalide ou version incompatible.")
        else:
            origine_existante = data.get("origine")
            if not isinstance(origine_existante, str) or not origine_existante.strip():
                raise ValueError("Reprise refusée : origine absente ou vide dans le manifeste existant.")
            if origine_existante != origine:
                raise ValueError(
                    f"Reprise refusée : origine du manifeste ({origine_existante!r}) incompatible avec {origine!r}."
                )
            if reprendre:
                inst_existant = data.get("instrument")
                if not isinstance(inst_existant, str) or not inst_existant.strip() or inst_existant != cfg.instrument:
                    raise ValueError(
                        f"Reprise refusée : instrument du manifeste ({inst_existant!r}) incompatible avec {cfg.instrument!r}."
                    )
                cfg_exist = data.get("config")
                if not isinstance(cfg_exist, dict):
                    raise ValueError("Reprise refusée : section config absente ou invalide dans le manifeste.")
                cfg_nouv = asdict(cfg)
                for cle in CLES_CONFIG_IDENTITE:
                    if cle not in cfg_exist or not _valeurs_config_compatibles(cfg_exist[cle], cfg_nouv[cle]):
                        raise ValueError(
                            f"Reprise refusée : paramètre `{cle}` incompatible ({cfg_exist.get(cle)!r} != {cfg_nouv[cle]!r})."
                        )
            return data
    return {
        "format_version": FORMAT_VERSION_MANIFESTE,
        "origine": origine,
        "instrument": cfg.instrument,
        "debut_utc": _utc_iso(),
        "fin_utc": None,
        "config": asdict(cfg),
        "phases": {ph: {"statut": "en_attente"} for ph in PHASES_ORDRE},
    }


def _csv_valide(chemin: str, colonnes_requises: tuple[str, ...], min_lignes: int = 1) -> bool:
    import csv

    if not chemin or not os.path.isfile(chemin) or os.path.getsize(chemin) <= 0:
        return False
    try:
        with open(chemin, "r", encoding="utf-8") as f:
            lecteur = csv.DictReader(f)
            if not lecteur.fieldnames or not (set(colonnes_requises) <= set(lecteur.fieldnames)):
                return False
            n = 0
            for ligne in lecteur:
                if any((ligne.get(col) or "").strip() == "" for col in colonnes_requises):
                    return False
                n += 1
            return n >= min_lignes
    except Exception:
        return False


def _json_valide(chemin: str, cles_requises: tuple[str, ...] = ()) -> bool:
    if not chemin or not os.path.isfile(chemin) or os.path.getsize(chemin) <= 0:
        return False
    try:
        with open(chemin, "r", encoding="utf-8") as f:
            data = json.load(f)
        return isinstance(data, dict) and all(k in data for k in cles_requises)
    except Exception:
        return False


def _png_valide(chemin: str) -> bool:
    if not chemin or not os.path.isfile(chemin) or os.path.getsize(chemin) <= 8:
        return False
    try:
        with open(chemin, "rb") as f:
            return f.read(8) == b"\x89PNG\r\n\x1a\n"
    except Exception:
        return False


def _ser_valide(chemin: str, nb_min: int = 1) -> bool:
    if not chemin or not os.path.isfile(chemin) or os.path.getsize(chemin) < 178:
        return False
    try:
        with LecteurSER(chemin) as lec:
            return lec.largeur > 0 and lec.hauteur > 0 and len(lec) >= max(1, int(nb_min))
    except Exception:
        return False


def _artefacts_phase_presents(ph: str, etat_ph: dict, dossier_nuit: str, cfg: ConfigNuitMesure | None = None) -> bool:
    r = etat_ph.get("resultat")
    if not isinstance(r, dict) or not r:
        return False
    if ph == "suivi_brut":
        csv_f = r.get("csv_frames") or os.path.join(dossier_nuit, "01_suivi_brut", "suivi_brut_frames.csv")
        return _csv_valide(csv_f, ("t_s", "ra_arcsec", "dec_arcsec"), min_lignes=4)
    if ph == "suivi_predictif":
        d = r.get("dossier") or os.path.join(dossier_nuit, "02_suivi_predictif")
        csv_f = r.get("csv_frames") or os.path.join(d, "suivi_predictif_frames.csv")
        return (
            _csv_valide(csv_f, ("t_s", "ra_arcsec", "dec_arcsec"), min_lignes=4)
            and _csv_valide(os.path.join(d, "suivi_eq5_mesures.csv"), ("regime", "t_s", "ra_arcsec", "dec_arcsec"), min_lignes=4)
            and _csv_valide(os.path.join(d, "suivi_eq5_fft.csv"), ("regime", "methode", "freq_hz"), min_lignes=1)
            and _json_valide(os.path.join(d, "suivi_eq5_resume.json"), ("origine", "reduction_rms_ra_pct"))
            and _png_valide(os.path.join(d, "fig_suivi_eq5.png"))
        )
    if ph == "focuser":
        d = r.get("dossier") or os.path.join(dossier_nuit, "03_focuser")
        af_csv = r.get("autofocus_repetabilite_csv") or os.path.join(d, "autofocus_repetabilite.csv")
        min_af = int(cfg.nb_autofocus_repetabilite) if cfg is not None else 1
        return (
            _csv_valide(af_csv, ("essai", "position_pas"), min_lignes=max(1, min_af))
            and _csv_valide(os.path.join(d, "focuser_validation.csv"), ("section", "etiquette", "position_pas"), min_lignes=1)
            and _json_valide(os.path.join(d, "focuser_resume.json"), ("origine", "unite_focuser"))
            and _png_valide(os.path.join(d, "fig_focuser_caracterisation.png"))
        )
    if ph == "jupiter_ch4":
        d = r.get("dossier") or os.path.join(dossier_nuit, "04_jupiter_ch4")
        alt = r.get("csv_alternance") or os.path.join(d, "jupiter_alternance.csv")
        caps = r.get("captures") or []
        attendus_caps = int(cfg.nb_cycles_jupiter) * len(cfg.filtres_jupiter) if cfg is not None else 1
        nb_im_cfg = int(cfg.images_par_ser_jupiter) if cfg is not None else 1
        if not caps or len(caps) < max(1, attendus_caps):
            return False
        if not _csv_valide(alt, ("cycle", "filtre", "fichier_ser", "nb_images"), min_lignes=max(1, attendus_caps)):
            return False
        return all(
            isinstance(c, dict)
            and _ser_valide(c.get("fichier_ser", ""), nb_min=max(nb_im_cfg, int(c.get("nb_images") or 1)))
            for c in caps
        )
    return True


def _sauver_trajectoire_csv(chemin: str, serie: dict) -> None:
    import csv

    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "ra_arcsec", "dec_arcsec", "ra_urad", "dec_urad"])
        for t, ra, dec, rau, decu in zip(
            serie["t_s"], serie["ra_arcsec"], serie["dec_arcsec"], serie["ra_urad"], serie["dec_urad"]
        ):
            w.writerow([round(float(t), 4), round(float(ra), 4), round(float(dec), 4),
                        round(float(rau), 4), round(float(decu), 4)])


def _charger_trajectoire_csv(chemin: str) -> dict:
    import csv

    ts, ras, decs = [], [], []
    with open(chemin, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ts.append(float(row["t_s"]))
            ras.append(float(row["ra_arcsec"]))
            decs.append(float(row["dec_arcsec"]))
    ra_a = np.asarray(ras, dtype=np.float64)
    dec_a = np.asarray(decs, dtype=np.float64)
    return {
        "t_s": np.asarray(ts, dtype=np.float64),
        "ra_arcsec": ra_a,
        "dec_arcsec": dec_a,
        "ra_urad": ra_a * ARCSEC_TO_URAD,
        "dec_urad": dec_a * ARCSEC_TO_URAD,
    }


def _reconstruire_autoguideur(serie_sans: dict) -> Autoguideur:
    g = Autoguideur()
    g.apprendre_depuis_mesures(
        0.0,
        serie_sans["t_s"],
        serie_sans["ra_arcsec"],
        serie_sans["dec_arcsec"],
        PERIODE_VIS_EQ5_S,
        True,
        50,
        1.0,
    )
    return g


class SequenceNuitMesure:
    """Orchestrateur déterministe de la nuit de mesure complète (réelle ou simulée)."""

    def __init__(
        self,
        monture,
        camera,
        focuser,
        *,
        gest_filtres=None,
        dossier_sortie: str = "captures/nuit_mesure",
        config: ConfigNuitMesure = None,
        confirmer_filtre_fn: Callable[[str], bool] = None,
        scenario_sim: ScenarioEQ5 = None,
        horloge_fn: Callable[[], float] = None,
        attendre_fn: Callable[[float], None] = None,
    ):
        self.monture = monture
        self.camera = camera
        self.focuser = focuser
        self.gest_filtres = gest_filtres
        self.dossier_sortie = dossier_sortie
        self.config = config or ConfigNuitMesure()
        self.confirmer_filtre_fn = confirmer_filtre_fn
        self.scenario_sim = scenario_sim
        self._horloge = horloge_fn or time.monotonic
        self._attendre = attendre_fn or time.sleep

    def _selectionner_filtre(self, nom_filtre: str, journal: JournalNuit) -> int | None:
        if self.gest_filtres is not None:
            roue = getattr(self.gest_filtres, "roue", self.gest_filtres)
            dispo = list(roue.filtres())
            if nom_filtre in dispo:
                if hasattr(self.gest_filtres, "changer"):
                    self.gest_filtres.changer(nom_filtre, focuser=self.focuser)
                else:
                    roue.aller_a(dispo.index(nom_filtre))
                journal.evenement("filtre", f"filtre sélectionné : {nom_filtre}")
                return int(self.focuser.position()) if self.focuser is not None else None
        if self.confirmer_filtre_fn is not None:
            ok = bool(self.confirmer_filtre_fn(nom_filtre))
            if not ok:
                raise RuntimeError(f"Changement manuel vers le filtre {nom_filtre} annulé")
            journal.evenement("filtre", f"filtre manuel confirmé : {nom_filtre}")
        elif hasattr(self.camera, "regler"):
            journal.evenement("filtre", f"consigne filtre sans roue : {nom_filtre}")
        return int(self.focuser.position()) if self.focuser is not None else None

    def _capturer_serie_suivi_reelle(
        self,
        dossier_phase: str,
        prefixe: str,
        guideur: Autoguideur | None,
        stop: threading.Event,
    ) -> dict:
        os.makedirs(dossier_phase, exist_ok=True)
        frames_dir = os.path.join(dossier_phase, "fits")
        os.makedirs(frames_dir, exist_ok=True)
        if hasattr(self.camera, "regler"):
            self.camera.regler(exposition_ms=self.config.pose_suivi_ms, gain=self.config.gain_suivi)
        if hasattr(self.monture, "suivi"):
            self.monture.suivi("sidereal")
        if guideur is not None and hasattr(self.monture, "taux_suivi"):
            guideur.demarrer_adaptation()

        chemins: list[str] = []
        t0 = self._horloge()
        idx = 0
        prochaine = t0
        while not stop.is_set():
            maintenant = self._horloge()
            if idx >= 4 and (maintenant - t0) >= self.config.duree_suivi_s:
                break
            if guideur is not None and hasattr(self.monture, "taux_suivi"):
                vra, vdec = guideur.predire_compensation_a(maintenant - t0)
                self.monture.taux_suivi(vra, vdec)
            img = self.camera.image()
            nom = os.path.join(frames_dir, f"{prefixe}_{idx:04d}.fits")
            ecrire_fits(
                nom,
                img,
                entete={
                    "OBJECT": "EQ5-TRACKING",
                    "EXPTIME": self.config.pose_suivi_ms / 1000.0,
                    "GAIN": self.config.gain_suivi,
                    "FOCPOS": int(self.focuser.position()) if self.focuser is not None else 0,
                    "ORIGINE": self.config.origine,
                },
            )
            chemins.append(nom)
            idx += 1
            prochaine += self.config.dt_suivi_s
            reste = prochaine - self._horloge()
            if reste > 0:
                stop.wait(reste)

        return mesurer_derive_images(
            chemins,
            focale_mm=self.config.focale_mm,
            pixel_um=self.config.pixel_um,
            dt_s=self.config.dt_suivi_s,
        )

    def _executer_suivi_brut(self, dossier_nuit: str, journal: JournalNuit, stop: threading.Event) -> dict:
        dossier = os.path.join(dossier_nuit, "01_suivi_brut")
        os.makedirs(dossier, exist_ok=True)
        journal.evenement("nuit_mesure", "début phase 1 : suivi_brut")

        if self.config.origine == "simulation" and self.config.simulation_rapide:
            sc = self.scenario_sim or ScenarioEQ5(graine=7)
            serie = _simuler_trajectoire(Autoguideur(), sc, 0.0, self.config.duree_suivi_s, self.config.dt_suivi_s, False)
        else:
            serie = self._capturer_serie_suivi_reelle(dossier, "brut", None, stop)

        csv_path = os.path.join(dossier, "suivi_brut_frames.csv")
        _sauver_trajectoire_csv(csv_path, serie)
        for t_val, ra_as, dec_as in zip(serie["t_s"], serie["ra_arcsec"], serie["dec_arcsec"]):
            journal.guidage("suivi_brut", 0.0, 0.0, float(ra_as), float(dec_as))
        journal.evenement("nuit_mesure", f"fin phase 1 : suivi_brut ({len(serie['t_s'])} points)")
        return {"dossier": dossier, "csv_frames": csv_path, "n_echantillons": int(len(serie["t_s"]))}

    def _executer_suivi_predictif(self, dossier_nuit: str, journal: JournalNuit, stop: threading.Event) -> dict:
        dossier_brut_csv = os.path.join(dossier_nuit, "01_suivi_brut", "suivi_brut_frames.csv")
        if not os.path.isfile(dossier_brut_csv):
            raise RuntimeError("Phase `suivi_brut` requise avant `suivi_predictif`.")
        serie_sans = _charger_trajectoire_csv(dossier_brut_csv)
        guideur = _reconstruire_autoguideur(serie_sans)

        dossier = os.path.join(dossier_nuit, "02_suivi_predictif")
        os.makedirs(dossier, exist_ok=True)
        journal.evenement("nuit_mesure", "début phase 2 : suivi_predictif")

        if self.config.origine == "simulation" and self.config.simulation_rapide:
            sc = self.scenario_sim or ScenarioEQ5(graine=7)
            t_dep = float(serie_sans["t_s"][-1]) + self.config.dt_suivi_s
            serie_avec = _simuler_trajectoire(guideur, sc, t_dep, self.config.duree_suivi_s, self.config.dt_suivi_s, True)
        else:
            serie_avec = self._capturer_serie_suivi_reelle(dossier, "pred", guideur, stop)

        csv_pred = os.path.join(dossier, "suivi_predictif_frames.csv")
        _sauver_trajectoire_csv(csv_pred, serie_avec)
        comp = comparer_suivi_predictif(
            serie_sans,
            serie_avec,
            periode_vis_s=PERIODE_VIS_EQ5_S,
            origine=self.config.origine,
        )
        titre = "Simulated EQ5 Night" if self.config.origine == "simulation" else "On-Sky EQ5 Night"
        exp = exporter_validation_suivi(dossier, comp, titre_source=titre, origine=self.config.origine)
        journal.evenement(
            "nuit_mesure",
            f"fin phase 2 : suivi_predictif (réduction RMS RA {comp['reduction_rms_ra_pct']:.1f} %)",
        )
        return {
            "dossier": dossier,
            "csv_frames": csv_pred,
            **exp,
            "reduction_rms_ra_pct": float(comp["reduction_rms_ra_pct"]),
            "facteur_reduction_ra": float(comp["facteur_reduction_ra"]),
        }

    def _executer_focuser(self, dossier_nuit: str, journal: JournalNuit, stop: threading.Event) -> dict:
        import csv

        dossier = os.path.join(dossier_nuit, "03_focuser")
        os.makedirs(dossier, exist_ok=True)
        journal.evenement("nuit_mesure", "début phase 3 : focuser (V, jeu, répétabilité mécanique + autofocus)")

        if hasattr(self.camera, "regler"):
            self.camera.regler(exposition_ms=self.config.pose_af_ms, gain=self.config.gain_af)
        centre = int(self.focuser.position())

        # 1. Courbe en V aller / retour pour mesurer le jeu mécanique réel
        jeu = mesurer_jeu_focuser(
            self.focuser,
            self.camera,
            centre_pas=centre,
            amplitude=self.config.amplitude_v_pas,
            pas=self.config.pas_v,
            images_par_pas=self.config.images_par_pas_v,
            pixel_um=self.config.pixel_um,
            pas_um=self.config.pas_um,
        )

        # 2. Répétabilité mécanique aller-retour
        cible_rep = int(jeu["meilleur_montant_pas"])
        rep = mesurer_repetabilite_focuser(
            self.focuser,
            self.camera,
            cible_pas=cible_rep,
            recul_pas=self.config.recul_repetabilite_pas,
            n_cycles=self.config.nb_cycles_repetabilite,
            pixel_um=self.config.pixel_um,
            pas_um=self.config.pas_um,
        )

        # 3. Répétabilité de N autofocus consécutifs sur étoile
        af_csv = os.path.join(dossier, "autofocus_repetabilite.csv")
        essais_af = []
        with open(af_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["essai", "position_pas", "hfr_px", "hfr_um", "plat", "annule"])
            for k in range(1, int(self.config.nb_autofocus_repetabilite) + 1):
                if stop.is_set():
                    break
                journal.debut_autofocus("etoiles_hfr")
                r = autofocus_etoiles(
                    self.focuser,
                    self.camera,
                    centre=cible_rep,
                    amplitude=self.config.amplitude_af_pas,
                    pas=self.config.pas_af,
                    poses=1,
                    jeu=self.config.jeu_focuser_pas,
                    rappel=lambda _i, _n, p, m, _im: journal.point_autofocus(p, -m if np.isfinite(m) else float("nan")),
                    stop=stop,
                    essais=1,
                    fin=True,
                )
                mes = mesurer_hfr_source(self.camera.image(), pixel_um=self.config.pixel_um)
                journal.fin_autofocus(r.meilleur, f"essai {k}/{self.config.nb_autofocus_repetabilite}")
                item = {
                    "essai": k,
                    "position_pas": int(r.meilleur),
                    "hfr_px": float(mes["hfr_px"]),
                    "hfr_um": float(mes["hfr_um"]),
                    "plat": bool(getattr(r, "plat", False)),
                    "annule": bool(getattr(r, "annule", False)),
                }
                essais_af.append(item)
                w.writerow([k, item["position_pas"], round(item["hfr_px"], 4), round(item["hfr_um"], 4),
                            int(item["plat"]), int(item["annule"])])

        # 4. Décalages par filtre si roue disponible ou demandée
        filtres_res = None
        if self.config.mesurer_filtres_focuser and self.gest_filtres is not None:
            roue = getattr(self.gest_filtres, "roue", self.gest_filtres)
            filtres_res = mesurer_decalage_filtres(
                self.focuser,
                self.camera,
                roue,
                list(self.config.filtres_focuser),
                centre_pas=cible_rep,
                amplitude=self.config.amplitude_v_pas,
                pas=max(80, self.config.pas_v),
                pixel_um=self.config.pixel_um,
                pas_um=self.config.pas_um,
            )

        titre = "Simulated Mak 150 Focuser" if self.config.origine == "simulation" else "Mak 150 Focuser Night"
        exp = exporter_validation_focuser(
            dossier,
            repetabilite=rep,
            jeu=jeu,
            filtres=filtres_res,
            titre_source=titre,
            origine=self.config.origine,
            pas_um=self.config.pas_um,
        )
        pos_val = [e["position_pas"] for e in essais_af if not e["annule"]]
        af_moy = float(np.mean(pos_val)) if pos_val else float("nan")
        af_sig = float(np.std(pos_val, ddof=1)) if len(pos_val) > 1 else 0.0
        journal.evenement(
            "nuit_mesure",
            f"fin phase 3 : jeu={jeu['jeu_pas']} pas, AF={af_moy:.1f}±{af_sig:.1f} pas",
        )
        return {
            "dossier": dossier,
            **exp,
            "autofocus_repetabilite_csv": af_csv,
            "autofocus_essais": essais_af,
            "autofocus_moyenne_pas": af_moy,
            "autofocus_sigma_pas": af_sig,
        }

    def _executer_jupiter_ch4(self, dossier_nuit: str, journal: JournalNuit, stop: threading.Event) -> dict:
        import csv

        dossier = os.path.join(dossier_nuit, "04_jupiter_ch4")
        os.makedirs(dossier, exist_ok=True)
        alt_csv = os.path.join(dossier, "jupiter_alternance.csv")
        journal.evenement("nuit_mesure", "début phase 4 : jupiter_ch4 (IR685 / CH4 alternés)")

        captures = []
        t0_phase = self._horloge()
        with open(alt_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["cycle", "t_utc", "t_rel_s", "filtre", "fichier_ser", "nb_images",
                        "pose_ms", "gain", "focuser_pas", "nettete", "statut"])
            for cycle in range(1, int(self.config.nb_cycles_jupiter) + 1):
                if stop.is_set():
                    break
                t_cible_cycle = t0_phase + (cycle - 1) * float(self.config.intervalle_jupiter_s)
                if not self.config.simulation_rapide and cycle > 1:
                    attente = t_cible_cycle - self._horloge()
                    if attente > 0:
                        stop.wait(attente)
                        if stop.is_set():
                            break

                for flt in self.config.filtres_jupiter:
                    if stop.is_set():
                        break
                    pos_foc = self._selectionner_filtre(flt, journal)
                    est_ch4 = "ch4" in flt.lower()
                    pose_ms = self.config.pose_ch4_ms if est_ch4 else self.config.pose_ir685_ms
                    gain = self.config.gain_ch4 if est_ch4 else self.config.gain_ir685
                    if hasattr(self.camera, "regler"):
                        self.camera.regler(exposition_ms=pose_ms, gain=gain)

                    horod = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                    nom_ser = f"jupiter_c{cycle:02d}_{flt}_{horod}.ser"
                    chemin_ser = os.path.join(dossier, nom_ser)
                    im0 = self.camera.image()
                    h, larg = im0.shape[:2]
                    couleur = (im0.ndim == 3)
                    net_somme = 0.0
                    nb = int(self.config.images_par_ser_jupiter)
                    with EnregistreurSER(chemin_ser, larg, h, couleur=couleur) as enr:
                        for idx_im in range(nb):
                            if stop.is_set():
                                break
                            im = im0 if idx_im == 0 else self.camera.image()
                            enr.ajouter(im)
                            net_somme += float(mesurer_nettete(im, zone_planete(im)))
                    net_moy = net_somme / max(1, enr.nb_frames)
                    journal.image("Jupiter", "ser", pose_ms, gain, flt, pos_foc, net_moy)
                    t_rel = self._horloge() - t0_phase
                    statut = "interrompu" if stop.is_set() else "ok"
                    w.writerow([cycle, _utc_iso(), round(t_rel, 3), flt, nom_ser, enr.nb_frames,
                                pose_ms, gain, pos_foc, round(net_moy, 4), statut])
                    f.flush()
                    captures.append({
                        "cycle": cycle,
                        "filtre": flt,
                        "fichier_ser": chemin_ser,
                        "nb_images": int(enr.nb_frames),
                        "nettete": float(net_moy),
                    })

        attendus = int(self.config.nb_cycles_jupiter) * len(self.config.filtres_jupiter)
        interrompue = bool(stop.is_set() or len(captures) < attendus)
        journal.evenement(
            "nuit_mesure",
            f"fin phase 4 : {len(captures)}/{attendus} fichiers SER enregistrés"
            + (" (interrompue)" if interrompue else ""),
        )
        return {
            "dossier": dossier,
            "csv_alternance": alt_csv,
            "nb_captures": len(captures),
            "captures": captures,
            "interrompue": interrompue,
        }

    def executer(
        self,
        *,
        phases: Iterable[str] = PHASES_ORDRE,
        reprendre: bool = False,
        stop: threading.Event = None,
    ) -> ResultatNuitMesure:
        """Exécute les phases demandées en persistant l'état après chacune d'elles."""
        stop = stop or threading.Event()
        phases_liste = [p for p in PHASES_ORDRE if p in tuple(phases)]
        if not phases_liste:
            raise ValueError("Aucune phase valide fournie.")

        os.makedirs(self.dossier_sortie, exist_ok=True)
        manifeste_path = os.path.join(self.dossier_sortie, "manifeste.json")
        manifeste = _charger_manifeste(manifeste_path, self.config.origine, self.config, reprendre=reprendre)
        _ecrire_json(manifeste_path, manifeste)

        journal = JournalNuit(
            os.path.join(self.dossier_sortie, "journal"),
            infos={
                "origine": self.config.origine,
                "instrument": self.config.instrument,
                "campagne": "nuit_mesure",
            },
        )
        res = ResultatNuitMesure(
            dossier=self.dossier_sortie,
            manifeste_path=manifeste_path,
            origine=self.config.origine,
        )

        handlers = {
            "suivi_brut": self._executer_suivi_brut,
            "suivi_predictif": self._executer_suivi_predictif,
            "focuser": self._executer_focuser,
            "jupiter_ch4": self._executer_jupiter_ch4,
        }

        try:
            for ph in phases_liste:
                if stop.is_set():
                    res.interrompue = True
                    break
                etat_ph = manifeste["phases"].get(ph, {})
                if reprendre and etat_ph.get("statut") == "ok":
                    if _artefacts_phase_presents(ph, etat_ph, self.dossier_sortie, self.config):
                        res.phases_reprises.append(ph)
                        journal.evenement("nuit_mesure", f"phase ignorée à la reprise (déjà OK) : {ph}")
                        if ph in ("suivi_brut", "suivi_predictif"):
                            res.suivi = etat_ph.get("resultat", res.suivi)
                        elif ph == "focuser":
                            res.focuser = etat_ph.get("resultat", res.focuser)
                        elif ph == "jupiter_ch4":
                            res.jupiter = etat_ph.get("resultat", res.jupiter)
                        continue
                    journal.evenement("nuit_mesure", f"artefacts absents ou incomplets à la reprise : ré-exécution de {ph}")

                # Toute ré-exécution d'une phase amont invalide ses phases dépendantes en aval
                for aval in PHASES_AVAL.get(ph, ()):
                    if manifeste["phases"].get(aval, {}).get("statut") == "ok":
                        manifeste["phases"][aval] = {
                            "statut": "invalide",
                            "raison": f"phase amont {ph} ré-exécutée",
                            "invalide_utc": _utc_iso(),
                        }
                        journal.evenement("nuit_mesure", f"phase aval invalidée suite à ré-exécution de {ph} : {aval}")

                manifeste["phases"][ph] = {"statut": "en_cours", "debut_utc": _utc_iso()}
                _ecrire_json(manifeste_path, manifeste)
                try:
                    out = handlers[ph](self.dossier_sortie, journal, stop)
                    interrompue_ph = bool(stop.is_set() or (isinstance(out, dict) and out.get("interrompue")))
                    if interrompue_ph:
                        manifeste["phases"][ph] = {
                            "statut": "interrompu",
                            "fin_utc": _utc_iso(),
                            "resultat": out,
                        }
                        _ecrire_json(manifeste_path, manifeste)
                        res.interrompue = True
                        if ph in ("suivi_brut", "suivi_predictif"):
                            res.suivi = out
                        elif ph == "focuser":
                            res.focuser = out
                        elif ph == "jupiter_ch4":
                            res.jupiter = out
                        journal.evenement("nuit_mesure", f"phase interrompue en cours d'exécution : {ph}")
                        break
                    manifeste["phases"][ph] = {
                        "statut": "ok",
                        "fin_utc": _utc_iso(),
                        "resultat": out,
                    }
                    _ecrire_json(manifeste_path, manifeste)
                    res.phases_executees.append(ph)
                    if ph in ("suivi_brut", "suivi_predictif"):
                        res.suivi = out
                    elif ph == "focuser":
                        res.focuser = out
                    elif ph == "jupiter_ch4":
                        res.jupiter = out
                except Exception as exc:
                    manifeste["phases"][ph] = {
                        "statut": "erreur",
                        "fin_utc": _utc_iso(),
                        "erreur": str(exc),
                    }
                    _ecrire_json(manifeste_path, manifeste)
                    journal.evenement("erreur", f"phase {ph} : {exc}")
                    raise
            manifeste["fin_utc"] = _utc_iso()
            _ecrire_json(manifeste_path, manifeste)
        finally:
            journal.fermer()

        return res


def simuler_nuit_mesure(
    dossier_sortie: str,
    *,
    rapide: bool = True,
    phases: Iterable[str] = PHASES_ORDRE,
    reprendre: bool = False,
    confirmer_filtre_fn: Callable[[str], bool] = None,
    pas_um: float | None = None,
) -> ResultatNuitMesure:
    """Exécute la nuit de mesure complète en simulation pure (`origine = 'simulation'`, sans matériel réel)."""
    foc = FocuserSimule(position=21350, vitesse=1e7, jeu=40)
    mnt = MontureSimulee(ra_deg=120.0, dec_deg=22.0, amplitude_ep_arcsec=0.0)
    cat = generer_catalogue_local(120.0, 22.0, rayon_deg=1.0, nb_etoiles=2500, graine=42)
    cam = CameraSimulee(
        foc,
        meilleur=21350,
        seeing=0.65,
        graine=42,
        monture=mnt,
        catalogue_etoiles=cat,
        cible_ra_deg=120.0,
        cible_dec_deg=22.0,
        echelle_arcsec_px=1.6,
        cible="Jupiter",
    )
    roue = None
    if confirmer_filtre_fn is None:
        roue = RoueFiltresSimulee(
            ["UV/IR-Cut", "IR685", "CH4"],
            camera=cam,
            offsets={"UV/IR-Cut": 0, "IR685": 120, "CH4": 180},
        )

    cfg = ConfigNuitMesure(
        origine="simulation",
        simulation_rapide=bool(rapide),
        duree_suivi_s=2.0 * PERIODE_VIS_EQ5_S,
        dt_suivi_s=4.0 if rapide else 2.0,
        nb_cycles_repetabilite=4 if rapide else 10,
        nb_autofocus_repetabilite=3 if rapide else 5,
        nb_cycles_jupiter=3 if rapide else 16,
        images_par_ser_jupiter=6 if rapide else 1500,
        intervalle_jupiter_s=0.0 if rapide else 480.0,
        mesurer_filtres_focuser=(roue is not None),
        pas_um=pas_um,
    )
    seq = SequenceNuitMesure(
        mnt,
        cam,
        foc,
        gest_filtres=roue,
        dossier_sortie=dossier_sortie,
        config=cfg,
        confirmer_filtre_fn=confirmer_filtre_fn,
        scenario_sim=ScenarioEQ5(graine=7),
        attendre_fn=lambda _s: None,
    )
    return seq.executer(phases=phases, reprendre=reprendre)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Nuit de mesure Graviton (suivi EQ5 + focuser + Jupiter IR685/CH4)")
    p.add_argument("--sortie", required=True, help="Dossier de sortie des données de la nuit")
    p.add_argument("--sim", action="store_true", help="Mode simulation complète (aucun matériel réel)")
    p.add_argument("--rapide", action="store_true", help="Accélère les captures en simulation")
    p.add_argument("--phases", default=",".join(PHASES_ORDRE), help="Sous-ensemble de phases séparées par des virgules")
    p.add_argument("--reprendre", action="store_true", help="Reprend une nuit interrompue sans refaire les phases OK")
    p.add_argument("--pas-um", type=float, default=None, help="Calibration mesurée en µm/pas (facultatif)")
    args = p.parse_args(argv)

    phases = tuple(x.strip() for x in args.phases.split(",") if x.strip())
    if not args.sim:
        raise SystemExit("Mode réel à lancer via la station avec appareils connectés (ajouter --sim pour tester).")
    res = simuler_nuit_mesure(
        args.sortie,
        rapide=bool(args.rapide),
        phases=phases,
        reprendre=args.reprendre,
        pas_um=args.pas_um,
    )
    print(json.dumps({
        "dossier": res.dossier,
        "origine": res.origine,
        "phases_executees": res.phases_executees,
        "phases_reprises": res.phases_reprises,
        "reduction_rms_ra_pct": res.suivi.get("reduction_rms_ra_pct"),
        "autofocus_moyenne_pas": res.focuser.get("autofocus_moyenne_pas"),
        "nb_captures_jupiter": res.jupiter.get("nb_captures"),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
