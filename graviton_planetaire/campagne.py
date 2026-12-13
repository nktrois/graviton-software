"""Suivi des campagnes de mesure Graviton Lab : manifeste par dossier, inventaire des données pour
les articles, et rejeu des mesures enregistrées avec les différentes versions de l'algorithme."""

import csv
import datetime
import json
import math
import os
from dataclasses import asdict, is_dataclass

import numpy as np

# Ce que chaque article demande, et sur quel matériel la mesure doit avoir été faite.
BESOINS = [
    {"cle": "focuser", "article": "Matériel", "titre": "Focuser : jeu, répétabilité, autofocus", "materiel": ("focuser",)},
    {"cle": "cinematique", "article": "Matériel", "titre": "Monture : bus série, paliers :Tc#, jeu", "materiel": ("monture",)},
    {"cle": "pec", "article": "Méthode", "titre": "Suivi prédictif : 2 tours sans / apprentissage / 2 tours avec",
     "materiel": ("monture", "camera"), "protocole_article": True},
    {"cle": "multibandes", "article": "Méthode", "titre": "Imagerie UV/IR-Cut + IR685 + CH4", "materiel": ("camera",)},
]


def _nom_classe(objet) -> str:
    if objet is None:
        return ""
    return type(getattr(objet, "_cible", objet)).__name__


def materiel_reel(monture=None, focuser=None, camera=None) -> dict:
    """Vrai pour chaque périphérique réellement branché (et non simulé)."""
    return {
        "monture": monture is not None and "Simul" not in _nom_classe(monture),
        "focuser": focuser is not None and "Simul" not in _nom_classe(focuser),
        "camera": camera is not None and "Simul" not in _nom_classe(camera),
    }


def ecrire_manifeste(dossier: str, parties: list, cfg, materiel: dict, fichiers: list, resume: dict = None) -> str:
    data = {
        "graviton_lab": 2,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "parties": list(parties),
        "materiel_reel": materiel,
        "type": "materiel" if any(materiel.values()) else "simulation",
        "config": asdict(cfg) if is_dataclass(cfg) else dict(cfg or {}),
        "fichiers": sorted({os.path.basename(f) for f in fichiers if f}),
        "resume": resume or {},
    }
    chemin = os.path.join(dossier, "manifest.json")
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    return chemin


def inventaire(dossier_captures: str = "captures") -> list[dict]:
    """Pour chaque besoin des articles : « matériel » (mesuré sur le vrai matériel), « simulation »
    (seulement en simulation) ou « manquant », avec le dossier le plus récent."""
    manifestes = []
    if os.path.isdir(dossier_captures):
        for nom in sorted(os.listdir(dossier_captures)):
            chemin = os.path.join(dossier_captures, nom, "manifest.json")
            if os.path.isfile(chemin):
                try:
                    with open(chemin, "r", encoding="utf-8") as f:
                        m = json.load(f)
                    m["_dossier"] = os.path.join(dossier_captures, nom)
                    manifestes.append(m)
                except (OSError, ValueError):
                    continue
    lignes = []
    for b in BESOINS:
        statut, dossier = "manquant", ""
        for m in manifestes:
            if b["cle"] not in m.get("parties", []):
                continue
            reel = all(m.get("materiel_reel", {}).get(x) for x in b["materiel"])
            if reel and b.get("protocole_article") and not m.get("config", {}).get("protocole_article"):
                reel = False
            if reel:
                statut, dossier = "materiel", m["_dossier"]
            elif statut != "materiel":
                statut, dossier = "simulation", m["_dossier"]
        lignes.append(dict(b, statut=statut, dossier=dossier))
    return lignes


def lire_mesures(chemin_csv: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    meta = {}
    t, ra, dec = [], [], []
    with open(chemin_csv, "r", encoding="utf-8") as f:
        for ligne in f:
            if ligne.startswith("#"):
                for morceau in ligne[1:].split():
                    if "=" in morceau:
                        k, v = morceau.split("=", 1)
                        meta[k] = float(v)
                continue
            if ligne.startswith("t_s"):
                continue
            parties = ligne.strip().split(",")
            if len(parties) == 3:
                t.append(float(parties[0])); ra.append(float(parties[1])); dec.append(float(parties[2]))
    return np.asarray(t), np.asarray(ra), np.asarray(dec), meta


def rejouer_mesures(chemin_csv: str, part_apprentissage: float = 0.6) -> dict:
    """Apprend chaque version sur le début des mesures et prédit la suite (prédiction en boucle
    ouverte de l'erreur mesurée). C'est la comparaison possible sans retourner sous le ciel."""
    from graviton_planetaire.monture import CYCLES_ELEC_NEMA17, PERIODE_VIS_EQ5_S, Autoguideur
    from graviton_planetaire.pec_simulation import ajuster_version_17_11

    t, ra, dec, meta = lire_mesures(chemin_csv)
    if len(t) < 60:
        raise ValueError("trop peu de mesures pour rejouer")
    periode = float(meta.get("periode_vis_s", PERIODE_VIS_EQ5_S))
    simu = bool(meta.get("simulation", 0))
    n_app = int(len(t) * part_apprentissage)
    ta, tt = t[:n_app], t[n_app:]

    def residu(g, y_test, axe):
        pos = g._fn_position_loi(g.loi_suivi[f"coeffs_{axe}"], g._nn.get(axe),
                                 2 * math.pi / periode, float(g.loi_suivi.get(f"gain_nn_{axe}", 1.0)))(tt)
        r = y_test - pos
        r = r - np.polyval(np.polyfit(tt, r, 0), tt)
        return float(np.sqrt(np.mean(r * r)))

    sortie = {"fichier": os.path.basename(chemin_csv), "periode_vis_s": periode, "simulation": simu,
              "duree_s": float(t[-1]), "tours_appris": float(ta[-1] / periode), "versions": {}}
    sans = ra[n_app:] - ra[n_app:].mean()
    sortie["versions"]["sans compensation"] = {"rms_ad": float(np.sqrt(np.mean(sans ** 2)))}
    g1 = Autoguideur()
    ajuster_version_17_11(g1, ta, ra[:n_app], dec[:n_app])
    g1.loi_suivi["periode_vis_s"] = 600.0
    sortie["versions"]["version du 17/11"] = {"rms_ad": residu(g1, ra[n_app:], "ra"), "rms_dec": residu(g1, dec[n_app:], "dec")}
    g2 = Autoguideur()
    info = g2.apprendre_depuis_mesures(0.0, ta, ra[:n_app], dec[:n_app], periode, True,
                                       None if simu else CYCLES_ELEC_NEMA17, 1.0)
    sortie["versions"]["nouvelle loi"] = {"rms_ad": residu(g2, ra[n_app:], "ra"), "rms_dec": residu(g2, dec[n_app:], "dec"),
                                          "modele": info["modele"]}
    return sortie


def rapport_rejeu(res: dict) -> str:
    lignes = [f"# Rejeu de {res['fichier']}", "",
              f"- {'SIMULATION' if res['simulation'] else 'MESURES MATÉRIEL RÉEL'} · {res['duree_s'] / 60:.1f} min enregistrées · "
              f"{res['tours_appris']:.2f} tour(s) de vis pour l'apprentissage", "",
              "| Version | RMS AD prédit (\") | RMS Déc (\") |", "|---|---|---|"]
    for nom, v in res["versions"].items():
        lignes.append(f"| {nom} | {v['rms_ad']:.2f} | {v.get('rms_dec', float('nan')):.2f} |")
    lignes += ["", "Prédiction en boucle ouverte de l'erreur mesurée (sans le bruit retiré) : à confirmer en suivi réel."]
    return "\n".join(lignes)
