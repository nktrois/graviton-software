"""Analyseur de balayages focuser (jeu d'inversion `JEU`, répétabilité et dérive en pas).

Implémente directement le protocole de banc sur cible de jour / étoile de la Section 3.1
(`tab:bench_tbd` & `tab:sky_tbd`) :
- Ajustement parabolique local autour du pic de netteté pour chaque balayage `aller` (inward)
  et `retour` (outward) avec contrôle qualité `R² >= r2_min`,
- Calcul de l'erreur d'inversion (`JEU = pos_retour - pos_aller`, moyenne `μ ± σ` en pas),
- Répétabilité intra-sens (`σ_aller`, `σ_retour` en pas) et dérive linéaire sur la série,
- Chargement CSV direct (`sweep_id,direction,pos_pas,nettete`) et export JSON balisé `origine`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass
class ResultatBalayage:
    sweep_id: int
    direction: str          # "aller" ou "retour"
    pos_pic_pas: float
    nettete_pic: float
    r2_ajustement: float
    valide: bool


@dataclass
class BilanFocuserBanc:
    origine: str            # "simulation" ou "observation"
    nb_balayages_valides: int
    nb_balayages_rejetes: int
    jeu_moyen_pas: float
    jeu_sigma_pas: float
    repetabilite_aller_sigma_pas: float
    repetabilite_retour_sigma_pas: float
    derive_totale_pas: float
    balayages: list[ResultatBalayage]

    def en_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


def ajuster_pic_nettete(
    positions_pas: Sequence[float],
    nettetes: Sequence[float],
    *,
    sweep_id: int = 0,
    direction: str = "aller",
    fenetre_fraction_pic: float = 0.45,
    r2_min: float = 0.85,
) -> ResultatBalayage:
    """Ajuste une parabole autour du maximum de netteté et retourne la position optimale en pas."""
    x = np.asarray(positions_pas, dtype=np.float64)
    y = np.asarray(nettetes, dtype=np.float64)
    if x.shape != y.shape or x.size < 5:
        raise ValueError("Au moins 5 points (pos_pas, nettete) sont requis par balayage")

    ordre = np.argsort(x)
    x = x[ordre]
    y = y[ordre]

    idx_max = int(np.argmax(y))
    y_max = float(y[idx_max])
    y_min = float(np.min(y))
    if y_max <= y_min:
        return ResultatBalayage(sweep_id, direction, float(x[idx_max]), y_max, 0.0, False)

    # Sélectionne la région sommitale autour du pic (au moins 5 points si possible)
    seuil = y_min + float(fenetre_fraction_pic) * (y_max - y_min)
    sel = y >= seuil
    if int(sel.sum()) < 5:
        i0 = max(0, idx_max - 2)
        i1 = min(x.size, i0 + 5)
        i0 = max(0, i1 - 5)
        xs, ys = x[i0:i1], y[i0:i1]
    else:
        xs, ys = x[sel], y[sel]

    # Centrage en x pour conditionnement numérique optimal
    x_ref = float(np.mean(xs))
    dx = xs - x_ref
    a, b, c = np.polyfit(dx, ys, 2)
    y_pred = a * dx * dx + b * dx + c
    ss_res = float(np.sum((ys - y_pred) ** 2))
    ss_tot = float(np.sum((ys - float(np.mean(ys))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    # Un maximum valide impose concavité négative (a < 0) et sommet dans l'intervalle balayé
    if a >= -1e-12:
        return ResultatBalayage(sweep_id, direction, float(x[idx_max]), y_max, float(r2), False)

    pos_pic = x_ref - b / (2.0 * a)
    dans_bornes = float(xs[0]) <= pos_pic <= float(xs[-1])
    pic_val = float(c - (b * b) / (4.0 * a))
    valide = bool(dans_bornes and r2 >= float(r2_min))
    return ResultatBalayage(
        sweep_id=int(sweep_id),
        direction=direction,
        pos_pic_pas=round(float(pos_pic), 2),
        nettete_pic=round(pic_val, 3),
        r2_ajustement=round(float(r2), 4),
        valide=valide,
    )


def analyser_serie_balayages(
    balayages: Sequence[ResultatBalayage],
    *,
    origine: str = "simulation",
) -> BilanFocuserBanc:
    """Calcule jeu d'inversion (`JEU`), répétabilité intra-sens et dérive à partir des balayages."""
    if origine not in ("simulation", "observation"):
        raise ValueError(f"Origine invalide : {origine!r}")

    valides = [b for b in balayages if b.valide]
    rejetes = len(balayages) - len(valides)

    allers = [b.pos_pic_pas for b in valides if b.direction == "aller"]
    retours = [b.pos_pic_pas for b in valides if b.direction == "retour"]
    if len(allers) < 2 or len(retours) < 2:
        raise ValueError("Au moins 2 balayages valides dans chaque sens ('aller' et 'retour') sont requis")

    n_paires = min(len(allers), len(retours))
    jeux = np.array([abs(retours[i] - allers[i]) for i in range(n_paires)], dtype=np.float64)

    arr_a = np.asarray(allers, dtype=np.float64)
    arr_r = np.asarray(retours, dtype=np.float64)
    # Dérive totale observée sur le sens aller du premier au dernier balayage
    derive = float(arr_a[-1] - arr_a[0])

    return BilanFocuserBanc(
        origine=origine,
        nb_balayages_valides=len(valides),
        nb_balayages_rejetes=rejetes,
        jeu_moyen_pas=round(float(np.mean(jeux)), 2),
        jeu_sigma_pas=round(float(np.std(jeux, ddof=1)), 2) if jeux.size > 1 else 0.0,
        repetabilite_aller_sigma_pas=round(float(np.std(arr_a, ddof=1)), 2),
        repetabilite_retour_sigma_pas=round(float(np.std(arr_r, ddof=1)), 2),
        derive_totale_pas=round(derive, 2),
        balayages=list(balayages),
    )


def charger_et_analyser_csv_focuser(
    chemin_csv: str | Path,
    *,
    origine: str = "observation",
    r2_min: float = 0.85,
) -> BilanFocuserBanc:
    """Charge un CSV `sweep_id,direction,pos_pas,nettete` et calcule le bilan complet."""
    groupes: dict[tuple[int, str], tuple[list[float], list[float]]] = {}
    with open(chemin_csv, "r", encoding="utf-8", newline="") as fh:
        for ligne in csv.reader(fh):
            if not ligne or not ligne[0].strip() or ligne[0].strip().startswith("#"):
                continue
            try:
                sid = int(ligne[0].strip())
                d_raw = ligne[1].strip().lower()
                pos = float(ligne[2].strip())
                net = float(ligne[3].strip())
            except (ValueError, IndexError):
                continue
            direction = "aller" if d_raw in ("aller", "in", "inward", "+") else "retour"
            xs, ys = groupes.setdefault((sid, direction), ([], []))
            xs.append(pos)
            ys.append(net)

    resultats = [
        ajuster_pic_nettete(xs, ys, sweep_id=sid, direction=direction, r2_min=r2_min)
        for (sid, direction), (xs, ys) in sorted(groupes.items())
    ]
    return analyser_serie_balayages(resultats, origine=origine)
