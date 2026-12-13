"""Validation multi-trames des brumes/impacts CH4 et export Article 3 (`graviton-methane`).

Complète `analyse_methane.py` pour distinguer une vraie structure atmosphérique jovienne
(Grande Tache Rouge, panache stratosphérique, débris d'impact brillants dans la bande du
méthane à 889 nm) d'un artefact instrumental (rayon cosmique isolé ou pixel chaud fixe) et
produire les exports reproductibles JSON / CSV / LaTeX de l'Article 3 :
- Validation cinématique multi-trames (`Système II = 36,26°/h`) : rejette les faux positifs
  transitoires (`< 3` trames) et les artefacts fixes en coordonnées capteur,
- Ajustement centre-bord `R(mu) = R_0 * mu^k_eff` le long de la traversée du méridien central
  (indicateur physique de l'altitude de la brume stratosphérique),
- Export JSON, CSV et tableau LaTeX (`booktabs`), toujours explicitement balisé `origine`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from .analyse_methane import (
    VITESSE_ROTATION_SYS2_DEG_H,
    ResultatAnalyseMethane,
    ResultatSequenceRotation,
    calculer_rapport_ch4_ir,
    exporter_profil_csv,
    suivre_sequence_rotation_jupiter,
)


@dataclass(frozen=True)
class VerdictCandidatMethane:
    origine: str
    classification: str                   # "structure_planetaire_confirmee", "artefact_capteur_fixe", "transitoire_non_confirme"
    nb_trames_detectees: int
    nb_trames_totales: int
    lat_moyenne_deg: float | None
    ecart_type_lat_deg: float | None
    vitesse_lon_deg_h: float | None
    ecart_sys2_deg_h: float | None
    deplacement_capteur_px: float
    sigma_zonal_median: float
    raison: str

    def vers_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AjustementCentreBordCH4:
    nb_points: int
    r0_meridien: float
    exposant_k_eff: float
    r2_log_mu: float


def classifier_candidat_multi_trames(
    paires_t_ir_ch4: Sequence[tuple[float, np.ndarray, np.ndarray]],
    *,
    origine: str = "simulation",
    lat_cible_deg: float = -22.0,
    tol_lat_deg: float = 8.0,
    seuil_sigma_anomalie: float = 3.5,
    min_trames_confirmation: int = 3,
    tol_vitesse_sys2_deg_h: float = 7.5,
    seuil_artefact_fixe_px: float = 2.5,
) -> VerdictCandidatMethane:
    """Valide une brume/anomalie CH4 par cohérence cinématique sur plusieurs trames consécutives."""
    if origine not in ("simulation", "observation"):
        raise ValueError(f"Origine invalide : {origine!r}")

    detections: list[tuple[float, float, float, float, float, float]] = []
    # (t_h, lat_deg, lon_deg, x_px, y_px, sigma_zonal)
    for t_h, img_ir, img_ch4 in paires_t_ir_ch4:
        res = calculer_rapport_ch4_ir(
            img_ir, img_ch4, origine=origine, seuil_sigma_anomalie=seuil_sigma_anomalie
        )
        cands = [a for a in res.anomalies if abs(a.lat_deg - float(lat_cible_deg)) <= float(tol_lat_deg)]
        if not cands:
            continue
        best = max(cands, key=lambda a: a.sigma_zonal)
        detections.append((float(t_h), best.lat_deg, best.lon_rel_deg, best.x_px, best.y_px, best.sigma_zonal))

    n_det = len(detections)
    n_tot = len(paires_t_ir_ch4)
    if n_det < min_trames_confirmation:
        return VerdictCandidatMethane(
            origine=origine,
            classification="transitoire_non_confirme",
            nb_trames_detectees=n_det,
            nb_trames_totales=n_tot,
            lat_moyenne_deg=round(float(np.mean([d[1] for d in detections])), 2) if n_det else None,
            ecart_type_lat_deg=round(float(np.std([d[1] for d in detections])), 2) if n_det else None,
            vitesse_lon_deg_h=None,
            ecart_sys2_deg_h=None,
            deplacement_capteur_px=0.0,
            sigma_zonal_median=round(float(np.median([d[5] for d in detections])), 2) if n_det else 0.0,
            raison=f"Détecté sur {n_det}/{n_tot} trames (< {min_trames_confirmation} requis : rayon cosmique ou bruit possible)",
        )

    ts = np.array([d[0] for d in detections], dtype=np.float64)
    lats = np.array([d[1] for d in detections], dtype=np.float64)
    lons = np.array([d[2] for d in detections], dtype=np.float64)
    xs = np.array([d[3] for d in detections], dtype=np.float64)
    ys = np.array([d[4] for d in detections], dtype=np.float64)
    sigs = np.array([d[5] for d in detections], dtype=np.float64)

    dep_px = float(math.hypot(float(xs[-1] - xs[0]), float(ys[-1] - ys[0])))
    v_lon = float(np.polyfit(ts, lons, 1)[0]) if float(np.ptp(ts)) > 1e-6 else 0.0
    ecart_sys2 = abs(v_lon - VITESSE_ROTATION_SYS2_DEG_H)
    std_lat = float(np.std(lats))

    if dep_px <= seuil_artefact_fixe_px:
        return VerdictCandidatMethane(
            origine=origine,
            classification="artefact_capteur_fixe",
            nb_trames_detectees=n_det,
            nb_trames_totales=n_tot,
            lat_moyenne_deg=round(float(np.mean(lats)), 2),
            ecart_type_lat_deg=round(std_lat, 2),
            vitesse_lon_deg_h=round(v_lon, 2),
            ecart_sys2_deg_h=round(ecart_sys2, 2),
            deplacement_capteur_px=round(dep_px, 2),
            sigma_zonal_median=round(float(np.median(sigs)), 2),
            raison=f"Position fixe sur capteur (déplacement {dep_px:.2f} px <= {seuil_artefact_fixe_px:.1f} px : pixel chaud ou poussière)",
        )

    if ecart_sys2 <= tol_vitesse_sys2_deg_h and std_lat <= 4.5:
        return VerdictCandidatMethane(
            origine=origine,
            classification="structure_planetaire_confirmee",
            nb_trames_detectees=n_det,
            nb_trames_totales=n_tot,
            lat_moyenne_deg=round(float(np.mean(lats)), 2),
            ecart_type_lat_deg=round(std_lat, 2),
            vitesse_lon_deg_h=round(v_lon, 2),
            ecart_sys2_deg_h=round(ecart_sys2, 2),
            deplacement_capteur_px=round(dep_px, 2),
            sigma_zonal_median=round(float(np.median(sigs)), 2),
            raison=f"Rotation cohérente avec Système II ({v_lon:.1f}°/h vs {VITESSE_ROTATION_SYS2_DEG_H:.1f}°/h) sur {n_det} trames",
        )

    return VerdictCandidatMethane(
        origine=origine,
        classification="transitoire_non_confirme",
        nb_trames_detectees=n_det,
        nb_trames_totales=n_tot,
        lat_moyenne_deg=round(float(np.mean(lats)), 2),
        ecart_type_lat_deg=round(std_lat, 2),
        vitesse_lon_deg_h=round(v_lon, 2),
        ecart_sys2_deg_h=round(ecart_sys2, 2),
        deplacement_capteur_px=round(dep_px, 2),
        sigma_zonal_median=round(float(np.median(sigs)), 2),
        raison=f"Cinématique incohérente avec la rotation jovienne ({v_lon:.1f}°/h, std_lat={std_lat:.1f}°)",
    )


def ajuster_centre_bord_ch4(sequence: ResultatSequenceRotation) -> AjustementCentreBordCH4:
    """Ajuste la loi puissance `R(mu) = R_0 * mu^k_eff` sur la séquence de rotation."""
    pts = [p for p in sequence.points if p.mu > 0.05 and p.ratio_pic > 0.0]
    if len(pts) < 2:
        raise ValueError("Au moins 2 points valides (mu > 0,05) sont requis pour l'ajustement centre-bord")
    x = np.array([math.log(p.mu) for p in pts], dtype=np.float64)
    y = np.array([math.log(p.ratio_pic) for p in pts], dtype=np.float64)
    if float(np.ptp(x)) < 1e-6:
        return AjustementCentreBordCH4(len(pts), round(float(math.exp(np.mean(y))), 4), 0.0, 0.0)
    k_eff, ln_r0 = np.polyfit(x, y, 1)
    y_hat = k_eff * x + ln_r0
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return AjustementCentreBordCH4(
        nb_points=len(pts),
        r0_meridien=round(float(math.exp(ln_r0)), 4),
        exposant_k_eff=round(float(k_eff), 4),
        r2_log_mu=round(r2, 4),
    )


def formater_tableau_latex_article3(
    sequence: ResultatSequenceRotation,
    verdict: VerdictCandidatMethane,
    cb: AjustementCentreBordCH4 | None = None,
) -> str:
    """Génère un tableau LaTeX (`booktabs`) résumant le suivi multi-heures `CH4/IR685` (Article 3)."""
    etiq = "Simulation hors-ligne" if sequence.origine == "simulation" else "Observations Jupiter Mak 150"
    info_cb = f", $k_{{\\mathrm{{eff}}}}={cb.exposant_k_eff:.2f}$" if cb is not None else ""
    lignes = [
        f"% Tableau généré automatiquement par rapport_methane_jupiter.py (origine={sequence.origine})",
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{Suivi photométrique \ch{{CH4}} (889~nm) / IR685 d'une brume jovienne ({etiq}, statut~: \texttt{{{verdict.classification}}}{info_cb}).}}",
        r"\label{tab:suivi_ch4_jupiter}",
        r"\begin{tabular}{rrrrrr}",
        r"\toprule",
        r"$t$ (h) & Latitude ($^\circ$) & Longitude rel. ($^\circ$) & $\mu$ & Rapport pic & Excès zonal ($\sigma$) \\",
        r"\midrule",
    ]
    for p in sequence.points:
        lignes.append(
            f"{p.t_heures:.2f} & {p.lat_deg:.1f} & {p.lon_rel_deg:+.1f} & "
            f"{p.mu:.3f} & {p.ratio_pic:.3f} & {p.sigma_zonal:.1f} \\\\"
        )
    lignes.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lignes)


def generer_rapport_methane_article3(
    paires_t_ir_ch4: Sequence[tuple[float, np.ndarray, np.ndarray]],
    *,
    origine: str = "simulation",
    lat_cible_deg: float = -22.0,
    dossier_sortie: str | Path | None = None,
) -> dict:
    """Pipeline complet Article 3 : suivi rotation, classification cinématique, loi centre-bord et exports."""
    seq = suivre_sequence_rotation_jupiter(paires_t_ir_ch4, origine=origine, lat_cible_deg=lat_cible_deg)
    verdict = classifier_candidat_multi_trames(paires_t_ir_ch4, origine=origine, lat_cible_deg=lat_cible_deg)
    cb = ajuster_centre_bord_ch4(seq) if len(seq.points) >= 2 else None
    latex = formater_tableau_latex_article3(seq, verdict, cb)

    # Profil méridien de la trame la plus proche du méridien central
    idx_ref = len(paires_t_ir_ch4) // 2
    res_ref: ResultatAnalyseMethane = calculer_rapport_ch4_ir(
        paires_t_ir_ch4[idx_ref][1], paires_t_ir_ch4[idx_ref][2], origine=origine
    )
    csv_profil = exporter_profil_csv(res_ref)

    rapport = {
        "origine": origine,
        "verdict_cinematique": verdict.vers_dict(),
        "ajustement_centre_bord": asdict(cb) if cb is not None else None,
        "sequence_rotation": json.loads(seq.en_json()),
        "tableau_latex": latex,
    }

    if dossier_sortie is not None:
        d = Path(dossier_sortie)
        d.mkdir(parents=True, exist_ok=True)
        (d / "rapport_methane_jupiter.json").write_text(
            json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (d / "profil_meridien_ch4.csv").write_text(csv_profil, encoding="utf-8")
        (d / "tableau_suivi_ch4.tex").write_text(latex, encoding="utf-8")

    return rapport
