"""Évaluateur déterministe de qualité de pose en temps réel (HFR, élongation, nuages).

Conçu pour l'ASI585MC (Phase 1 rejet automatique de poses + Phase 3 étiquetage de jeu de données) :
- Zéro dépendance hors `numpy` : calcul rapide sur l'image brute 2D ou RGB,
- Mesure robuste du fond de ciel (`médiane`) et du bruit (`MAD * 1,4826`),
- Détection d'étoiles non saturées par suppression des non-maxima locaux,
- Calcul par étoile du **HFR** (rayon de demi-flux), du flux intégré et de l'**ellipticité**
  `e = 1 - sqrt(lambda_min / lambda_max)` (détecte immédiatement rafales de vent ou pic d'erreur
  de suivi),
- Décision déterministe : `ACCEPTER`, `REJETER_NUAGES`, `REJETER_VENT_SUIVI`, `REJETER_DEFOCALISE`
  (avec drapeau `refocus_requis = True`),
- Toute exécution sur champ synthétique est balisée `origine = "simulation"`.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SeuilsQualitePose:
    min_etoiles: int = 3
    max_ellipticite: float = 0.35          # au-delà -> vent ou erreur de suivi
    facteur_defocus_hfr: float = 1.35      # HFR > 1,35 × HFR_ref -> demande refocus
    hfr_max_absolu_px: float = 8.0         # garde-fou si aucune référence n'est encore fixée
    facteur_nuages_flux: float = 0.45      # chute de flux > 55 % -> passage nuageux
    seuil_detection_sigma: float = 6.0
    niveau_saturation: float = 64000.0


@dataclass(frozen=True)
class MesureQualitePose:
    origine: str                           # "simulation" ou "observation"
    verdict: str                           # "ACCEPTER", "REJETER_NUAGES", "REJETER_VENT_SUIVI", "REJETER_DEFOCALISE"
    refocus_requis: bool
    nb_etoiles: int
    fond_median: float
    bruit_mad: float
    hfr_median_px: float | None
    ellipticite_mediane: float | None
    flux_median: float | None
    raison: str

    def vers_dict(self) -> dict:
        return asdict(self)


def _vers_gris(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 3:
        return arr.mean(axis=2)
    if arr.ndim != 2:
        raise ValueError(f"Image attendue 2D ou RGB, reçu shape={arr.shape}")
    return arr


def _detecter_pics_etoiles(
    img_nette: np.ndarray,
    seuil_haut: float,
    niveau_saturation: float,
    rayon: int = 7,
    max_etoiles: int = 40,
) -> list[tuple[int, int]]:
    """Détecte les pics locaux isolés non saturés (suppression non-maxima dans un voisinage `rayon`)."""
    h, w = img_nette.shape
    marge = rayon + 2
    if h <= 2 * marge or w <= 2 * marge:
        return []

    interieur = img_nette[marge : h - marge, marge : w - marge]
    ys, xs = np.where((interieur >= seuil_haut) & (interieur < niveau_saturation))
    if ys.size == 0:
        return []
    ys = ys + marge
    xs = xs + marge
    vals = img_nette[ys, xs]
    ordre = np.argsort(vals)[::-1]

    selection: list[tuple[int, int]] = []
    r2_min = (2 * rayon) ** 2
    for idx in ordre:
        y, x = int(ys[idx]), int(xs[idx])
        if any((y - sy) ** 2 + (x - sx) ** 2 < r2_min for sy, sx in selection):
            continue
        # Vérifie qu'il s'agit bien d'un maximum local dans la vignette
        patch = img_nette[y - rayon : y + rayon + 1, x - rayon : x + rayon + 1]
        if float(img_nette[y, x]) < float(np.max(patch)):
            continue
        if float(np.max(patch)) >= niveau_saturation:
            continue
        selection.append((y, x))
        if len(selection) >= max_etoiles:
            break
    return selection


def evaluer_pose_etoiles(
    image: np.ndarray,
    *,
    origine: str = "simulation",
    hfr_ref_px: float | None = None,
    flux_ref: float | None = None,
    seuils: SeuilsQualitePose | None = None,
) -> MesureQualitePose:
    """Évalue une pose stellaire et renvoie un verdict déterministe (`ACCEPTER` ou `REJETER_*`)."""
    if origine not in ("simulation", "observation"):
        raise ValueError(f"Origine invalide : {origine!r}")
    s = seuils if seuils is not None else SeuilsQualitePose()
    gris = _vers_gris(image)

    fond = float(np.median(gris))
    mad = float(np.median(np.abs(gris - fond)))
    sigma_bruit = max(1e-3, 1.4826 * mad)
    nette = gris - fond
    seuil_det = max(s.seuil_detection_sigma * sigma_bruit, 15.0)

    rayon = 7
    pics = _detecter_pics_etoiles(nette, seuil_det, s.niveau_saturation - fond, rayon=rayon)

    hfrs: list[float] = []
    ellips: list[float] = []
    fluxes: list[float] = []

    yy_loc, xx_loc = np.mgrid[-rayon : rayon + 1, -rayon : rayon + 1].astype(np.float64)
    for py, px in pics:
        patch = np.clip(nette[py - rayon : py + rayon + 1, px - rayon : px + rayon + 1], 0.0, None)
        # Seuil local à 2 sigma pour limiter le bruit de bord dans les moments d'ordre 2
        poids = np.where(patch > 2.0 * sigma_bruit, patch, 0.0)
        flux = float(np.sum(poids))
        if flux <= 0.0:
            continue
        cx = float(np.sum(poids * xx_loc) / flux)
        cy = float(np.sum(poids * yy_loc) / flux)
        dx = xx_loc - cx
        dy = yy_loc - cy
        rr = np.hypot(dx, dy)

        hfr = float(np.sum(poids * rr) / flux)
        ixx = float(np.sum(poids * dx * dx) / flux)
        iyy = float(np.sum(poids * dy * dy) / flux)
        ixy = float(np.sum(poids * dx * dy) / flux)

        tr = ixx + iyy
        disc = math.sqrt(max(0.0, (ixx - iyy) ** 2 + 4.0 * ixy * ixy))
        lam_max = max(1e-6, 0.5 * (tr + disc))
        lam_min = max(0.0, 0.5 * (tr - disc))
        ellip = 1.0 - math.sqrt(lam_min / lam_max)

        hfrs.append(hfr)
        ellips.append(ellip)
        fluxes.append(flux)

    nb = len(hfrs)
    if nb < s.min_etoiles:
        return MesureQualitePose(
            origine=origine,
            verdict="REJETER_NUAGES",
            refocus_requis=False,
            nb_etoiles=nb,
            fond_median=round(fond, 2),
            bruit_mad=round(sigma_bruit, 3),
            hfr_median_px=round(float(np.median(hfrs)), 3) if nb else None,
            ellipticite_mediane=round(float(np.median(ellips)), 3) if nb else None,
            flux_median=round(float(np.median(fluxes)), 1) if nb else None,
            raison=f"Trop peu d'étoiles détectées ({nb} < {s.min_etoiles} : nuages ou obturation)",
        )

    hfr_med = float(np.median(hfrs))
    ell_med = float(np.median(ellips))
    flux_med = float(np.median(fluxes))

    if flux_ref is not None and flux_med < s.facteur_nuages_flux * float(flux_ref):
        return MesureQualitePose(
            origine=origine,
            verdict="REJETER_NUAGES",
            refocus_requis=False,
            nb_etoiles=nb,
            fond_median=round(fond, 2),
            bruit_mad=round(sigma_bruit, 3),
            hfr_median_px=round(hfr_med, 3),
            ellipticite_mediane=round(ell_med, 3),
            flux_median=round(flux_med, 1),
            raison=f"Chute de transparence détectée (flux {flux_med:.0f} < {s.facteur_nuages_flux * flux_ref:.0f})",
        )

    if ell_med > s.max_ellipticite:
        return MesureQualitePose(
            origine=origine,
            verdict="REJETER_VENT_SUIVI",
            refocus_requis=False,
            nb_etoiles=nb,
            fond_median=round(fond, 2),
            bruit_mad=round(sigma_bruit, 3),
            hfr_median_px=round(hfr_med, 3),
            ellipticite_mediane=round(ell_med, 3),
            flux_median=round(flux_med, 1),
            raison=f"Étoiles allongées (ellipticité {ell_med:.2f} > {s.max_ellipticite:.2f} : vent ou pic de suivi)",
        )

    seuil_hfr = min(s.hfr_max_absolu_px, float(hfr_ref_px) * s.facteur_defocus_hfr) if hfr_ref_px else s.hfr_max_absolu_px
    if hfr_med > seuil_hfr:
        return MesureQualitePose(
            origine=origine,
            verdict="REJETER_DEFOCALISE",
            refocus_requis=True,
            nb_etoiles=nb,
            fond_median=round(fond, 2),
            bruit_mad=round(sigma_bruit, 3),
            hfr_median_px=round(hfr_med, 3),
            ellipticite_mediane=round(ell_med, 3),
            flux_median=round(flux_med, 1),
            raison=f"Dérive de mise au point (HFR {hfr_med:.2f} px > {seuil_hfr:.2f} px : refocus requis)",
        )

    return MesureQualitePose(
        origine=origine,
        verdict="ACCEPTER",
        refocus_requis=False,
        nb_etoiles=nb,
        fond_median=round(fond, 2),
        bruit_mad=round(sigma_bruit, 3),
        hfr_median_px=round(hfr_med, 3),
        ellipticite_mediane=round(ell_med, 3),
        flux_median=round(flux_med, 1),
        raison="Pose conforme (HFR, ellipticité et transparence nominales)",
    )


def generer_champ_etoiles_synthetique(
    *,
    taille: int = 256,
    nb_etoiles: int = 12,
    sigma_x_px: float = 1.6,
    sigma_y_px: float = 1.6,
    facteur_flux: float = 1.0,
    fond_ciel: float = 200.0,
    bruit_sigma: float = 4.0,
    graine: int = 42,
) -> np.ndarray:
    """Génère un champ d'étoiles synthétique contrôlé (tests unitaires simulation uniquement)."""
    rng = np.random.default_rng(int(graine))
    img = np.full((taille, taille), float(fond_ciel), dtype=np.float64)
    yy, xx = np.mgrid[0:taille, 0:taille].astype(np.float64)

    # Place les étoiles sur une grille légèrement jitterée pour garantir leur séparation
    pas = max(28, (taille - 48) // max(1, int(math.ceil(math.sqrt(nb_etoiles)))))
    coords: list[tuple[float, float]] = []
    for gy in range(28, taille - 28, pas):
        for gx in range(28, taille - 28, pas):
            if len(coords) >= nb_etoiles:
                break
            coords.append((gy + float(rng.uniform(-4.0, 4.0)), gx + float(rng.uniform(-4.0, 4.0))))

    for i, (cy, cx) in enumerate(coords):
        amp = (1800.0 + 400.0 * (i % 4)) * float(facteur_flux)
        img += amp * np.exp(-0.5 * (((xx - cx) / float(sigma_x_px)) ** 2 + ((yy - cy) / float(sigma_y_px)) ** 2))

    if bruit_sigma > 0.0:
        img += rng.normal(0.0, float(bruit_sigma), size=img.shape)
    return np.clip(img, 0.0, 65535.0)


def exporter_journal_qualite_csv(mesures: Sequence[MesureQualitePose], chemin_csv: str | Path) -> Path:
    """Exporte le journal qualité pose par pose en CSV (prêt pour Zenodo et entraînement Phase 3)."""
    p = Path(chemin_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    champs = [
        "index_pose", "origine", "verdict", "refocus_requis", "nb_etoiles",
        "fond_median", "bruit_mad", "hfr_median_px", "ellipticite_mediane", "flux_median", "raison",
    ]
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=champs)
        w.writeheader()
        for idx, m in enumerate(mesures):
            row = m.vers_dict()
            row["index_pose"] = idx
            w.writerow(row)
    return p
