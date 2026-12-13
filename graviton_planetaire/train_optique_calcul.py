"""Calculateur paraxial de tirage optique, échantillonnage et vignettage du train arrière Mak 150.

Permet de vérifier quantitativement l'ordre des éléments du train optique :
  Mak 150/1800 -> Roue focale (21,6 mm) -> ADC Omegon (~32 mm [TBD]) -> Roue 2" (~24 mm) -> ASI585MC
et de contrôler :
- Le tirage mécanique total (mm),
- La focale effective, l'échantillonnage (`arcsec/px`) et le champ (`arcmin`) en Natif / Barlow / Réducteur,
- Le diamètre de champ de pleine lumière (`D_100`, mm) au capteur pour chaque diaphragme (`2"`, `1,25"`, `T2`, `ADC`)
  comparé à la diagonale de l'ASI585MC (`12,77 mm`),
- Le déplacement paraxial de foyer entre Barlow et Réducteur (en mm ; conversion mm/pas focuser `[TBD]`).

Toute sortie est explicitement balisée `origine="calcul_paraxial"`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Sequence

from .roue_focale import calculer_facteur_paraxial


# Specs vérifiées ZWO ASI585MC (Sony IMX585 : 3840 × 2160, 2,9 µm)
ASI585_LARGEUR_PX = 3840
ASI585_HAUTEUR_PX = 2160
ASI585_PIXEL_UM = 2.9
ASI585_LARGEUR_MM = ASI585_LARGEUR_PX * ASI585_PIXEL_UM / 1000.0   # 11.136 mm
ASI585_HAUTEUR_MM = ASI585_HAUTEUR_PX * ASI585_PIXEL_UM / 1000.0   # 6.264 mm
ASI585_DIAGONALE_MM = math.hypot(ASI585_LARGEUR_MM, ASI585_HAUTEUR_MM)  # 12.777 mm


@dataclass
class ElementTrainOptique:
    nom: str
    epaisseur_mm: float          # chemin optique mécanique consommé (mm)
    ouverture_libre_mm: float    # diamètre utile minimal de passage du faisceau (mm)
    est_tbd: bool = False        # True si la cote reste à mesurer au pied à coulisse


@dataclass
class BilanDiaphragme:
    nom: str
    distance_capteur_mm: float
    ouverture_libre_mm: float
    champ_pleine_lumiere_mm: float
    vignettage_coin_capteur: bool


@dataclass
class BilanConfigurationFocale:
    nom: str
    facteur_k: float
    focale_effective_mm: float
    rapport_fd: float
    echelle_arcsec_px: float
    champ_largeur_arcmin: float
    champ_hauteur_arcmin: float
    decalage_foyer_mm: float


@dataclass
class RapportTrainOptique:
    origine: str
    tirage_total_mm: float
    diagonale_capteur_mm: float
    configurations: list[BilanConfigurationFocale]
    diaphragmes_natif: list[BilanDiaphragme]
    vignettage_detecte_natif: bool
    ecart_foyer_barlow_reducteur_mm: float

    def en_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


def train_optique_mak150_defaut() -> list[ElementTrainOptique]:
    """Empilement par défaut du capteur vers le télescope."""
    return [
        ElementTrainOptique("Tirage interne ASI585MC (sans bague)", epaisseur_mm=12.5, ouverture_libre_mm=38.0, est_tbd=False),
        ElementTrainOptique("Roue a filtres 2p (M48, filtre 2p)", epaisseur_mm=24.0, ouverture_libre_mm=44.0, est_tbd=True),
        ElementTrainOptique("ADC Omegon (ouverture prismes)", epaisseur_mm=32.0, ouverture_libre_mm=28.0, est_tbd=True),
        ElementTrainOptique("Roue focale 4 pos (T2)", epaisseur_mm=21.6, ouverture_libre_mm=38.0, est_tbd=True),
    ]


def calculer_champ_pleine_lumiere_mm(
    ouverture_libre_mm: float,
    distance_capteur_mm: float,
    rapport_fd_effectif: float,
) -> float:
    """Diamètre de champ de pleine lumière (100 % illuminé) au plan capteur pour un faisceau f/N.

    En optique géométrique, le faisceau d'un point situé à distance `d` devant le foyer a un
    diamètre `d / N` ; la zone pleinement illuminée vaut donc `D_100 = D_libre - d / N`.
    """
    return float(ouverture_libre_mm) - float(distance_capteur_mm) / max(1e-6, float(rapport_fd_effectif))


def analyser_train_optique_mak150(
    elements_depuis_capteur: Sequence[ElementTrainOptique] | None = None,
    *,
    diametre_mm: float = 150.0,
    focale_native_mm: float = 1800.0,
    distance_roue_focale_capteur_mm: float | None = None,
    focale_barlow_mm: float = -80.0,     # [TBD] lentille Barlow dévissée
    focale_reducteur_mm: float = 180.0,  # [TBD] lentille réducteur 0,5×
) -> RapportTrainOptique:
    """Analyse complète du tirage, des focales paraxiales et du vignettage au plan ASI585MC."""
    elems = list(elements_depuis_capteur) if elements_depuis_capteur is not None else train_optique_mak150_defaut()
    if not elems:
        raise ValueError("La liste d'éléments du train optique ne peut pas être vide")

    tirage_total = sum(e.epaisseur_mm for e in elems)
    fd_natif = float(focale_native_mm) / float(diametre_mm)

    # Distance de la lentille de la roue focale au capteur (milieu du dernier élément si non fournie)
    if distance_roue_focale_capteur_mm is None:
        d_lentille = tirage_total - 0.5 * elems[-1].epaisseur_mm
    else:
        d_lentille = float(distance_roue_focale_capteur_mm)

    def _bilan(nom: str, k: float, df_mm: float) -> BilanConfigurationFocale:
        f_eff = float(focale_native_mm) * k
        ech = 206.264806 * ASI585_PIXEL_UM / f_eff
        return BilanConfigurationFocale(
            nom=nom,
            facteur_k=round(k, 4),
            focale_effective_mm=round(f_eff, 1),
            rapport_fd=round(f_eff / float(diametre_mm), 2),
            echelle_arcsec_px=round(ech, 4),
            champ_largeur_arcmin=round((ech * ASI585_LARGEUR_PX) / 60.0, 2),
            champ_hauteur_arcmin=round((ech * ASI585_HAUTEUR_PX) / 60.0, 2),
            decalage_foyer_mm=round(df_mm, 2),
        )

    k_bar, df_bar = calculer_facteur_paraxial(d_lentille, focale_barlow_mm)
    k_red, df_red = calculer_facteur_paraxial(d_lentille, focale_reducteur_mm)

    configs = [
        _bilan("Natif", 1.0, 0.0),
        _bilan("Barlow", k_bar, +df_bar),
        _bilan("Reducteur", k_red, -df_red),
    ]

    # Contrôle de vignettage de chaque élément à sa distance réelle du capteur (en natif f/12)
    diaphragmes: list[BilanDiaphragme] = []
    dist_cum = 0.0
    for e in elems:
        dist_entree = dist_cum + e.epaisseur_mm
        d100 = calculer_champ_pleine_lumiere_mm(e.ouverture_libre_mm, dist_entree, fd_natif)
        diaphragmes.append(
            BilanDiaphragme(
                nom=e.nom,
                distance_capteur_mm=round(dist_entree, 2),
                ouverture_libre_mm=round(e.ouverture_libre_mm, 2),
                champ_pleine_lumiere_mm=round(d100, 2),
                vignettage_coin_capteur=(d100 < ASI585_DIAGONALE_MM),
            )
        )
        dist_cum = dist_entree

    return RapportTrainOptique(
        origine="calcul_paraxial",
        tirage_total_mm=round(tirage_total, 2),
        diagonale_capteur_mm=round(ASI585_DIAGONALE_MM, 2),
        configurations=configs,
        diaphragmes_natif=diaphragmes,
        vignettage_detecte_natif=any(d.vignettage_coin_capteur for d in diaphragmes),
        ecart_foyer_barlow_reducteur_mm=round(df_bar + df_red, 2),
    )
