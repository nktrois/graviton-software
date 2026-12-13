"""Prototype d'analyse photométrique CH4 (889 nm) / IR685 pour Jupiter (Article 3 — brume de méthane).

Conçu pour les paires alternées `IR685` (continu proche IR) / `CH4 889 nm` (bande forte d'absorption
du méthane, sonde des brumes de haute altitude : Grande Tache Rouge, capuchons polaires, panaches)
acquises au Maksutov 150/1800 + ASI585MC.

Toute exécution sur images synthétiques est explicitement balisée `origine="simulation"`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from typing import Optional, Sequence

import numpy as np


APLATISSEMENT_JUPITER = 0.06487  # (R_eq - R_pol) / R_eq (référence IAU Jupiter)
VITESSE_ROTATION_SYS2_DEG_H = 360.0 / (9.0 + 55.0 / 60.0 + 40.632 / 3600.0)  # 36.261°/h (Système II)


@dataclass
class DisquePlanetaire:
    cx: float
    cy: float
    r_eq: float
    r_pol: float
    fond_ciel: float
    bruit_fond: float
    snr_pic: float


@dataclass
class BinLatitude:
    lat_deg: float
    ratio_median: float
    dispersion_mad: float
    n_pixels: int


@dataclass
class AnomalieMethane:
    x_px: float
    y_px: float
    lat_deg: float
    lon_rel_deg: float
    ratio_pic: float
    sigma_zonal: float


@dataclass
class ResultatAnalyseMethane:
    origine: str  # "simulation" ou "observation"
    disque: DisquePlanetaire
    decalage_dx_px: float
    decalage_dy_px: float
    ratio_brut_median: float
    profil_meridien: list[BinLatitude]
    anomalies: list[AnomalieMethane] = field(default_factory=list)
    carte_ratio_norm: Optional[np.ndarray] = None
    masque_valide: Optional[np.ndarray] = None


def _en_niveaux_de_gris(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 3:
        return arr.mean(axis=2)
    if arr.ndim != 2:
        raise ValueError(f"Image 2D ou RGB attendue, forme reçue : {arr.shape}")
    return arr


def _estimer_fond(img2d: np.ndarray) -> tuple[float, float]:
    h, w = img2d.shape
    m = max(4, min(h, w) // 8)
    coins = np.concatenate([
        img2d[:m, :m].ravel(),
        img2d[:m, -m:].ravel(),
        img2d[-m:, :m].ravel(),
        img2d[-m:, -m:].ravel(),
    ])
    med = float(np.median(coins))
    mad = float(np.median(np.abs(coins - med)))
    sigma = 1.4826 * mad if mad > 0 else float(np.std(coins))
    return med, sigma


def estimer_disque_planetaire(
    img: np.ndarray,
    *,
    aplatissement: float = APLATISSEMENT_JUPITER,
    seuil_fraction: float = 0.20,
) -> DisquePlanetaire:
    """Estime le centre `(cx, cy)` et les rayons équatorial/polaire d'un disque aplati."""
    g = _en_niveaux_de_gris(img)
    fond, bruit = _estimer_fond(g)
    corr = np.clip(g - fond, 0.0, None)
    pic = float(np.percentile(corr, 99.5))
    if pic <= 0.0:
        raise ValueError("Signal planétaire nul dans l'image")

    seuil = max(pic * float(seuil_fraction), 5.0 * bruit)
    masque = corr >= seuil
    n_pix = int(masque.sum())
    if n_pix < 25:
        raise ValueError(f"Disque planétaire trop petit ou indétectable ({n_pix} pixels)")

    yy, xx = np.indices(corr.shape, dtype=np.float64)
    poids = corr * masque
    somme = float(poids.sum())
    cx = float((xx * poids).sum() / somme)
    cy = float((yy * poids).sum() / somme)

    # Aire d'une ellipse : A = pi * r_eq * r_pol = pi * r_eq^2 * (1 - f)
    f = max(0.0, min(0.3, float(aplatissement)))
    r_eq = math.sqrt(n_pix / (math.pi * (1.0 - f)))
    r_pol = r_eq * (1.0 - f)
    snr = pic / bruit if bruit > 1e-9 else float("inf")
    return DisquePlanetaire(cx=cx, cy=cy, r_eq=r_eq, r_pol=r_pol, fond_ciel=fond, bruit_fond=bruit, snr_pic=snr)


def _decaler_image_fft(img2d: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translation sous-pixellique par déphasage dans le domaine de Fourier."""
    h, w = img2d.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    phase = np.exp(-2j * math.pi * (fx * dx + fy * dy))
    return np.fft.ifft2(np.fft.fft2(img2d) * phase).real


def recaler_paire_ch4_ir(
    img_ir685: np.ndarray,
    img_ch4: np.ndarray,
    *,
    aplatissement: float = APLATISSEMENT_JUPITER,
) -> tuple[np.ndarray, float, float, DisquePlanetaire]:
    """Recale `img_ch4` sur `img_ir685` (centroïde disque + affinage sous-pixellique).

    Retourne `(ch4_recalee_sans_fond, dx_applique_px, dy_applique_px, disque_ir685)`.
    """
    ir = _en_niveaux_de_gris(img_ir685)
    ch4 = _en_niveaux_de_gris(img_ch4)
    if ir.shape != ch4.shape:
        raise ValueError(f"Dimensions incompatibles IR685 {ir.shape} vs CH4 {ch4.shape}")

    d_ir = estimer_disque_planetaire(ir, aplatissement=aplatissement)
    d_ch4 = estimer_disque_planetaire(ch4, aplatissement=aplatissement)

    # Décalage nécessaire pour superposer le centre CH4 sur le centre IR685
    dx = d_ir.cx - d_ch4.cx
    dy = d_ir.cy - d_ch4.cy

    ch4_corr = np.clip(ch4 - d_ch4.fond_ciel, 0.0, None)
    ch4_align = np.clip(_decaler_image_fft(ch4_corr, dx, dy), 0.0, None)
    return ch4_align, dx, dy, d_ir


def calculer_rapport_ch4_ir(
    img_ir685: np.ndarray,
    img_ch4: np.ndarray,
    *,
    origine: str = "simulation",
    aplatissement: float = APLATISSEMENT_JUPITER,
    min_mu: float = 0.25,
    pas_lat_deg: float = 10.0,
    seuil_sigma_anomalie: float = 4.0,
    k_minnaert_ir: float = 0.0,
    k_minnaert_ch4: float = 0.0,
) -> ResultatAnalyseMethane:
    """Calcule la carte normalisée `CH4 / IR685`, le profil méridien et les anomalies brillantes de haute altitude."""
    if origine not in ("simulation", "observation"):
        raise ValueError(f"Origine invalide : {origine!r} (attendu 'simulation' ou 'observation')")

    ir_raw = _en_niveaux_de_gris(img_ir685)
    ch4_align, dx, dy, disque = recaler_paire_ch4_ir(ir_raw, img_ch4, aplatissement=aplatissement)
    ir_corr = np.clip(ir_raw - disque.fond_ciel, 0.0, None)

    h, w = ir_corr.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    nx = (xx - disque.cx) / max(1e-6, disque.r_eq)
    ny = (yy - disque.cy) / max(1e-6, disque.r_pol)  # +y vers le bas -> nord = -ny
    r2 = nx * nx + ny * ny
    mu = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

    seuil_ir = max(float(np.percentile(ir_corr, 99.0)) * 0.08, 3.0 * disque.bruit_fond, 1e-6)
    masque = (r2 < 1.0) & (mu >= float(min_mu)) & (ir_corr >= seuil_ir)
    if int(masque.sum()) < 20:
        raise ValueError("Trop peu de pixels valides sur le disque pour le rapport CH4/IR685")

    ir_eff = ir_corr.copy()
    ch4_eff = ch4_align.copy()
    if k_minnaert_ir != 0.0:
        ir_eff[masque] = ir_eff[masque] / np.power(mu[masque], float(k_minnaert_ir))
    if k_minnaert_ch4 != 0.0:
        ch4_eff[masque] = ch4_eff[masque] / np.power(mu[masque], float(k_minnaert_ch4))

    ratio_brut = np.full((h, w), np.nan, dtype=np.float64)
    ratio_brut[masque] = ch4_eff[masque] / ir_eff[masque]

    # Normalisation par la médiane disque -> invariance aux variations de transparence entre filtres
    med_disque = float(np.nanmedian(ratio_brut[masque]))
    if med_disque <= 0.0:
        raise ValueError("Rapport médian CH4/IR685 nul ou négatif")
    ratio_norm = ratio_brut / med_disque

    # Coordonnées planétocentriques approchées (nord vers le haut : lat = arcsin(-ny))
    lat_deg = np.degrees(np.arcsin(np.clip(-ny, -1.0, 1.0)))
    cos_lat = np.sqrt(np.clip(1.0 - ny * ny, 1e-6, 1.0))
    lon_deg = np.degrees(np.arcsin(np.clip(nx / cos_lat, -1.0, 1.0)))

    # Profil méridien en bandes de latitude [-70°, +70°]
    profil: list[BinLatitude] = []
    bords = np.arange(-70.0, 70.0 + 1e-6, float(pas_lat_deg))
    zonal_med = np.full((h, w), np.nan, dtype=np.float64)
    zonal_sig = np.full((h, w), np.nan, dtype=np.float64)
    for b0, b1 in zip(bords[:-1], bords[1:]):
        sel = masque & (lat_deg >= b0) & (lat_deg < b1)
        n_sel = int(sel.sum())
        if n_sel < 8:
            continue
        vals = ratio_norm[sel]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sig = max(1.4826 * mad, 1e-4)
        profil.append(BinLatitude(lat_deg=0.5 * (b0 + b1), ratio_median=med, dispersion_mad=sig, n_pixels=n_sel))
        zonal_med[sel] = med
        zonal_sig[sel] = sig

    # Détection d'anomalies brillantes en méthane (ex. GTR, panaches) par excès robuste sur la bande zonale
    valide_z = masque & np.isfinite(zonal_med) & (np.abs(lat_deg) < 55.0) & (mu >= max(0.40, float(min_mu)))
    z_score = np.full((h, w), -np.inf, dtype=np.float64)
    z_score[valide_z] = (ratio_norm[valide_z] - zonal_med[valide_z]) / zonal_sig[valide_z]

    anomalies: list[AnomalieMethane] = []
    trav = z_score.copy()
    rayon_exclu = max(5.0, disque.r_eq * 0.14)
    for _ in range(5):
        idx = int(np.argmax(trav))
        y_p, x_p = divmod(idx, w)
        val_z = float(trav[y_p, x_p])
        if not np.isfinite(val_z) or val_z < float(seuil_sigma_anomalie):
            break
        anomalies.append(
            AnomalieMethane(
                x_px=float(x_p),
                y_px=float(y_p),
                lat_deg=float(lat_deg[y_p, x_p]),
                lon_rel_deg=float(lon_deg[y_p, x_p]),
                ratio_pic=float(ratio_norm[y_p, x_p]),
                sigma_zonal=val_z,
            )
        )
        # Supprime le voisinage pour passer au pic distinct suivant
        dist2 = (xx - x_p) ** 2 + (yy - y_p) ** 2
        trav[dist2 <= rayon_exclu ** 2] = -np.inf

    return ResultatAnalyseMethane(
        origine=origine,
        disque=disque,
        decalage_dx_px=dx,
        decalage_dy_px=dy,
        ratio_brut_median=med_disque,
        profil_meridien=profil,
        anomalies=anomalies,
        carte_ratio_norm=ratio_norm,
        masque_valide=masque,
    )


def generer_paire_jupiter_synthetique(
    *,
    taille: int = 256,
    r_eq: float = 72.0,
    decalage_ch4_px: tuple[float, float] = (2.3, -1.6),
    facteur_transparence_ch4: float = 1.0,
    gtr_lat_deg: float = -22.0,
    gtr_lon_deg: float = 12.0,
    bruit_sigma: float = 0.8,
    graine: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Génère une paire synthétique `(IR685, CH4_889nm)` de Jupiter pour tests de simulation PC.

    Modélise l'aplatissement jovien, l'assombrissement centre-bord de Minnaert, les bandes équatoriales,
    les capuchons polaires brillants en méthane (`|lat| > 55°`) et une Grande Tache Rouge brillante
    en haute altitude autour de `gtr_lat_deg`.
    """
    rng = np.random.default_rng(int(graine))
    h = w = int(taille)
    cx = cy = taille / 2.0
    r_pol = r_eq * (1.0 - APLATISSEMENT_JUPITER)
    yy, xx = np.indices((h, w), dtype=np.float64)

    def _rendre(cx_i: float, cy_i: float, est_ch4: bool) -> np.ndarray:
        nx = (xx - cx_i) / r_eq
        ny = (yy - cy_i) / r_pol
        r2 = nx * nx + ny * ny
        mu = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        dedans = r2 < 1.0
        lat = np.degrees(np.arcsin(np.clip(-ny, -1.0, 1.0)))
        cos_lat = np.sqrt(np.clip(1.0 - ny * ny, 1e-6, 1.0))
        lon = np.degrees(np.arcsin(np.clip(nx / cos_lat, -1.0, 1.0)))

        # Assombrissement centre-bord + structure zonale
        if not est_ch4:
            bandes = 1.0 - 0.14 * np.exp(-((lat - 12.0) / 5.5) ** 2) - 0.16 * np.exp(-((lat + 14.0) / 6.0) ** 2)
            base = 220.0 * np.power(np.clip(mu, 0.0, 1.0), 0.75) * bandes
        else:
            # En CH4 889 nm : zone équatoriale brillante, ceintures sombres, capuchons polaires très brillants
            bandes = (
                0.75
                + 0.25 * np.exp(-(lat / 10.0) ** 2)
                - 0.22 * np.exp(-((lat - 15.0) / 6.0) ** 2)
                - 0.22 * np.exp(-((lat + 15.0) / 6.0) ** 2)
                + 0.48 * (1.0 / (1.0 + np.exp(-(np.abs(lat) - 56.0) / 3.0)))
            )
            # Grande Tache Rouge très brillante dans la bande méthane (nuage de haute altitude)
            gtr = 0.75 * np.exp(-(((lat - gtr_lat_deg) / 5.0) ** 2 + ((lon - gtr_lon_deg) / 9.0) ** 2))
            base = 110.0 * float(facteur_transparence_ch4) * np.power(np.clip(mu, 0.0, 1.0), 0.55) * (bandes + gtr)

        img = np.where(dedans, base, 0.0) + 12.0
        if bruit_sigma > 0.0:
            img = img + rng.normal(0.0, float(bruit_sigma), size=img.shape)
        return np.clip(img, 0.0, 65535.0)

    img_ir = _rendre(cx, cy, est_ch4=False)
    img_ch4 = _rendre(cx + float(decalage_ch4_px[0]), cy + float(decalage_ch4_px[1]), est_ch4=True)
    return img_ir, img_ch4


@dataclass
class PointSuiviRotation:
    t_heures: float
    lat_deg: float
    lon_rel_deg: float
    mu: float
    ratio_pic: float
    sigma_zonal: float


@dataclass
class ResultatSequenceRotation:
    origine: str
    lat_cible_deg: float
    points: list[PointSuiviRotation]
    vitesse_rotation_estimee_deg_h: Optional[float]

    def en_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


def exporter_profil_csv(res: ResultatAnalyseMethane) -> str:
    """Exporte le profil méridien CH4/IR685 en CSV autonome avec en-tête d'origine."""
    lignes = [f"# origine={res.origine}", "lat_deg,ratio_median,dispersion_mad,n_pixels"]
    for b in res.profil_meridien:
        lignes.append(f"{b.lat_deg:.2f},{b.ratio_median:.5f},{b.dispersion_mad:.5f},{b.n_pixels}")
    return "\n".join(lignes) + "\n"


def suivre_sequence_rotation_jupiter(
    paires_t_ir_ch4: Sequence[tuple[float, np.ndarray, np.ndarray]],
    *,
    origine: str = "simulation",
    lat_cible_deg: float = -22.0,
    tol_lat_deg: float = 8.0,
    seuil_sigma_anomalie: float = 3.5,
) -> ResultatSequenceRotation:
    """Suit une brume méthane brillante (ex. GTR) au fil d'une séquence multi-heures `IR685`/`CH4`."""
    points: list[PointSuiviRotation] = []
    for t_h, img_ir, img_ch4 in paires_t_ir_ch4:
        res = calculer_rapport_ch4_ir(
            img_ir, img_ch4, origine=origine, seuil_sigma_anomalie=seuil_sigma_anomalie
        )
        candidates = [a for a in res.anomalies if abs(a.lat_deg - float(lat_cible_deg)) <= float(tol_lat_deg)]
        if not candidates:
            continue
        meilleur = max(candidates, key=lambda a: a.sigma_zonal)
        mu = math.cos(math.radians(meilleur.lat_deg)) * math.cos(math.radians(meilleur.lon_rel_deg))
        points.append(
            PointSuiviRotation(
                t_heures=float(t_h),
                lat_deg=meilleur.lat_deg,
                lon_rel_deg=meilleur.lon_rel_deg,
                mu=max(0.0, mu),
                ratio_pic=meilleur.ratio_pic,
                sigma_zonal=meilleur.sigma_zonal,
            )
        )

    vitesse_est: Optional[float] = None
    if len(points) >= 2:
        ts = np.array([p.t_heures for p in points], dtype=np.float64)
        lons = np.array([p.lon_rel_deg for p in points], dtype=np.float64)
        if float(np.ptp(ts)) > 1e-6:
            pente, _ = np.polyfit(ts, lons, 1)
            vitesse_est = float(pente)

    return ResultatSequenceRotation(
        origine=origine,
        lat_cible_deg=float(lat_cible_deg),
        points=points,
        vitesse_rotation_estimee_deg_h=vitesse_est,
    )
