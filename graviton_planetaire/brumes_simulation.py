"""Nuit d'observation simulée pour la cartographie des brumes : une Jupiter dont on connaît, en chaque
point, l'albédo, la profondeur des nuages (méthane au-dessus) et la brume, vue en continuum et en
méthane toutes les quelques minutes, avec la turbulence et le bruit d'un instrument amateur."""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from graviton_planetaire.cartographie import PLANETES

PERIODE_H, APLAT, _ = PLANETES["Jupiter"]


def _tache(lon, lat, lon0, lat0, dlon, dlat):
    d = ((lon - lon0 + 180.0) % 360.0) - 180.0
    return np.exp(-((d / dlon) ** 2 + ((lat - lat0) / dlat) ** 2))


def verite(lon, lat, graine: int = 0) -> dict:
    """Cartes vraies sur une grille (lon, lat) en degrés."""
    rng = np.random.default_rng(graine)
    phi = np.radians(lat)
    lp = np.radians(lon)
    texture = sum(np.sin(k * lp + rng.uniform(0, 6.28) + 0.7 * k * np.floor(lat / 5.0)) / math.sqrt(k) for k in (7, 11, 17, 23))
    zones = np.cos(9.0 * phi)
    albedo = 0.55 + 0.15 * zones + 0.03 * texture
    grs = _tache(lon, lat, 60.0, -22.0, 12.0, 6.0)
    ovales = sum(_tache(lon, lat, l0, -33.0, 4.0, 3.0) for l0 in (150.0, 190.0, 300.0))
    albedo = albedo - 0.12 * grs + 0.08 * ovales
    # Méthane au-dessus des nuages : les zones claires ont des nuages plus hauts, la Tache rouge et les
    # ovales montent très haut.
    beta = 1.5 - 0.45 * zones + 0.08 * texture
    beta = beta * (1.0 - 0.83 * grs) * (1.0 - 0.6 * ovales)
    # Brume : fond équatorial faible, brumes polaires, et une plaque de brume SANS nuage haut (le piège).
    pol = np.clip((np.abs(lat) - 45.0) / 20.0, 0.0, 1.0)
    piege = _tache(lon, lat, 230.0, 18.0, 15.0, 5.0)
    brume = 0.008 + 0.06 * pol * pol * (3.0 - 2.0 * pol) + 0.05 * piege
    return {"albedo": albedo, "beta": beta, "brume": brume, "grs": grs, "piege": piege}


@dataclass
class NuitSimulee:
    duree_h: float = 5.0
    intervalle_min: float = 5.0
    rayon_px: float = 150.0          # Jupiter de 45" à 0,15 "/px
    seeing_cont_px: float = 2.8      # σ de la tache de turbulence (≈ 1" FWHM)
    seeing_ch4_px: float = 4.0       # poses plus longues en méthane : un peu plus floues
    snr_cont: float = 150.0          # rapport signal/bruit au centre du disque, image empilée
    snr_ch4: float = 40.0
    q_cont: float = 0.15             # loi de Minnaert du continuum : I = A μ^q
    s_ch4: float = 0.4               # albédo des nuages en bande méthane relatif au continuum
    # Écarts au modèle inversé, pour ne pas tester la méthode sur ses propres hypothèses :
    phase_deg: float = 0.0           # angle de phase (Soleil décalé de la ligne de visée), ≤ 11° pour Jupiter
    q_nuage: float = 1.0             # réflexion du nuage en μ0^q (1 = réflecteur lambertien)
    tau_brume: float = 0.0           # épaisseur optique de la brume (0 = très fine, réponse en 1/μ)
    lat_centre_deg: float = 0.0      # latitude sub-terrestre D_E (deg)
    extinction_amp: float = 0.0      # variation de transparence atmosphérique terrestre sur la nuit (ex. 0,35 = ±35 %)
    fond_ciel: float = 0.0           # piédestal constant ajouté à toute l'image (offset ZWO / voile lunaire)
    graine: int = 0
    extra: dict = field(default_factory=dict)


def _transparence_terrestre(t_h: float, duree_h: float, amp: float) -> float:
    """Simule une courbe de transparence terrestre réaliste (masse d'air en cloche + voile nuageux passager)."""
    if amp <= 0.0 or duree_h <= 0.0:
        return 1.0
    u = float(t_h) / max(float(duree_h), 1e-6)
    # Variation de hauteur (masse d'air) + un passage nuageux localisé vers u = 0,68
    cloche = 1.0 - amp * (2.0 * u - 1.0) ** 2
    voile = 1.0 - 0.55 * amp * math.exp(-0.5 * ((u - 0.68) / 0.07) ** 2)
    return max(0.35, cloche * voile)


def rendre(nuit: NuitSimulee, t_h: float, bande: str, carte: dict, grille, rng) -> np.ndarray:
    lon_g, lat_g = grille
    mc = 360.0 * t_h / PERIODE_H
    re, rp = nuit.rayon_px, nuit.rayon_px * (1.0 - APLAT)
    taille = int(2.6 * re)
    c = taille / 2.0
    yy, xx = np.mgrid[0:taille, 0:taille].astype(np.float64)
    x = -(xx - c) / re
    y = -(yy - c) / rp
    r2 = x * x + y * y
    dans = r2 < 1.0
    mu = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    de = math.radians(float(nuit.lat_centre_deg))
    c_de, s_de = math.cos(de), math.sin(de)
    # Rotation inverse autour de X par -D_E : (x, y, mu) vue observateur -> (x0, y0, z0) repère planète
    x0 = x
    y0 = y * c_de + mu * s_de
    z0 = -y * s_de + mu * c_de
    lat = np.degrees(np.arcsin(np.clip(y0, -1, 1)))
    lam = np.arctan2(x0, z0)
    lon = (mc + np.degrees(lam)) % 360.0
    # Échantillonne les cartes vraies (grille régulière) au point vu.
    n_lat, n_lon = carte["albedo"].shape
    jx = (lon / 360.0 * n_lon - 0.5).astype(np.float32)
    iy = ((90.0 - lat) / 180.0 * n_lat - 0.5).astype(np.float32)

    def lire(m):
        return cv2.remap(m.astype(np.float32), jx, iy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    mu_c = np.maximum(mu, 0.05)
    # Éclairement : le Soleil est décalé de l'angle de phase autour de l'axe polaire (D_S = D_E).
    alpha = math.radians(nuit.phase_deg)
    phi_r = np.radians(lat)
    mu0 = np.maximum(np.sin(phi_r) * s_de + np.cos(phi_r) * c_de * np.cos(lam - alpha), 0.0)
    eclaire = mu0 > 0.02
    mu0_c = np.maximum(mu0, 0.02)
    if bande == "continuum":
        # Minnaert : I = A μ0^k μ^(k−1), avec k = (1 + q)/2, soit A μ^q à phase nulle.
        img = lire(carte["albedo"]) * mu0_c ** (0.5 * (1.0 + nuit.q_cont)) * mu_c ** (0.5 * (nuit.q_cont - 1.0))
        sigma, snr = nuit.seeing_cont_px, nuit.snr_cont
    else:
        trajet = 0.5 * (1.0 / mu_c + 1.0 / mu0_c)          # = 1/μ quand la phase est nulle
        nuage = nuit.s_ch4 * lire(carte["albedo"]) * mu0_c ** nuit.q_nuage * np.exp(-lire(carte["beta"]) * trajet)
        if nuit.tau_brume > 0:
            brume = lire(carte["brume"]) * (1.0 - np.exp(-nuit.tau_brume * trajet)) / nuit.tau_brume
        else:
            brume = lire(carte["brume"]) * trajet
        img = nuage + brume
        sigma, snr = nuit.seeing_ch4_px, nuit.snr_ch4
    img = np.where(eclaire, img, 0.0)
    img = np.where(dans, img, 0.0).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    trans = _transparence_terrestre(t_h, nuit.duree_h, nuit.extinction_amp)
    img = img * float(trans)
    ref = float(img[int(c), int(c)])
    bruit = rng.normal(0.0, 1.0, img.shape) * (ref / snr) * np.sqrt(np.maximum(img, 0.0) / max(ref, 1e-9) + 0.05)
    return (img + bruit + float(nuit.fond_ciel)).astype(np.float32), (c, c, re)


def observer(nuit: NuitSimulee, carte: dict, grille):
    """Renvoie (images continuum, images méthane, minutes, géométries)."""
    rng = np.random.default_rng(nuit.graine + 99)
    minutes = list(nuit.extra.get("minutes", np.arange(0.0, nuit.duree_h * 60.0 + 1e-6, nuit.intervalle_min)))
    cont, ch4, geo = [], [], []
    for m in minutes:
        a, g = rendre(nuit, m / 60.0, "continuum", carte, grille, rng)
        b, _ = rendre(nuit, m / 60.0, "ch4", carte, grille, rng)
        cont.append(a); ch4.append(b); geo.append(g)
    return cont, ch4, minutes, geo
