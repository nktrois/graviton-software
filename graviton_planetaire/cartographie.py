"""Cartes planétaires : planisphère déroulé, mosaïque sur la nuit, profil méridien, vents zonaux.

Hypothèses : disque vu de face (latitude du centre du disque ~0, vraie pour Jupiter à ±4°), aplatissement
connu. L'orientation du pôle est mesurée sur les bandes nuageuses (ou donnée par angle_pole_deg) ; le
nord n'est pas distingué du sud : une image retournée donne une carte retournée. Les longitudes sont
relatives à la première image (méridien central = 0°) et croissent avec la rotation, comme les
longitudes « ouest » des systèmes I/II/III : un nuage immobile dans le système de référence garde
sa longitude d'une image à l'autre.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from graviton_planetaire.traitement import _geometrie_disque, _vers_luma_f32

PLANETES = {
    # période de rotation (h), aplatissement, rayon équatorial (km)
    "Jupiter": (9.9250, 0.06487, 71492.0),     # Système II
    "Saturne": (10.5606, 0.09796, 60268.0),    # Système III
    "Mars": (24.6229, 0.00589, 3396.2),
}


@dataclass
class Planisphere:
    carte: np.ndarray          # (n_lat, n_lon) ou (n_lat, n_lon, 3), même unité que l'image
    poids: np.ndarray          # (n_lat, n_lon) : confiance (cos de l'angle d'incidence, 0 hors du disque)
    lon_deg: np.ndarray        # (n_lon,) longitudes de 0 à 360°
    lat_deg: np.ndarray        # (n_lat,) latitudes de +90 (haut) à -90°

    def couverture(self) -> float:
        return float(np.mean(self.poids > 0.05))


def _grille(n_lon: int, n_lat: int):
    lon = (np.arange(n_lon) + 0.5) * 360.0 / n_lon
    lat = 90.0 - (np.arange(n_lat) + 0.5) * 180.0 / n_lat
    return lon, lat


def _ajuster_limbe(lum: np.ndarray, cx: float, cy: float, r0: float, aplatissement: float,
                   angle_pole_deg: float = 0.0, n_secteurs: int = 16) -> tuple[float, float, float]:
    """Centre et rayon équatorial ajustés sur le bord du disque : renvoie (cx, cy, re).

    Le seuil de détection place le bord 1 à 2 px trop loin (le flou l'étale), et 1 px d'erreur sur le
    rayon fausse les vents de ~100 m/s. Sur des profils radiaux (rayon elliptique), on ajuste un disque
    assombri au limbe (1 - (r/R)²)^(k/2) flouté par une gaussienne σ. Le flou σ est commun ; chaque
    secteur a son rayon, sa luminosité et son limbe (les bandes nuageuses changent le bord d'un secteur
    à l'autre). Les rayons des secteurs donnent ensuite le rayon et le décalage du centre."""
    h, w = lum.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = math.radians(angle_pole_deg)
    dx, dy = xx - cx, yy - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = (-dx * math.sin(a) + dy * math.cos(a)) / max(1.0 - aplatissement, 1e-3)
    rho = np.sqrt(u * u + v * v)
    theta = np.arctan2(v, u)
    pas, fin = 0.25, 0.1
    zone = (rho > 0.8 * r0) & (rho < 1.15 * r0)
    if zone.sum() < 400:
        return cx, cy, r0

    def profil(masque):
        idx = ((rho[masque] - 0.8 * r0) / pas).astype(int)
        n = int(idx.max()) + 1
        cnt = np.bincount(idx, minlength=n)
        som = np.bincount(idx, weights=lum[masque].astype(np.float64), minlength=n)
        ok = cnt > 2
        return (0.8 * r0 + (np.arange(n) + 0.5) * pas)[ok], som[ok] / cnt[ok]

    g_u = np.arange(0.8 * r0 - 12.0, 1.15 * r0 + 12.0, fin, dtype=np.float32)
    g_u0 = float(g_u[0])
    inv_fin = 1.0 / fin
    noyaux = {}

    def _noyau(sig: float) -> np.ndarray:
        if sig not in noyaux:
            x = np.arange(-3.5 * sig, 3.5 * sig + fin / 2, fin, dtype=np.float32)
            g = np.exp(-0.5 * (x / sig) ** 2)
            noyaux[sig] = (g / g.sum()).reshape(1, -1)
        return noyaux[sig]

    def meilleur_rayon(rb, prof, sigmas, ks, centre, demi, pas_r):
        Rs = np.arange(centre - demi, centre + demi + 1e-9, pas_r, dtype=np.float32)
        idx_f = (rb.astype(np.float32) - g_u0) * inv_fin
        i0 = np.clip(np.floor(idx_f).astype(np.int64), 0, len(g_u) - 2)
        frac = (idx_f - i0)[None, :].astype(np.float64)
        p0 = prof.astype(np.float64) - float(np.mean(prof))
        ss_tot = float(p0 @ p0)
        ratio2 = (g_u[None, :] / Rs[:, None]) ** 2
        inside = ratio2 < 1.0
        one_minus = np.where(inside, 1.0 - ratio2, 0.0).astype(np.float32)
        best = (math.inf, centre, sigmas[0], ks[0])
        for k in ks:
            base = np.where(inside, one_minus ** np.float32(0.5 * k), np.float32(0.0))
            for sig in sigmas:
                conv = cv2.filter2D(base, cv2.CV_32F, _noyau(sig), borderType=cv2.BORDER_CONSTANT)
                M = (conv[:, i0] * (1.0 - frac) + conv[:, i0 + 1] * frac)
                M0 = M - np.mean(M, axis=1, keepdims=True)
                den = np.sum(M0 * M0, axis=1)
                proj = M0 @ p0
                sse = ss_tot - np.where(den > 1e-12, (proj * proj) / np.maximum(den, 1e-12), 0.0)
                j = int(np.argmin(sse))
                if float(sse[j]) < best[0]:
                    best = (float(sse[j]), float(Rs[j]), sig, k)
        return best

    ks = (0.15, 0.25, 0.35, 0.45, 0.6, 0.8, 1.0)
    rb, prof = profil(zone)
    _, R0, sig, _ = meilleur_rayon(rb, prof, (0.6, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0, 3.6), ks, r0 - 1.0, 3.0, 0.25)
    angles, rayons = [], []
    bornes = np.linspace(-math.pi, math.pi, n_secteurs + 1)
    for t0, t1 in zip(bornes[:-1], bornes[1:]):
        m = zone & (theta >= t0) & (theta < t1)
        if m.sum() < 80:
            continue
        rb, prof = profil(m)
        _, R, _, k = meilleur_rayon(rb, prof, (sig,), ks, R0, 2.0, 0.1)
        _, R, _, _ = meilleur_rayon(rb, prof, (sig,), (k,), R, 0.12, 0.02)
        angles.append(0.5 * (t0 + t1))
        rayons.append(R)
    if len(rayons) < n_secteurs // 2:
        return cx, cy, R0
    th = np.asarray(angles)
    A = np.column_stack([np.ones_like(th), np.cos(th), np.sin(th)])
    (R, du, dv), *_ = np.linalg.lstsq(A, np.asarray(rayons), rcond=None)
    dv *= (1.0 - aplatissement)
    return (cx + du * math.cos(a) - dv * math.sin(a), cy + du * math.sin(a) + dv * math.cos(a), float(R))


def estimer_angle_pole(img: np.ndarray) -> float:
    """Angle (degrés) des bandes nuageuses par rapport à l'horizontale de l'image, mesuré par le
    tenseur de structure des gradients à l'intérieur du disque : les bandes de Jupiter et de Saturne
    sont parallèles à l'équateur, donc l'angle du pôle s'en déduit. C'est l'angle attendu par
    projeter_cylindrique : positif quand les bandes descendent vers la droite de l'image."""
    lum = _vers_luma_f32(img.astype(np.float32))
    cx, cy, rx, ry, masque = _geometrie_disque(img.astype(np.float32))
    h, w = lum.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = max(rx, ry)
    # Le cœur du disque seulement : le bord (limbe) donnerait des gradients radiaux.
    dedans = ((xx - cx) ** 2 + (yy - cy) ** 2) < (0.7 * r) ** 2
    lis = cv2.GaussianBlur(lum, (0, 0), max(1.0, r / 120.0))
    gx = cv2.Sobel(lis, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lis, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = float(np.sum(gx[dedans] ** 2)), float(np.sum(gy[dedans] ** 2)), float(np.sum(gx[dedans] * gy[dedans]))
    theta = 0.5 * math.degrees(math.atan2(2.0 * jxy, jxx - jyy))   # direction dominante des gradients
    angle = theta + 90.0                                              # les bandes lui sont perpendiculaires
    return float((angle + 90.0) % 180.0 - 90.0)


def projeter_cylindrique(img: np.ndarray, meridien_central_deg: float = 0.0, aplatissement: float = 0.06487,
                         n_lon: int = 720, n_lat: int = 360, angle_pole_deg: float = None,
                         geometrie: tuple = None, corriger_limbe: bool = True,
                         lat_centre_deg: float = 0.0) -> Planisphere:
    """Projette le disque visible sur une grille longitude × latitude (projection équirectangulaire).
    Prend en compte la latitude sub-terrestre `lat_centre_deg` (D_E, non nulle pour Mars/Saturne et ~±3° pour Jupiter).
    Sans angle_pole_deg, l'orientation est mesurée sur les bandes (estimer_angle_pole)."""
    f = img.astype(np.float32)
    if angle_pole_deg is None:
        angle_pole_deg = estimer_angle_pole(f)
    if geometrie is None:
        cx, cy, rx, ry, _ = _geometrie_disque(f)
        cx, cy, re = _ajuster_limbe(_vers_luma_f32(f), cx, cy, max(rx, ry / max(1.0 - aplatissement, 1e-3)),
                                    aplatissement, angle_pole_deg)
    else:
        cx, cy, re = geometrie
    rp = re * (1.0 - aplatissement)
    lon, lat = _grille(n_lon, n_lat)
    lam = np.radians(lon - meridien_central_deg)[None, :]
    phi = np.radians(lat)[:, None]
    de = math.radians(float(lat_centre_deg))
    c_de, s_de = math.cos(de), math.sin(de)
    # Point de la surface vu depuis la Terre avec latitude sub-terrestre D_E
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    c_lam, s_lam = np.cos(lam), np.sin(lam)
    x = c_phi * s_lam
    y = s_phi * c_de - c_phi * c_lam * s_de
    z = s_phi * s_de + c_phi * c_lam * c_de
    # Le méridien central va de gauche (limbe est) à droite (limbe ouest) quand la longitude croît
    px = -x * re
    py = -y * rp
    a = math.radians(angle_pole_deg)
    map_x = (cx + px * math.cos(a) - py * math.sin(a)).astype(np.float32)
    map_y = (cy + px * math.sin(a) + py * math.cos(a)).astype(np.float32)
    carte = cv2.remap(f, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mu = np.clip(z, 0.0, 1.0).astype(np.float32)
    poids = np.where(mu > 0.12, mu, 0.0).astype(np.float32)
    if corriger_limbe:
        lum = _vers_luma_f32(carte) if carte.ndim == 3 else carte
        k = _exposant_limbe(lum, mu, poids > 0)
        corr = 1.0 / np.maximum(mu, 0.15) ** k
        carte = carte * (corr[..., None] if carte.ndim == 3 else corr)
    carte = carte * ((poids > 0)[..., None] if carte.ndim == 3 else (poids > 0))
    return Planisphere(carte.astype(np.float32), poids, lon, lat)


def _exposant_limbe(lum: np.ndarray, mu: np.ndarray, masque: np.ndarray) -> float:
    ok = masque & (mu > 0.25) & (mu < 0.98) & (lum > 1.0)
    if int(ok.sum()) < 50:
        return 0.55
    x, y = np.log(mu[ok]), np.log(lum[ok])
    vx = float(np.var(x))
    return float(np.clip(np.cov(x, y, bias=True)[0, 1] / vx, 0.0, 1.4)) if vx > 1e-6 else 0.55


def mosaique_nuit(images: list, minutes: list, planete: str = "Jupiter", n_lon: int = 720, n_lat: int = 360,
                  angle_pole_deg: float = None) -> Planisphere:
    """Assemble plusieurs images de la nuit en un seul planisphère, en tenant compte de la rotation."""
    periode_h, aplat, _ = PLANETES.get(planete, PLANETES["Jupiter"])
    somme = None
    poids_tot = None
    if angle_pole_deg is None:
        # Même orientation pour toute la nuit : on la mesure une fois, sur l'image la plus nette.
        angle_pole_deg = float(np.median([estimer_angle_pole(im) for im in images[:5]]))
    for img, dt_min in zip(images, minutes):
        mc = 360.0 * (float(dt_min) / 60.0) / periode_h
        p = projeter_cylindrique(img, mc, aplat, n_lon, n_lat, angle_pole_deg)
        w = p.poids ** 2
        val = p.carte * (w[..., None] if p.carte.ndim == 3 else w)
        somme = val if somme is None else somme + val
        poids_tot = w if poids_tot is None else poids_tot + w
    norm = np.maximum(poids_tot, 1e-6)
    carte = somme / (norm[..., None] if somme.ndim == 3 else norm)
    lon, lat = _grille(n_lon, n_lat)
    return Planisphere(carte.astype(np.float32), np.sqrt(poids_tot).astype(np.float32), lon, lat)


def profil_meridien(p: Planisphere, largeur_lon_deg: float = 30.0) -> dict:
    """Luminosité moyenne en fonction de la latitude, autour du méridien le mieux vu."""
    lum = _vers_luma_f32(p.carte) if p.carte.ndim == 3 else p.carte
    col = int(np.argmax(np.sum(p.poids, axis=0)))
    demi = max(1, int(round(largeur_lon_deg / 360.0 * len(p.lon_deg) / 2)))
    idx = np.arange(col - demi, col + demi + 1) % len(p.lon_deg)
    w = p.poids[:, idx]
    v = lum[:, idx]
    prof = np.sum(v * w, axis=1) / np.maximum(np.sum(w, axis=1), 1e-6)
    prof[np.sum(w, axis=1) < 1e-3] = np.nan
    return {"latitude_deg": p.lat_deg, "luminosite": prof, "longitude_centre_deg": float(p.lon_deg[col])}


def _passe_haut(signal: np.ndarray, masque: np.ndarray, sigma_px: float) -> np.ndarray:
    """Retire les variations lentes le long d'une bande (assombrissement au bord mal corrigé,
    dégradé de transparence), estimées par convolution normalisée sur les seuls points valides."""
    rayon = int(3 * sigma_px)
    noyau = np.exp(-0.5 * (np.arange(-rayon, rayon + 1) / sigma_px) ** 2)
    m = masque.astype(float)
    pad = lambda v: np.concatenate([v[-rayon:], v, v[:rayon]])
    num = np.convolve(pad(signal * m), noyau, mode="valid")
    den = np.convolve(pad(m), noyau, mode="valid")
    return np.where(masque, signal - num / np.maximum(den, 1e-6), 0.0)


def vents_zonaux(p1: Planisphere, p2: Planisphere, heures: float, planete: str = "Jupiter",
                 lat_max_deg: float = 60.0, decalage_max_deg: float = 6.0, bande_deg: float = 2.0) -> dict:
    """Profil des vents zonaux par corrélation des deux planisphères, bande de latitude par bande.

    Renvoie pour chaque latitude la dérive en longitude (°/jour, relative au système de rotation) et
    la vitesse du vent en m/s (positive vers l'est, comme les jets prograde de Jupiter).
    """
    _, _, rayon_km = PLANETES.get(planete, PLANETES["Jupiter"])
    l1 = _vers_luma_f32(p1.carte) if p1.carte.ndim == 3 else p1.carte
    l2 = _vers_luma_f32(p2.carte) if p2.carte.ndim == 3 else p2.carte
    n_lon = len(p1.lon_deg)
    pas = 360.0 / n_lon
    k_max = int(math.ceil(decalage_max_deg / pas))
    n_bande = max(1, int(round(bande_deg / (180.0 / len(p1.lat_deg)))))
    lats, derives, vitesses, scores = [], [], [], []
    for i0 in range(0, len(p1.lat_deg) - n_bande + 1, n_bande):
        sl = slice(i0, i0 + n_bande)
        lat = float(np.mean(p1.lat_deg[sl]))
        if abs(lat) > lat_max_deg:
            continue
        mu_a = np.min(p1.poids[sl], axis=0)
        mu_b = np.min(p2.poids[sl], axis=0)
        wa, wb = mu_a > 0.3, mu_b > 0.3
        a = _passe_haut(np.mean(l1[sl], axis=0), wa, sigma_px=8.0 / pas)
        b = _passe_haut(np.mean(l2[sl], axis=0), wb, sigma_px=8.0 / pas)
        meilleurs = []
        for k in range(-k_max, k_max + 1):
            bk, wbk = np.roll(b, -k), np.roll(wb, -k)
            ok = wa & wbk
            if int(ok.sum()) < 20:
                meilleurs.append(-np.inf)
                continue
            # Près du bord, le flou étire les détails vers le limbe et les fait paraître déplacés :
            # chaque point compte selon sa proximité du centre du disque dans les deux images.
            p = (mu_a * np.roll(mu_b, -k))[ok] ** 2
            x = a[ok] - np.sum(p * a[ok]) / p.sum()
            y = bk[ok] - np.sum(p * bk[ok]) / p.sum()
            den = float(np.sqrt(np.sum(p * x * x) * np.sum(p * y * y)))
            meilleurs.append(float(np.sum(p * x * y) / den) if den > 1e-9 else -np.inf)
        meilleurs = np.asarray(meilleurs)
        j = int(np.argmax(meilleurs))
        if not np.isfinite(meilleurs[j]):
            continue
        # Affinage sous-pixel par une parabole sur les trois meilleurs points
        dj = 0.0
        if 0 < j < len(meilleurs) - 1 and np.all(np.isfinite(meilleurs[j - 1:j + 2])):
            y0, y1, y2 = meilleurs[j - 1:j + 2]
            den = y0 - 2.0 * y1 + y2
            dj = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if abs(den) > 1e-12 else 0.0
        dlon = (j - k_max + dj) * pas
        derive_j = dlon / heures * 24.0
        # Longitude « ouest » qui augmente : le nuage recule vers l'ouest, donc vent négatif (vers l'ouest).
        v = -math.radians(dlon) / (heures * 3600.0) * rayon_km * 1000.0 * math.cos(math.radians(lat))
        lats.append(lat)
        derives.append(derive_j)
        vitesses.append(v)
        scores.append(float(meilleurs[j]))
    return {
        "latitude_deg": np.asarray(lats), "derive_deg_jour": np.asarray(derives),
        "vent_m_s": np.asarray(vitesses), "correlation": np.asarray(scores),
    }


def vents_nuit(images: list, minutes: list, planete: str = "Jupiter", ecart_min: float = 90.0,
               lat_max_deg: float = 60.0) -> dict:
    """Vents zonaux sur toutes les paires d'images séparées d'environ `ecart_min` (60 à 150 % de
    l'écart), combinés par la médiane. Une grande tache près du bord dans une paire (déformée par le
    flou) ne fausse alors plus qu'une mesure sur plusieurs."""
    periode_h, aplat, _ = PLANETES.get(planete, PLANETES["Jupiter"])
    ordre = np.argsort(minutes)
    mins = [float(minutes[i]) for i in ordre]
    angle = float(np.median([estimer_angle_pole(images[i]) for i in ordre[:5]]))
    cartes = [projeter_cylindrique(images[i], 360.0 * (float(minutes[i]) / 60.0) / periode_h, aplat, 720, 360, angle)
              for i in ordre]
    mesures = []
    for i in range(len(mins)):
        for j in range(i + 1, len(mins)):
            dt = mins[j] - mins[i]
            if 0.6 * ecart_min <= dt <= 1.5 * ecart_min:
                mesures.append(vents_zonaux(cartes[i], cartes[j], dt / 60.0, planete, lat_max_deg))
    if not mesures:
        raise ValueError(f"aucune paire d'images séparées de {0.6 * ecart_min:.0f} à {1.5 * ecart_min:.0f} min")
    communs = set(np.round(mesures[0]["latitude_deg"], 3))
    for m in mesures[1:]:
        communs &= set(np.round(m["latitude_deg"], 3))
    lat = np.array(sorted(communs))
    sortie = {"latitude_deg": lat, "nb_paires": len(mesures)}
    for cle in ("derive_deg_jour", "vent_m_s", "correlation"):
        tab = []
        for m in mesures:
            d = dict(zip(np.round(m["latitude_deg"], 3), m[cle]))
            tab.append([d[x] for x in lat])
        sortie[cle] = np.median(np.asarray(tab), axis=0)
    sortie["dispersion_m_s"] = np.std([[dict(zip(np.round(m["latitude_deg"], 3), m["vent_m_s"]))[x] for x in lat]
                                       for m in mesures], axis=0)
    return sortie


def dessiner_planisphere(p: Planisphere, palette: int = None) -> np.ndarray:
    """Image RGB 8 bits du planisphère, avec une grille tous les 30°."""
    c = p.carte
    if c.ndim == 2:
        v = c[p.poids > 0]
        haut = float(np.percentile(v, 99.5)) if v.size else 1.0
        g = np.clip(c / max(haut, 1e-6) * 255.0, 0, 255).astype(np.uint8)
        img = cv2.applyColorMap(g, palette) if palette is not None else cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        v = c[p.poids > 0]
        haut = float(np.percentile(v, 99.5)) if v.size else 1.0
        img = np.clip(c / max(haut, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    img = img.copy()
    h, w = img.shape[:2]
    for lon in range(0, 360, 30):
        x = int(round(lon / 360.0 * w))
        img[:, x:x + 1] = (img[:, x:x + 1] * 0.6 + 60).astype(np.uint8)
    for lat in range(-60, 90, 30):
        y = int(round((90 - lat) / 180.0 * h))
        img[y:y + 1, :] = (img[y:y + 1, :] * 0.6 + 60).astype(np.uint8)
    return img


def dessiner_profil_vents(res: dict, largeur: int = 760, hauteur: int = 520) -> np.ndarray:
    """Graphique RGB : vent zonal (m/s) en abscisse, latitude en ordonnée, comme les profils de Jupiter."""
    img = np.full((hauteur, largeur, 3), (16, 13, 22), dtype=np.uint8)
    x0, y0, w, h = 70, 30, largeur - 100, hauteur - 80
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (76, 58, 46), 1)
    lat, v, corr = res["latitude_deg"], res["vent_m_s"], res["correlation"]
    if len(lat) == 0:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    vmax = max(5.0, float(np.nanmax(np.abs(v))) * 1.15)
    lmax = max(10.0, float(np.max(np.abs(lat))) + 5.0)

    def px(vv, ll):
        return int(round(x0 + (vv + vmax) / (2 * vmax) * w)), int(round(y0 + (lmax - ll) / (2 * lmax) * h))

    cv2.line(img, px(0, lmax), px(0, -lmax), (92, 72, 60), 1)
    for ll in range(-int(lmax) // 15 * 15, int(lmax) + 1, 15):
        _, yy = px(0, ll)
        cv2.putText(img, f"{ll:+d}", (12, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 160, 145), 1, cv2.LINE_AA)
    points = [px(vv, ll) for vv, ll, cc in zip(v, lat, corr) if cc > 0.5]
    for a, b in zip(points[:-1], points[1:]):
        cv2.line(img, a, b, (235, 152, 78), 2, cv2.LINE_AA)
    for (vv, ll, cc) in zip(v, lat, corr):
        couleur = (130, 225, 95) if cc > 0.5 else (90, 90, 140)
        cv2.circle(img, px(vv, ll), 3, couleur, -1, cv2.LINE_AA)
    cv2.putText(img, f"vent zonal (m/s), -{vmax:.0f} a +{vmax:.0f}  |  vert : correlation > 0,5",
                (x0, hauteur - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (195, 185, 175), 1, cv2.LINE_AA)
    cv2.putText(img, "latitude", (8, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (195, 185, 175), 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
