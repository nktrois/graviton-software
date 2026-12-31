"""Éphémérides planétaires simples (JNow) et géométrie sphérique."""

import math
from datetime import datetime, timezone

# Étoiles brillantes de référence (J2000 : RA heures, DEC degrés) pour astrométrie et calibration
CATALOGUE = {
    "Sirius":    (6.7525, -16.716),
    "Arcturus":  (14.2610, 19.182),
    "Véga":      (18.6156, 38.784),
    "Capella":   (5.2782,  45.998),
    "Aldébaran": (4.5987,  16.509),
    "Albiréo":   (19.5126, 27.960),
    "Polaris":   (2.5303,  89.264),
}

# Éléments képlériens approchés (Paul Schlyter). Leur jour zéro est le 31/12/1999 à 0 h TU, pas J2000.0 : un jour et demi d'écart,
# soit 22 degrés sur la Lune. Toujours compter les jours avec `_jours`.
EPOQUE = 2451543.5
_ORBITES = {
    "Mercure": (0.387098, 0.205635, 7.0047, 48.3313, 29.1241, 168.6562, 4.0923344368),
    "Vénus":   (0.723330, 0.006773, 3.3946, 76.6799, 54.8910, 48.0052,  1.6021302244),
    "Mars":    (1.523688, 0.093405, 1.8497, 49.5574, 286.5016, 18.6021, 0.5240207766),
    "Jupiter": (5.20256,  0.048498, 1.3030, 100.4542, 273.8777, 19.8950, 0.0830853001),
    "Saturne": (9.55475,  0.055546, 2.4886, 113.6634, 339.3939, 316.9670, 0.0334442282),
    "Uranus":  (19.18916, 0.047257, 0.7726, 74.0169, 96.9374, 142.2838, 0.011730787),
    "Neptune": (30.06992, 0.008590, 1.7700, 131.7842, 273.1805, 259.9152, 0.005981094),
}


# Dérive par jour du nœud, du périhélie (degrés) et de l'excentricité, vers l'équinoxe de la date (Schlyter ; Uranus et Neptune : précession seule).
_DERIVES = {
    "Mercure": (3.24587e-5, 1.01444e-5, 5.59e-10), "Vénus": (2.46590e-5, 1.38374e-5, -1.302e-9), "Mars": (2.11081e-5, 2.92961e-5, 2.516e-9),
    "Jupiter": (2.76854e-5, 1.64505e-5, 4.469e-9), "Saturne": (2.38980e-5, 2.97661e-5, -9.499e-9), "Uranus": (3.82394e-5, 0.0, 0.0), "Neptune": (3.82394e-5, 0.0, 0.0),
}


def jour_julien(moment: datetime = None) -> float:
    if moment is None:
        moment = datetime.now(timezone.utc)
    elif moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    dt = moment.astimezone(timezone.utc)
    y, m = dt.year, dt.month
    d = dt.day + (dt.hour + (dt.minute + dt.second / 60.0) / 60.0) / 24.0
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + b - 1524.5


def _jours(moment: datetime = None) -> float:
    return jour_julien(moment) - EPOQUE


def _perturbations(nom: str, d: float) -> tuple:
    """(longitude, latitude) écliptiques à ajouter, en degrés : Jupiter, Saturne et Uranus se gênent (Schlyter)."""
    j, s, u = (math.radians(_ORBITES[n][5] + _ORBITES[n][6] * d) for n in ("Jupiter", "Saturne", "Uranus"))
    S = lambda a, x, ph: a * math.sin(x + math.radians(ph))
    if nom == "Jupiter":
        return (S(-0.332, 2 * j - 5 * s, -67.6) + S(-0.056, 2 * j - 2 * s, 21) + S(0.042, 3 * j - 5 * s, 21) + S(-0.036, j - 2 * s, 0)
                + S(0.022, j - s, 90) + S(0.023, 2 * j - 3 * s, 52) + S(-0.016, j - 5 * s, -69)), 0.0
    if nom == "Saturne":
        return (S(0.812, 2 * j - 5 * s, -67.6) + S(-0.229, 2 * j - 4 * s, 88) + S(0.119, j - 2 * s, -3) + S(0.046, 2 * j - 6 * s, -69) + S(0.014, j - 3 * s, 32),
                S(-0.020, 2 * j - 4 * s, 88) + S(0.018, 2 * j - 6 * s, -49))
    if nom == "Uranus":
        return S(0.040, s - 2 * u, 6) + S(0.035, s - 3 * u, 33) + S(-0.015, j - u, 20), 0.0
    return 0.0, 0.0


def _heliocentrique(nom: str, d: float):
    """Position vue du Soleil, écliptique de la date. `d` vient de `_jours`."""
    a, e, inc, om, w, m0, dm = _ORBITES[nom]
    dom, dw, de = _DERIVES[nom]
    e += de * d
    m_deg = (m0 + dm * d) % 360.0
    m = math.radians(m_deg)
    ea = m + e * math.sin(m) * (1.0 + e * math.cos(m))
    for _ in range(4):
        ea -= (ea - e * math.sin(ea) - m) / (1.0 - e * math.cos(ea))
    xv = a * (math.cos(ea) - e)
    yv = a * math.sqrt(1.0 - e * e) * math.sin(ea)
    v = math.atan2(yv, xv)
    r = math.hypot(xv, yv)
    om, w = om + dom * d, w + dw * d
    om_r, w_r, inc_r = math.radians(om), math.radians(w), math.radians(inc)
    u = v + w_r
    xh = r * (math.cos(om_r) * math.cos(u) - math.sin(om_r) * math.sin(u) * math.cos(inc_r))
    yh = r * (math.sin(om_r) * math.cos(u) + math.cos(om_r) * math.sin(u) * math.cos(inc_r))
    zh = r * (math.sin(u) * math.sin(inc_r))
    dlon, dlat = _perturbations(nom, d)
    lon, lat = math.atan2(yh, xh) + math.radians(dlon), math.asin(zh / r) + math.radians(dlat)
    return r * math.cos(lat) * math.cos(lon), r * math.cos(lat) * math.sin(lon), r * math.sin(lat)


def _terre(d: float):
    e = 0.016709 - 1.151e-9 * d
    w = math.radians(282.9404 + 4.70935e-5 * d)
    m = math.radians((356.0470 + 0.9856002585 * d) % 360.0)
    ea = m + e * math.sin(m) * (1.0 + e * math.cos(m))
    xv = math.cos(ea) - e
    yv = math.sqrt(1.0 - e * e) * math.sin(ea)
    v = math.atan2(yv, xv)
    r = math.hypot(xv, yv)
    lon = v + w
    # Ces éléments donnent le Soleil vu de la Terre ; la Terre vue du Soleil est à l'opposé.
    return -r * math.cos(lon), -r * math.sin(lon), 0.0


def vue_du_sol(ra_deg: float, dec_deg: float, distance_rt: float, latitude: float, longitude: float, moment: datetime = None) -> tuple:
    """Direction vue d'un point du sol, au lieu du centre de la Terre (Meeus, chap. 11 et 40). `distance_rt` en rayons équatoriaux terrestres.
    Pour la Lune : jusqu'à un degré, trois fois le champ de la caméra."""
    phi = math.radians(latitude)
    u = math.atan(0.99664719 * math.tan(phi))
    tsl = math.radians(280.46061837 + 360.98564736629 * (jour_julien(moment) - 2451545.0) + longitude)
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    x = distance_rt * math.cos(dec) * math.cos(ra) - math.cos(u) * math.cos(tsl)
    y = distance_rt * math.cos(dec) * math.sin(ra) - math.cos(u) * math.sin(tsl)
    z = distance_rt * math.sin(dec) - 0.99664719 * math.sin(u)
    return math.degrees(math.atan2(y, x)) % 360.0, math.degrees(math.atan2(z, math.hypot(x, y)))


def coordonnees_cible(nom: str, moment: datetime = None, site: tuple = None):
    """Retourne (ra_deg, dec_deg) pour une planète, la Lune ou un objet du catalogue.
    `site` (latitude, longitude) : la Lune telle qu'on la voit de là, à donner pour la pointer. Sans lui, vue du centre de la Terre."""
    if nom in CATALOGUE:
        ra_h, dec = CATALOGUE[nom]
        return ra_h * 15.0, float(dec)

    d = _jours(moment)
    oblecl = math.radians(23.4393 - 3.563e-7 * d)
    xe, ye, ze = _terre(d)

    if nom == "Soleil":
        xg, yg, zg = -xe, -ye, -ze
    elif nom == "Lune":
        n = math.radians(125.1228 - 0.0529538083 * d)
        inc = math.radians(5.1454)
        w = math.radians(318.0634 + 0.1643573223 * d)
        a, e = 60.2666, 0.054900
        m = math.radians((115.3654 + 13.0649929509 * d) % 360.0)
        ea = m + e * math.sin(m) * (1.0 + e * math.cos(m))
        xv = a * (math.cos(ea) - e)
        yv = a * math.sqrt(1.0 - e * e) * math.sin(ea)
        v = math.atan2(yv, xv)
        r = math.hypot(xv, yv)
        u = v + w
        # Les écarts à l'ellipse, jusqu'à 1,3 degré (Schlyter) : l'attraction du Soleil déforme l'orbite.
        ms = math.radians((356.0470 + 0.9856002585 * d) % 360.0)
        D = m + w + n - ms - math.radians(282.9404 + 4.70935e-5 * d)
        F = m + w
        dlon = math.radians(-1.274 * math.sin(m - 2 * D) + 0.658 * math.sin(2 * D) - 0.186 * math.sin(ms) - 0.059 * math.sin(2 * m - 2 * D) - 0.057 * math.sin(m - 2 * D + ms)
                            + 0.053 * math.sin(m + 2 * D) + 0.046 * math.sin(2 * D - ms) + 0.041 * math.sin(m - ms) - 0.035 * math.sin(D) - 0.031 * math.sin(m + ms)
                            - 0.015 * math.sin(2 * F - 2 * D) + 0.011 * math.sin(m - 4 * D))
        dlat = math.radians(-0.173 * math.sin(F - 2 * D) - 0.055 * math.sin(m - F - 2 * D) - 0.046 * math.sin(m + F - 2 * D) + 0.033 * math.sin(F + 2 * D) + 0.017 * math.sin(2 * m + F))
        xg = r * (math.cos(n) * math.cos(u) - math.sin(n) * math.sin(u) * math.cos(inc))
        yg = r * (math.sin(n) * math.cos(u) + math.cos(n) * math.sin(u) * math.cos(inc))
        zg = r * (math.sin(u) * math.sin(inc))
        lon, lat = math.atan2(yg, xg) + dlon, math.asin(zg / r) + dlat
        r += -0.58 * math.cos(m - 2 * D) - 0.46 * math.cos(2 * D)
        xg, yg, zg = r * math.cos(lat) * math.cos(lon), r * math.cos(lat) * math.sin(lon), r * math.sin(lat)
    elif nom in _ORBITES:
        xh, yh, zh = _heliocentrique(nom, d)
        xg, yg, zg = xh - xe, yh - ye, zh - ze
    else:
        from .catalogue_ciel import coordonnees_date
        c = coordonnees_date(nom, moment)
        if c is None:
            raise KeyError(f"cible inconnue : {nom}")
        return float(c[0]), float(c[1])

    x_eq = xg
    y_eq = yg * math.cos(oblecl) - zg * math.sin(oblecl)
    z_eq = yg * math.sin(oblecl) + zg * math.cos(oblecl)
    ra = math.degrees(math.atan2(y_eq, x_eq)) % 360.0
    dec = math.degrees(math.atan2(z_eq, math.hypot(x_eq, y_eq)))
    if nom == "Lune" and site is not None:
        return vue_du_sol(ra, dec, r, *site, moment)
    return float(ra), float(dec)


def toutes_cibles():
    from .catalogue_ciel import CIEL_PROFOND
    return (["Jupiter", "Saturne", "Mars", "Vénus", "Lune", "Mercure", "Uranus", "Neptune"]
            + [o.libelle for o in CIEL_PROFOND] + list(CATALOGUE.keys()))


def separation_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def decalage_tangentiel_arcsec(ra_ref: float, dec_ref: float, ra: float, dec: float):
    """Projection gnomonique autour de (ra_ref, dec_ref) -> (d_est_arcsec, d_nord_arcsec)."""
    r0, d0, r, d = map(math.radians, (ra_ref, dec_ref, ra, dec))
    dr = r - r0
    denom = math.sin(d0) * math.sin(d) + math.cos(d0) * math.cos(d) * math.cos(dr)
    if abs(denom) < 1e-6:
        denom = 1e-6
    x = math.cos(d) * math.sin(dr) / denom
    y = (math.cos(d0) * math.sin(d) - math.sin(d0) * math.cos(d) * math.cos(dr)) / denom
    scale = 180.0 / math.pi * 3600.0
    return x * scale, y * scale


# Diamètre équatorial (km) et aplatissement ; pour Saturne, le diamètre extérieur des anneaux A.
DIMENSIONS = {
    "Mercure": (4879.4, 0.0),
    "Vénus": (12103.6, 0.0),
    "Mars": (6792.4, 0.00589),
    "Jupiter": (142984.0, 0.06487),
    "Saturne": (120536.0, 0.09796),
    "Uranus": (51118.0, 0.0229),
    "Neptune": (49528.0, 0.0171),
}
# Pôles nord IAU J2000 (AD deg, Déc deg) pour calculer la latitude sub-terrestre D_E et sub-solaire D_S
POLES_NORD = {
    "Mercure": (281.010, 61.414),
    "Vénus":   (272.760, 67.160),
    "Mars":    (317.681, 52.887),
    "Jupiter": (268.057, 64.495),
    "Saturne": (40.589,  83.537),
    "Uranus":  (257.311, -15.175),
    "Neptune": (299.360, 43.460),
}
ANNEAUX_SATURNE_KM = 273200.0
UA_KM = 149597870.7


def _lat_sub_vecteur(nom: str, vx: float, vy: float, vz: float, oblecl: float) -> float:
    """Latitude planétocentrique (deg) du point faisant face à un vecteur écliptique (vx, vy, vz)
    dirigé DE LA PLANÈTE VERS l'observateur (ou le Soleil)."""
    if nom not in POLES_NORD:
        return 0.0
    a0, d0 = map(math.radians, POLES_NORD[nom])
    x_eq = vx
    y_eq = vy * math.cos(oblecl) - vz * math.sin(oblecl)
    z_eq = vy * math.sin(oblecl) + vz * math.cos(oblecl)
    norm = math.sqrt(x_eq * x_eq + y_eq * y_eq + z_eq * z_eq)
    if norm < 1e-12:
        return 0.0
    ux, uy, uz = x_eq / norm, y_eq / norm, z_eq / norm
    px, py, pz = math.cos(d0) * math.cos(a0), math.cos(d0) * math.sin(a0), math.sin(d0)
    sin_de = max(-1.0, min(1.0, ux * px + uy * py + uz * pz))
    return float(math.degrees(math.asin(sin_de)))


def geometrie_cible(nom: str, moment: datetime = None) -> dict:
    """Position, distance, diamètre apparent, fraction éclairée, élongation et latitudes sub-terrestre/sub-solaire."""
    if nom not in _ORBITES:
        raise KeyError(f"pas une planète du modèle : {nom}")
    d = _jours(moment)
    oblecl = math.radians(23.4393 - 3.563e-7 * d)
    xe, ye, ze = _terre(d)
    xh, yh, zh = _heliocentrique(nom, d)
    xg, yg, zg = xh - xe, yh - ye, zh - ze
    delta = math.sqrt(xg * xg + yg * yg + zg * zg)
    r = math.sqrt(xh * xh + yh * yh + zh * zh)
    r_terre = math.sqrt(xe * xe + ye * ye + ze * ze)
    cos_phase = max(-1.0, min(1.0, (r * r + delta * delta - r_terre * r_terre) / (2.0 * r * delta)))
    cos_elong = max(-1.0, min(1.0, (r_terre * r_terre + delta * delta - r * r) / (2.0 * r_terre * delta)))
    diam_km, aplat = DIMENSIONS[nom]
    arcsec = lambda km: math.degrees(math.atan(km / (delta * UA_KM))) * 3600.0
    ra, dec = coordonnees_cible(nom, moment)
    lat_centre = _lat_sub_vecteur(nom, -xg, -yg, -zg, oblecl)
    lat_soleil = _lat_sub_vecteur(nom, -xh, -yh, -zh, oblecl)
    return {
        "ra_deg": ra, "dec_deg": dec, "distance_ua": delta,
        "diametre_arcsec": arcsec(diam_km),
        "largeur_totale_arcsec": arcsec(ANNEAUX_SATURNE_KM) if nom == "Saturne" else arcsec(diam_km),
        "aplatissement": aplat,
        "fraction_eclairee": 0.5 * (1.0 + cos_phase),
        "elongation_soleil_deg": math.degrees(math.acos(cos_elong)),
        "lat_centre_deg": lat_centre,
        "lat_soleil_deg": lat_soleil,
    }


def vitesse_apparente(nom: str, moment: datetime = None, dt_s: float = 600.0) -> tuple[float, float]:
    """Mouvement propre de la cible par rapport aux étoiles, en secondes d'arc de coordonnée par seconde
    (d(AD)·3600/dt, d(Déc)·3600/dt), par différence centrée sur dt_s. Nul pour une étoile du catalogue."""
    if nom in CATALOGUE:
        return 0.0, 0.0
    if moment is None:
        moment = datetime.now(timezone.utc)
    elif moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    from datetime import timedelta
    demi = timedelta(seconds=dt_s / 2.0)
    ra1, dec1 = coordonnees_cible(nom, moment - demi)
    ra2, dec2 = coordonnees_cible(nom, moment + demi)
    dra = ((ra2 - ra1 + 180.0) % 360.0) - 180.0
    return dra * 3600.0 / dt_s, (dec2 - dec1) * 3600.0 / dt_s
