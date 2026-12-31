"""Catalogue des cibles du ciel profond, précession vers la date et visibilité depuis le site.

Coordonnées J2000 (AD en heures, Déc en degrés) relevées dans les catalogues usuels (Messier, NGC). Elles
sont précises à la minute d'arc près : après le GOTO, « Résoudre et centrer » place l'objet au pixel près.
La monture travaille en coordonnées de la date : on applique la précession (≈ 22′ entre 2000 et 2026, soit
deux fois le champ du Mak en planétaire).
"""

import json
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .ephemerides import CATALOGUE as ETOILES_REPERES
from .ephemerides import jour_julien


@dataclass(frozen=True)
class ObjetCiel:
    ident: str          # « M31 », « NGC 891 »
    nom: str            # nom usuel, vide si aucun
    type: str           # galaxie, nébuleuse, planétaire, amas globulaire, amas ouvert, rémanent
    ra_h: float         # J2000
    dec_deg: float      # J2000
    mag: float
    taille_arcmin: float  # plus grande dimension

    @property
    def libelle(self) -> str:
        return f"{self.ident} · {self.nom}" if self.nom else self.ident


def _ra(h, m, s=0.0):
    return h + m / 60.0 + s / 3600.0


def _dec(d, m, s=0.0):
    signe = -1.0 if str(d).startswith("-") else 1.0
    return signe * (abs(float(d)) + m / 60.0 + s / 3600.0)


_G, _N, _PN, _GC, _OC, _SNR = "galaxie", "nébuleuse", "planétaire", "amas globulaire", "amas ouvert", "rémanent"

CIEL_PROFOND = [
    ObjetCiel("M1", "Nébuleuse du Crabe", _SNR, _ra(5, 34, 31.9), _dec(22, 0, 52), 8.4, 6),
    ObjetCiel("M2", "", _GC, _ra(21, 33, 27), _dec("-0", 49, 24), 6.5, 16),
    ObjetCiel("M3", "", _GC, _ra(13, 42, 11), _dec(28, 22, 38), 6.2, 18),
    ObjetCiel("M4", "", _GC, _ra(16, 23, 35), _dec(-26, 31, 32), 5.6, 36),
    ObjetCiel("M5", "", _GC, _ra(15, 18, 34), _dec(2, 4, 58), 5.6, 23),
    ObjetCiel("M8", "Lagune", _N, _ra(18, 3, 37), _dec(-24, 23, 12), 6.0, 90),
    ObjetCiel("M11", "Canard sauvage", _OC, _ra(18, 51, 6), _dec(-6, 16, 0), 5.8, 14),
    ObjetCiel("M13", "Grand amas d'Hercule", _GC, _ra(16, 41, 41), _dec(36, 27, 37), 5.8, 20),
    ObjetCiel("M15", "", _GC, _ra(21, 29, 58), _dec(12, 10, 1), 6.2, 18),
    ObjetCiel("M16", "Aigle", _N, _ra(18, 18, 48), _dec(-13, 49, 0), 6.0, 35),
    ObjetCiel("M17", "Oméga", _N, _ra(18, 20, 26), _dec(-16, 10, 36), 6.0, 11),
    ObjetCiel("M20", "Trifide", _N, _ra(18, 2, 23), _dec(-23, 1, 48), 6.3, 28),
    ObjetCiel("M22", "", _GC, _ra(18, 36, 24), _dec(-23, 54, 12), 5.1, 32),
    ObjetCiel("M27", "Haltère", _PN, _ra(19, 59, 36.3), _dec(22, 43, 16), 7.5, 8),
    ObjetCiel("M31", "Galaxie d'Andromède", _G, _ra(0, 42, 44.3), _dec(41, 16, 9), 3.4, 178),
    ObjetCiel("M32", "", _G, _ra(0, 42, 41.8), _dec(40, 51, 55), 8.1, 8),
    ObjetCiel("M33", "Galaxie du Triangle", _G, _ra(1, 33, 50.9), _dec(30, 39, 37), 5.7, 73),
    ObjetCiel("M35", "", _OC, _ra(6, 8, 54), _dec(24, 20, 0), 5.3, 28),
    ObjetCiel("M42", "Grande nébuleuse d'Orion", _N, _ra(5, 35, 17.3), _dec(-5, 23, 28), 4.0, 85),
    ObjetCiel("M43", "", _N, _ra(5, 35, 31), _dec(-5, 16, 0), 9.0, 20),
    ObjetCiel("M44", "Praesepe", _OC, _ra(8, 40, 24), _dec(19, 41, 0), 3.7, 95),
    ObjetCiel("M45", "Pléiades", _OC, _ra(3, 47, 24), _dec(24, 7, 0), 1.6, 110),
    ObjetCiel("M49", "", _G, _ra(12, 29, 46.7), _dec(8, 0, 2), 8.4, 10),
    ObjetCiel("M51", "Galaxie du Tourbillon", _G, _ra(13, 29, 52.7), _dec(47, 11, 43), 8.4, 11),
    ObjetCiel("M53", "", _GC, _ra(13, 12, 55), _dec(18, 10, 9), 7.6, 13),
    ObjetCiel("M57", "Nébuleuse de l'Anneau", _PN, _ra(18, 53, 35.1), _dec(33, 1, 45), 8.8, 1.4),
    ObjetCiel("M63", "Tournesol", _G, _ra(13, 15, 49.3), _dec(42, 1, 45), 8.6, 12),
    ObjetCiel("M64", "Œil noir", _G, _ra(12, 56, 43.7), _dec(21, 40, 58), 8.5, 10),
    ObjetCiel("M65", "Triplet du Lion", _G, _ra(11, 18, 55.9), _dec(13, 5, 32), 9.3, 10),
    ObjetCiel("M66", "Triplet du Lion", _G, _ra(11, 20, 15), _dec(12, 59, 30), 8.9, 9),
    ObjetCiel("M74", "", _G, _ra(1, 36, 41.7), _dec(15, 47, 1), 9.4, 10),
    ObjetCiel("M76", "Petit Haltère", _PN, _ra(1, 42, 19.9), _dec(51, 34, 31), 10.1, 2.7),
    ObjetCiel("M77", "", _G, _ra(2, 42, 40.7), _dec("-0", 0, 48), 8.9, 7),
    ObjetCiel("M78", "", _N, _ra(5, 46, 46), _dec(0, 0, 50), 8.3, 8),
    ObjetCiel("M81", "Galaxie de Bode", _G, _ra(9, 55, 33.2), _dec(69, 3, 55), 6.9, 27),
    ObjetCiel("M82", "Galaxie du Cigare", _G, _ra(9, 55, 52.2), _dec(69, 40, 47), 8.4, 11),
    ObjetCiel("M83", "", _G, _ra(13, 37, 0.9), _dec(-29, 51, 57), 7.5, 13),
    ObjetCiel("M87", "", _G, _ra(12, 30, 49.4), _dec(12, 23, 28), 8.6, 8),
    ObjetCiel("M92", "", _GC, _ra(17, 17, 7.4), _dec(43, 8, 9), 6.4, 14),
    ObjetCiel("M94", "", _G, _ra(12, 50, 53.1), _dec(41, 7, 14), 8.2, 11),
    ObjetCiel("M97", "Nébuleuse du Hibou", _PN, _ra(11, 14, 47.7), _dec(55, 1, 9), 9.9, 3.4),
    ObjetCiel("M101", "Galaxie du Moulinet", _G, _ra(14, 3, 12.6), _dec(54, 20, 57), 7.9, 29),
    ObjetCiel("M104", "Sombrero", _G, _ra(12, 39, 59.4), _dec(-11, 37, 23), 8.0, 9),
    ObjetCiel("M106", "", _G, _ra(12, 18, 57.5), _dec(47, 18, 14), 8.4, 19),
    ObjetCiel("M108", "", _G, _ra(11, 11, 31), _dec(55, 40, 27), 10.0, 8.7),
    ObjetCiel("M109", "", _G, _ra(11, 57, 36), _dec(53, 22, 28), 9.8, 7.6),
    ObjetCiel("M110", "", _G, _ra(0, 40, 22.1), _dec(41, 41, 7), 8.5, 22),
    ObjetCiel("NGC 891", "", _G, _ra(2, 22, 33.4), _dec(42, 20, 57), 10.0, 13.5),
    ObjetCiel("NGC 2392", "Esquimau", _PN, _ra(7, 29, 10.8), _dec(20, 54, 42), 9.1, 0.8),
    ObjetCiel("NGC 2903", "", _G, _ra(9, 32, 10.1), _dec(21, 30, 3), 9.0, 12),
    ObjetCiel("NGC 4565", "Galaxie de l'Aiguille", _G, _ra(12, 36, 20.8), _dec(25, 59, 16), 9.6, 16),
    ObjetCiel("NGC 4631", "Baleine", _G, _ra(12, 42, 8), _dec(32, 32, 29), 9.2, 15),
    ObjetCiel("NGC 6543", "Œil de chat", _PN, _ra(17, 58, 33.4), _dec(66, 37, 59), 8.1, 0.3),
    ObjetCiel("NGC 6826", "Nébuleuse clignotante", _PN, _ra(19, 44, 48.2), _dec(50, 31, 30), 8.8, 0.5),
    ObjetCiel("NGC 6888", "Croissant", _N, _ra(20, 12, 7), _dec(38, 21, 18), 7.4, 18),
    ObjetCiel("NGC 7009", "Nébuleuse Saturne", _PN, _ra(21, 4, 10.8), _dec(-11, 21, 48), 8.0, 0.6),
    ObjetCiel("NGC 7293", "Hélice", _PN, _ra(22, 29, 38.5), _dec(-20, 50, 14), 7.6, 16),
    ObjetCiel("NGC 7331", "", _G, _ra(22, 37, 4.1), _dec(34, 24, 56), 9.5, 10.5),
    ObjetCiel("NGC 7662", "Boule de neige bleue", _PN, _ra(23, 25, 54), _dec(42, 32, 6), 8.6, 0.5),
    ObjetCiel("NGC 869", "Double amas (h Persée)", _OC, _ra(2, 19, 0), _dec(57, 7, 42), 5.3, 30),
    ObjetCiel("NGC 7000", "Amérique du Nord", _N, _ra(20, 59, 17), _dec(44, 31, 44), 4.0, 120),
    ObjetCiel("B33", "Tête de Cheval", _N, _ra(5, 40, 59), _dec(-2, 27, 30), 6.8, 8),
]

_PAR_IDENT = {o.ident.replace(" ", "").upper(): o for o in CIEL_PROFOND}


def _normaliser(texte: str) -> str:
    t = texte.split("·")[0].strip().upper().replace(" ", "")
    t = re.sub(r"^MESSIER", "M", t)
    return t


def trouver_objet(texte: str):
    """« M31 », « m 31 », « NGC891 », « M31 · Galaxie d'Andromède » ou un nom usuel → ObjetCiel ou None."""
    if not texte:
        return None
    o = _PAR_IDENT.get(_normaliser(texte))
    if o is not None:
        return o
    t = texte.strip().lower()
    for o in CIEL_PROFOND:
        if o.nom and t in o.nom.lower():
            return o
    return None


def est_ciel_profond(texte: str) -> bool:
    return trouver_objet(texte) is not None


_COORD = re.compile(
    r"^\s*(\d{1,2})[h:\s]\s*(\d{1,2})(?:[m:\s]\s*(\d{1,2}(?:\.\d+)?))?s?\s+"
    r"([+-]?\d{1,2})[d°:\s]\s*(\d{1,2})(?:['′:\s]\s*(\d{1,2}(?:\.\d+)?))?[\"″]?\s*$")


def lire_coordonnees(texte: str):
    """« 05h35m17 -05°23'28 » ou « 5 35 17 -5 23 28 » (J2000) → (ra_h, dec_deg) ou None."""
    m = _COORD.match(texte or "")
    if not m:
        return None
    h, mi, s, d, dm, ds = m.groups()
    ra = _ra(int(h), int(mi), float(s or 0))
    dec = _dec(d, int(dm), float(ds or 0))
    if not (0 <= ra < 24 and -90 <= dec <= 90):
        return None
    return ra, dec


def precesser(ra_deg: float, dec_deg: float, moment: datetime = None):
    """J2000 → équinoxe de la date (précession IAU 1976, suffisante à quelques secondes d'arc)."""
    t = (jour_julien(moment) - 2451545.0) / 36525.0
    zeta = math.radians((2306.2181 * t + 0.30188 * t * t + 0.017998 * t ** 3) / 3600.0)
    z = math.radians((2306.2181 * t + 1.09468 * t * t + 0.018203 * t ** 3) / 3600.0)
    theta = math.radians((2004.3109 * t - 0.42665 * t * t - 0.041833 * t ** 3) / 3600.0)
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    a = math.cos(dec) * math.sin(ra + zeta)
    b = math.cos(theta) * math.cos(dec) * math.cos(ra + zeta) - math.sin(theta) * math.sin(dec)
    c = math.sin(theta) * math.cos(dec) * math.cos(ra + zeta) + math.cos(theta) * math.sin(dec)
    ra2 = (math.degrees(math.atan2(a, b)) + math.degrees(z)) % 360.0
    dec2 = math.degrees(math.asin(max(-1.0, min(1.0, c))))
    return ra2, dec2


def deprecesser(ra_deg: float, dec_deg: float, moment: datetime = None):
    """Coordonnées de la date → J2000 (inverse de `precesser`, par itérations)."""
    ra0, dec0 = ra_deg, dec_deg
    for _ in range(4):
        ra1, dec1 = precesser(ra0, dec0, moment)
        dra = ((ra_deg - ra1 + 180.0) % 360.0) - 180.0
        ra0, dec0 = (ra0 + dra) % 360.0, dec0 + (dec_deg - dec1)
    return ra0, dec0


def coordonnees_date(texte: str, moment: datetime = None):
    """Objet du ciel profond ou coordonnées saisies → (ra_deg, dec_deg) de la date, ou None."""
    o = trouver_objet(texte)
    if o is not None:
        return precesser(o.ra_h * 15.0, o.dec_deg, moment)
    c = lire_coordonnees(texte)
    if c is not None:
        return precesser(c[0] * 15.0, c[1], moment)
    return None


# ---------- Site d'observation et visibilité ----------

CHEMIN_SITE = os.path.join(os.path.expanduser("~"), ".graviton_site.json")


def charger_site(chemin: str = CHEMIN_SITE) -> tuple[float, float]:
    """(latitude, longitude est) en degrés ; 45° N 0° par défaut tant que l'utilisateur n'a rien saisi.
    Le fichier reste sur ce PC, il n'est jamais versionné."""
    try:
        with open(chemin, encoding="utf-8") as f:
            d = json.load(f)
        return float(d["latitude"]), float(d["longitude"])
    except Exception:
        return 45.0, 0.0


def sauver_site(latitude: float, longitude: float, chemin: str = CHEMIN_SITE) -> None:
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump({"latitude": latitude, "longitude": longitude}, f)


def temps_sideral_local_deg(longitude_deg: float, moment: datetime = None) -> float:
    d = jour_julien(moment) - 2451545.0
    return (280.46061837 + 360.98564736629 * d + longitude_deg) % 360.0


def hauteur_azimut(ra_deg: float, dec_deg: float, latitude: float, longitude: float, moment: datetime = None):
    """Hauteur et azimut (degrés, azimut compté depuis le nord vers l'est)."""
    ah = math.radians((temps_sideral_local_deg(longitude, moment) - ra_deg) % 360.0)
    dec, lat = math.radians(dec_deg), math.radians(latitude)
    sin_h = math.sin(dec) * math.sin(lat) + math.cos(dec) * math.cos(lat) * math.cos(ah)
    h = math.asin(max(-1.0, min(1.0, sin_h)))
    az = math.atan2(-math.sin(ah) * math.cos(dec),
                    math.cos(lat) * math.sin(dec) - math.sin(lat) * math.cos(dec) * math.cos(ah))
    return math.degrees(h), math.degrees(az) % 360.0


def passage_meridien(ra_deg: float, longitude: float, moment: datetime = None) -> datetime:
    """Prochain passage au méridien (UTC), là où l'objet est le plus haut."""
    moment = moment or datetime.now(timezone.utc)
    ah = (temps_sideral_local_deg(longitude, moment) - ra_deg) % 360.0
    attente_deg = (360.0 - ah) % 360.0
    return moment + timedelta(hours=attente_deg / 15.0 / 1.0027379)


def hauteur_max(dec_deg: float, latitude: float) -> float:
    return 90.0 - abs(latitude - dec_deg)


def adapte_au_champ(objet: ObjetCiel, champ_deg: tuple[float, float]) -> str:
    """Comment l'objet remplit le champ du profil : « mosaïque » (plus grand que le champ), « bien cadré »,
    « petit »."""
    grand = max(champ_deg) * 60.0
    if objet.taille_arcmin > 1.1 * grand:
        return "mosaïque"
    if objet.taille_arcmin < 0.08 * grand:
        return "petit"
    return "bien cadré"


def cibles_ce_soir(latitude: float, longitude: float, champ_deg=(0.18, 0.10), moment: datetime = None,
                   hauteur_min: float = 20.0) -> list[dict]:
    """Objets du catalogue avec hauteur actuelle, passage au méridien et cadrage, triés par hauteur."""
    moment = moment or datetime.now(timezone.utc)
    lignes = []
    for o in CIEL_PROFOND:
        ra, dec = precesser(o.ra_h * 15.0, o.dec_deg, moment)
        h, az = hauteur_azimut(ra, dec, latitude, longitude, moment)
        lignes.append({
            "objet": o, "hauteur": h, "azimut": az, "visible": h >= hauteur_min,
            "meridien": passage_meridien(ra, longitude, moment), "hauteur_max": hauteur_max(dec, latitude),
            "cadrage": adapte_au_champ(o, champ_deg),
        })
    lignes.sort(key=lambda l: -l["hauteur"])
    return lignes


def tous_les_libelles() -> list[str]:
    return [o.libelle for o in CIEL_PROFOND] + list(ETOILES_REPERES.keys())


# ---------- Lune ----------

def lune(latitude: float, longitude: float, moment: datetime = None) -> dict:
    """Position, hauteur et fraction éclairée de la Lune. La fraction vient de l'élongation au Soleil
    (1 - cos ψ) / 2, à quelques pour cent près (97 % à la pleine Lune)."""
    from .ephemerides import coordonnees_cible, separation_deg
    moment = moment or datetime.now(timezone.utc)
    ra_l, dec_l = coordonnees_cible("Lune", moment, (latitude, longitude))
    ra_s, dec_s = coordonnees_cible("Soleil", moment)
    psi = math.radians(separation_deg(ra_l, dec_l, ra_s, dec_s))
    h, _ = hauteur_azimut(ra_l, dec_l, latitude, longitude, moment)
    return {"ra": ra_l, "dec": dec_l, "hauteur": h, "eclairee": (1.0 - math.cos(psi)) / 2.0}


def gene_lunaire(ra_deg: float, dec_deg: float, info_lune: dict) -> tuple[float, str]:
    """(distance à la Lune en degrés, avertissement) pour du ciel profond : une Lune levée, très éclairée
    et proche délave le fond de ciel."""
    from .ephemerides import separation_deg
    sep = separation_deg(ra_deg, dec_deg, info_lune["ra"], info_lune["dec"])
    if info_lune["hauteur"] < -2.0:
        return sep, ""
    f = info_lune["eclairee"]
    if (f > 0.75 and sep < 45) or (f > 0.4 and sep < 25) or sep < 10:
        return sep, "Lune gênante"
    if f > 0.4 and sep < 60:
        return sep, "Lune proche"
    return sep, ""


# ---------- Sécurité du pointage ----------

SOLEIL_INTERDIT_DEG = 10.0      # GOTO refusé en dessous
SOLEIL_PRUDENCE_DEG = 20.0      # confirmation demandée en dessous, si le Soleil est levé
HORIZON_PRUDENCE_DEG = 10.0


def verifier_pointage(ra_deg: float, dec_deg: float, latitude: float, longitude: float,
                      moment: datetime = None) -> tuple[str, str]:
    """Avant un GOTO : ("ok" | "confirmer" | "refus", explication).
    Un Maksutov pointé près du Soleil concentre assez de lumière pour griller la caméra (et un œil à
    l'oculaire) ; les trajectoires de la monture peuvent aussi y passer. Sous l'horizon, la monture irait
    taper le trépied."""
    from .ephemerides import coordonnees_cible, separation_deg
    ra_s, dec_s = coordonnees_cible("Soleil", moment)
    sep = separation_deg(ra_deg, dec_deg, ra_s, dec_s)
    h_soleil, _ = hauteur_azimut(ra_s, dec_s, latitude, longitude, moment)
    h, _ = hauteur_azimut(ra_deg, dec_deg, latitude, longitude, moment)
    if sep < SOLEIL_INTERDIT_DEG:
        return "refus", f"cible à {sep:.1f}° du Soleil : GOTO refusé (danger pour la caméra et les yeux)"
    if h < 0:
        return "refus", f"cible sous l'horizon ({h:.0f}°)"
    if sep < SOLEIL_PRUDENCE_DEG and h_soleil > -6:
        return "confirmer", (f"cible à {sep:.0f}° du Soleil, qui est levé : obturateur ou filtre solaire en place "
                             f"et oculaire retiré ?")
    if h < HORIZON_PRUDENCE_DEG:
        return "confirmer", f"cible très basse ({h:.0f}°) : turbulence forte, obstacles possibles"
    return "ok", f"hauteur {h:.0f}°, à {sep:.0f}° du Soleil"
