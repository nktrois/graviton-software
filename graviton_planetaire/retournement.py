"""Retournement au méridien d'une monture équatoriale allemande.

Avant le méridien, le tube est à l'ouest du pilier et regarde vers l'est (côté « ouest », pierWest
d'ASCOM). Une fois la cible passée à l'ouest, le tube finirait par toucher le trépied : la monture
refait un GOTO sur la même cible en passant de l'autre côté (côté « est »). L'image tourne alors de
180° : la calibration du guidage s'inverse et il faut recentrer le champ.

La monture doit savoir dire de quel côté elle est (`cote_pilier()`, commande LX200 :Gm# d'OnStep).
Sinon on ne retourne rien et la nuit s'arrête au méridien, comme avant.
"""

import datetime

import numpy as np

from .catalogue_ciel import temps_sideral_local_deg


def angle_horaire_deg(ra_deg: float, longitude_deg: float, moment: datetime.datetime = None) -> float:
    """Angle horaire entre -180° et +180°, positif à l'ouest du méridien."""
    return ((temps_sideral_local_deg(longitude_deg, moment) - ra_deg + 180.0) % 360.0) - 180.0


def doit_retourner(ra_deg: float, longitude_deg: float, cote: str, marge_min: float = 5.0,
                   moment: datetime.datetime = None) -> bool:
    """Vrai quand le tube est encore côté ouest et que la cible a passé le méridien de `marge_min`."""
    if cote != "ouest":
        return False
    return angle_horaire_deg(ra_deg, longitude_deg, moment) > marge_min * 0.25


def remettre_a_l_endroit(img: np.ndarray, cote: str) -> np.ndarray:
    """Image côté est tournée de 180° pour s'empiler avec celles d'avant le retournement."""
    return np.ascontiguousarray(np.rot90(img, 2)) if cote == "est" else img


class Retournement:
    """Surveille le côté du pilier pendant une séquence et retourne la monture au bon moment.

    `appeler()` avant chaque pose renvoie None (rien à faire), True (le côté a changé, les références
    de guidage sont à reprendre) ou une chaîne (échec, la séquence doit s'arrêter).
    """

    def __init__(self, monture, ra_deg: float, dec_deg: float, longitude_deg: float, guideur=None,
                 centrer=None, marge_min: float = 5.0, horloge=None, attente_max_s: float = 300.0):
        self.monture = monture
        self.ra = float(ra_deg)
        self.dec = float(dec_deg)
        self.lon = float(longitude_deg)
        self.guideur = guideur
        self.centrer = centrer
        self.marge_min = float(marge_min)
        self.horloge = horloge or (lambda: datetime.datetime.now(datetime.timezone.utc))
        self.attente_max_s = attente_max_s
        self.cote = self._lire_cote()
        self.nb = 0

    def _lire_cote(self):
        lire = getattr(self.monture, "cote_pilier", None)
        try:
            return lire() if lire else None
        except Exception:
            return None

    @property
    def disponible(self) -> bool:
        return self.cote in ("est", "ouest")

    def _apres_changement(self, nouveau: str):
        self.cote = nouveau
        self.nb += 1
        if self.guideur is not None and getattr(self.guideur, "matrice_inv", None) is not None:
            self.guideur.retourner_calibration()
        if self.centrer is not None:
            self.centrer()
        return True

    def appeler(self):
        if not self.disponible:
            return None
        cote = self._lire_cote()
        if cote in ("est", "ouest") and cote != self.cote:
            # La monture s'est retournée seule (retournement automatique d'OnStep pendant le suivi).
            return self._apres_changement(cote)
        if not doit_retourner(self.ra, self.lon, self.cote, self.marge_min, self.horloge()):
            return None
        try:
            self.monture.aller_a(self.ra, self.dec)
            self.monture.attendre(self.attente_max_s)
        except Exception as e:
            return f"retournement refusé par la monture ({e})"
        cote = self._lire_cote()
        if cote != "est":
            return "la monture ne s'est pas retournée (régler sa limite de méridien)"
        return self._apres_changement(cote)
