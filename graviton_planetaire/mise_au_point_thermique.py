"""Mise au point prédite par la température.

Un Maksutov se contracte en refroidissant : la mise au point dérive pendant la nuit. Chaque autofocus
réussi donne un point (température du capteur, position du focuser). La pente (pas par degré) se mesure
à l'intérieur de chaque nuit, en retirant la moyenne de la nuit : la position absolue peut changer d'une
nuit à l'autre (tube démonté, filtre changé), la pente non. Ensuite, pendant les poses, le focuser suit
la température sans attendre que les étoiles grossissent.
"""

import datetime
import json
import os

import numpy as np

CHEMIN_MODELE = os.path.join(os.path.expanduser("~"), ".graviton_mise_au_point.json")


class ModeleThermique:
    def __init__(self, points: list = None, chemin: str = CHEMIN_MODELE):
        self.points = list(points or [])
        self.chemin = chemin

    def ajouter(self, temperature_c: float, position: float, filtre: str = "", nuit: str = None) -> None:
        if temperature_c is None:
            return
        nuit = nuit or _nuit_de(datetime.datetime.now())
        self.points.append({"nuit": nuit, "temp": float(temperature_c), "position": float(position),
                            "filtre": filtre or ""})

    def pente(self, ecart_min_c: float = 1.5, points_min: int = 4):
        """(pas par °C, nombre de points utilisés) ou None si les mesures ne suffisent pas encore."""
        par_nuit = {}
        for p in self.points:
            par_nuit.setdefault((p["nuit"], p["filtre"]), []).append(p)
        t, x = [], []
        for groupe in par_nuit.values():
            if len(groupe) < 2:
                continue
            tm = np.mean([p["temp"] for p in groupe])
            xm = np.mean([p["position"] for p in groupe])
            for p in groupe:
                t.append(p["temp"] - tm)
                x.append(p["position"] - xm)
        if len(t) < points_min or np.ptp(t) < ecart_min_c:
            return None
        t, x = np.array(t), np.array(x)
        return float(np.dot(t, x) / np.dot(t, t)), len(t)

    def resume(self) -> str:
        p = self.pente()
        if p is None:
            return f"pas encore assez de mesures ({len(self.points)} autofocus notés avec la température)"
        return f"{p[0]:+.1f} pas par °C ({p[1]} autofocus)"

    def sauver(self) -> None:
        with open(self.chemin, "w", encoding="utf-8") as f:
            json.dump({"points": self.points[-500:]}, f, indent=1)

    @classmethod
    def charger(cls, chemin: str = CHEMIN_MODELE) -> "ModeleThermique":
        try:
            with open(chemin, encoding="utf-8") as f:
                return cls(json.load(f).get("points", []), chemin)
        except (OSError, ValueError):
            return cls(chemin=chemin)


def _nuit_de(moment: datetime.datetime) -> str:
    """Une nuit va de midi à midi : 1 h du matin appartient à la nuit de la veille."""
    return (moment - datetime.timedelta(hours=12)).strftime("%Y-%m-%d")


class CompensateurThermique:
    """Pendant une séquence : après chaque autofocus on retient (température, position) ; avant chaque
    pose, si la température a bougé de `seuil_c`, on déplace le focuser de pente × ΔT."""

    def __init__(self, modele: ModeleThermique, focuser, camera, seuil_c: float = 0.5, pas_min: int = 5):
        self.modele, self.focuser, self.camera = modele, focuser, camera
        self.seuil_c, self.pas_min = seuil_c, pas_min
        self.reference = None          # (température, position) du dernier autofocus
        self.corrections = 0

    def _temperature(self):
        lire = getattr(self.camera, "temperature_c", None)
        try:
            return lire() if lire else None
        except Exception:
            return None

    def apres_autofocus(self, position: float, filtre: str = "") -> None:
        t = self._temperature()
        if t is None:
            return
        self.reference = (t, float(position))
        self.modele.ajouter(t, position, filtre)

    def avant_pose(self) -> int:
        """Renvoie le déplacement appliqué (pas), 0 sinon."""
        t = self._temperature()
        pente = self.modele.pente()
        if t is None or pente is None:
            return 0
        if self.reference is None:
            self.reference = (t, float(self.focuser.position()))
            return 0
        t_ref, pos_ref = self.reference
        if abs(t - t_ref) < self.seuil_c:
            return 0
        cible = int(round(pos_ref + pente[0] * (t - t_ref)))
        delta = cible - int(self.focuser.position())
        if abs(delta) < self.pas_min:
            return 0
        self.focuser.aller_a(cible)
        attendre = getattr(self.focuser, "attendre", None)
        if attendre:
            attendre(30.0)
        self.corrections += 1
        return delta
