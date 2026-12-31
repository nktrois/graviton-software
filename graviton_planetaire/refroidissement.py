"""Refroidissement d'une caméra refroidie (ASI294MC Pro…) : descente et remontée par paliers.

Descendre d'un coup de 25 °C fait condenser l'humidité sur la fenêtre du capteur ; couper le
refroidissement à froid fait l'inverse au réchauffage. La caméra régule elle-même sur une consigne : on
déplace cette consigne d'un palier (2 °C par défaut) chaque minute, jusqu'à la température voulue, ou
jusqu'à l'ambiante avant d'éteindre. `tic()` est appelé régulièrement par l'interface.
"""

import time


class RampeRefroidissement:
    def __init__(self, camera, pas_c: float = 2.0, intervalle_s: float = 60.0, horloge=time.monotonic):
        self.camera = camera
        self.pas_c, self.intervalle_s = pas_c, intervalle_s
        self.horloge = horloge
        self.mode = "arret"            # "descente", "stable", "remontee", "arret"
        self.consigne_finale = None
        self.consigne = None
        self._dernier = None

    def _temperature(self):
        try:
            return self.camera.refroidissement()["temperature"]
        except Exception:
            return None

    def refroidir(self, consigne_c: float) -> None:
        t = self._temperature()
        self.consigne_finale = float(consigne_c)
        self.consigne = t if t is not None else self.consigne_finale
        self.mode = "descente"
        self._dernier = None
        self.tic()

    def rechauffer(self, ambiante_c: float = None) -> None:
        """Remonte doucement vers l'ambiante (température au moment du lancement, ou 15 °C), puis coupe."""
        etat = self.camera.refroidissement()
        self.consigne = etat["consigne"] if etat["actif"] else etat["temperature"]
        self.consigne_finale = ambiante_c if ambiante_c is not None else max(15.0, etat["temperature"])
        self.mode = "remontee"
        self._dernier = None
        self.tic()

    def tic(self) -> str:
        if self.mode in ("arret", "stable"):
            return self.mode
        maintenant = self.horloge()
        if self._dernier is not None and maintenant - self._dernier < self.intervalle_s:
            return self.mode
        self._dernier = maintenant
        if self.mode == "descente":
            self.consigne = max(self.consigne_finale, self.consigne - self.pas_c)
            self.camera.regler_refroidissement(True, self.consigne)
            if self.consigne <= self.consigne_finale:
                self.mode = "stable"
        elif self.mode == "remontee":
            self.consigne = min(self.consigne_finale, self.consigne + self.pas_c)
            if self.consigne >= self.consigne_finale:
                self.camera.regler_refroidissement(False)
                self.mode = "arret"
            else:
                self.camera.regler_refroidissement(True, self.consigne)
        return self.mode

    def texte(self) -> str:
        try:
            e = self.camera.refroidissement()
        except Exception:
            return "refroidissement indisponible"
        etat = {"descente": "descente", "stable": "à la consigne", "remontee": "remontée avant arrêt",
                "arret": "arrêté"}[self.mode]
        cons = f", consigne {self.consigne:.0f} °C" if self.consigne is not None and self.mode != "arret" else ""
        return f"Capteur {e['temperature']:.1f} °C, puissance {e['puissance']:.0f} %{cons} — {etat}"
