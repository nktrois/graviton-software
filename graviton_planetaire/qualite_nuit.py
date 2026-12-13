"""Qualité de chaque pose, empilement en direct et seeing planétaire.

- Qualité d'une pose de ciel profond : nombre d'étoiles détectées, finesse (HFR), fond du ciel. Les
  premières bonnes poses servent de référence ; une pose qui perd la moitié de ses étoiles est notée
  « nuages », une pose aux étoiles 30 % plus grosses « floue ». Ce n'est qu'une indication : la
  séquence continue (le suivi tient même sous les nuages), mais l'empilement en direct laisse ces
  poses de côté.
- Empilement en direct : moyenne des poses alignées, avec rejet des valeurs aberrantes dès que la
  pile a assez de poses (Welford : moyenne et dispersion tenues à jour sans garder les poses).
- Seeing planétaire : netteté des détails du disque, image après image, ramenée à 100 pour la
  meilleure vue jusqu'ici.
"""

import time
from dataclasses import dataclass

import numpy as np

from .astrometrie import detecter_etoiles
from .ciel_profond import hfr_etoiles
from .nettete import nettete, zone_planete


@dataclass
class QualitePose:
    etoiles: int
    hfr: float
    fond: float
    note: str              # « bonne », « floue », « nuages », « référence »

    @property
    def a_empiler(self) -> bool:
        return self.note != "nuages"

    def texte(self) -> str:
        hfr = f"{self.hfr:.2f} px" if np.isfinite(self.hfr) else "—"
        return f"{self.note} · {self.etoiles} étoiles · HFR {hfr} · fond {self.fond:.0f}"


class SuiviQualite:
    def __init__(self, seuil_nuages: float = 0.5, seuil_flou: float = 1.3, poses_reference: int = 3):
        self.seuil_nuages, self.seuil_flou = seuil_nuages, seuil_flou
        self.poses_reference = poses_reference
        self._ref = []                      # (étoiles, hfr, éclat) des premières bonnes poses
        self.historique = []

    def reinitialiser(self) -> None:
        """Après un autofocus, un retournement ou un changement de filtre : nouvelle référence."""
        self._ref = []

    def evaluer(self, im: np.ndarray) -> QualitePose:
        etoiles = detecter_etoiles(im, seuil_sigma=5.0, max_etoiles=300)
        n = len(etoiles)
        # Éclat des étoiles les plus brillantes : un voile les atténue même quand on les détecte encore.
        eclat = float(np.median(sorted((e[2] for e in etoiles), reverse=True)[:10])) if etoiles else 0.0
        hfr, n_hfr = hfr_etoiles(im)
        if n_hfr < 3:
            hfr = float("nan")
        fond = float(np.median(im))
        if len(self._ref) < self.poses_reference:
            if n >= 5 and np.isfinite(hfr):
                self._ref.append((n, hfr, eclat))
            note = "référence"
        else:
            n_ref = float(np.median([r[0] for r in self._ref]))
            hfr_ref = float(np.median([r[1] for r in self._ref]))
            eclat_ref = float(np.median([r[2] for r in self._ref]))
            if n < self.seuil_nuages * n_ref or eclat < self.seuil_nuages * eclat_ref:
                note = "nuages"
            elif np.isfinite(hfr) and hfr > self.seuil_flou * hfr_ref:
                note = "floue"
            else:
                note = "bonne"
        q = QualitePose(n, hfr, fond, note)
        self.historique.append(q)
        return q


class EmpilementDirect:
    """Pile mise à jour pose après pose. `image()` renvoie la pile courante (float32)."""

    def __init__(self, kappa: float = 3.0, poses_avant_rejet: int = 5):
        self.kappa, self.poses_avant_rejet = kappa, poses_avant_rejet
        self.n = 0
        self._ref_lum = self._suivi = None
        self._moy = self._m2 = None
        self._somme = self._compte = None
        self.ecartees = 0

    def ajouter(self, im: np.ndarray) -> None:
        from .stacking import _aligner_pose, _reference_pose
        f = im.astype(np.float32)
        if self.n == 0:
            self._ref_lum, self._suivi = _reference_pose(f)
            self._moy = np.zeros(f.shape, np.float64)
            self._m2 = np.zeros(f.shape, np.float64)
            self._somme = np.zeros(f.shape, np.float64)
            self._compte = np.zeros(f.shape, np.float64)
        elif f.shape != self._moy.shape:
            self.ecartees += 1
            return
        else:
            f = _aligner_pose(self._suivi, self._ref_lum, f)
        # Rejet : avion ou satellite d'une pose, une fois la dispersion connue.
        if self.n >= self.poses_avant_rejet:
            std = np.sqrt(self._m2 / max(1, self.n - 1))
            garde = np.abs(f - self._moy) <= self.kappa * np.maximum(std, 1e-3)
        else:
            garde = np.ones(f.shape, bool)
        self.n += 1
        d = f - self._moy
        self._moy += d / self.n
        self._m2 += d * (f - self._moy)
        self._somme += np.where(garde, f, 0.0)
        self._compte += garde

    def image(self):
        if self.n == 0:
            return None
        return np.where(self._compte > 0, self._somme / np.maximum(self._compte, 1), self._moy).astype(np.float32)


class Seeing:
    """Netteté des détails du disque planétaire au fil de la capture, en indice 0–100 (100 = meilleure
    image vue jusqu'ici), pour voir les bons moments de la nuit."""

    def __init__(self, tous_les: int = 5):
        self.tous_les = tous_les
        self.mesures = []                  # (t_monotone, netteté brute)
        self._k = 0

    def mesurer(self, im: np.ndarray):
        self._k += 1
        if self._k % self.tous_les:
            return None
        return self.mesurer_maintenant(im)

    def mesurer_maintenant(self, im: np.ndarray):
        z = zone_planete(im)
        if z is None:
            return None
        s = float(nettete(im, z))
        self.mesures.append((time.monotonic(), s))
        return self.indice(s)

    def indice(self, s: float) -> float:
        meilleure = max(m[1] for m in self.mesures)
        return 100.0 * s / max(meilleure, 1e-9)

    def resume(self) -> str:
        if not self.mesures:
            return "pas de mesure"
        v = np.array([m[1] for m in self.mesures])
        return f"seeing : médiane {100 * np.median(v) / v.max():.0f} / 100, {len(v)} mesures"
