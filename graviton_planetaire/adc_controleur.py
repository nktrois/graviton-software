"""Contrôleur automatique de l'ADC Omegon motorisé (boucle fermée `adc.py` + neutre auto).

Conforme à `docs/PROPOSITION_ADC.md` :
- Pré-réglage analytique selon la hauteur `h` et l'angle parallactique `q`,
- Boucle fermée sur `adc.mesurer_dispersion(img)` en planétaire couleur (`UV/IR-Cut`),
- Retour automatique au neutre optique (`Hall`) pour le ciel profond et le proche IR (`IR685`, `CH4`),
- Gestion des pannes sans arrêter la nuit : tentative de retour neutre ; si neutre confirmé, les cibles
  ciel profond / IR continuent normalement et seules les cibles planétaire couleur sont ignorées.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional

import numpy as np

from .adc import MesureADC, mesurer_dispersion


@dataclass
class ResultatADC:
    statut: str                       # "neutre", "optimal", "partiel", "repli_neutre", "panne"
    cible_autorisee: bool
    theta1_deg: float
    theta2_deg: float
    dispersion_finale_px: Optional[float] = None
    iterations: int = 0
    detail: str = ""


def pre_reglage_analytique(
    hauteur_deg: float,
    angle_parallactique_deg: float,
    *,
    dispersion_max_px: float = 4.0,
    coeff_prismes_px_par_cos: float = 5.0,
    course_max_deg: float = 45.0,
) -> tuple[float, float]:
    """Calcule le pré-réglage `(theta1_deg, theta2_deg)` des deux leviers autour de la direction `q`.

    Modèle géométrique de `PROPOSITION_ADC.md` § 3 :
      D_vec = 2 * d0 * cos(alpha) * (cos(phi), sin(phi))
    avec `phi = (theta1 + theta2) / 2` (orientation) et `alpha = (theta1 - theta2) / 2` (ouverture,
    `alpha = 90°` correspondant au neutre optique).
    """
    h = max(10.0, min(89.5, float(hauteur_deg)))
    disp_cible = min(dispersion_max_px, 0.9 / math.tan(math.radians(h)))
    ratio = max(0.0, min(1.0, disp_cible / max(1e-6, float(coeff_prismes_px_par_cos))))
    # Neutre : alpha = 90° (cos(90°) = 0). Plus disp_cible est grand, plus alpha diminue vers (90 - course_max).
    alpha_deg = max(90.0 - float(course_max_deg), math.degrees(math.acos(ratio)))
    phi_deg = float(angle_parallactique_deg)
    return phi_deg + alpha_deg, phi_deg - alpha_deg


class ADCSimule:
    """ADC motorisé 2 leviers simulé (2 × 28BYJ-48 + capteurs Hall neutre, zéro matériel réel)."""

    def __init__(
        self,
        *,
        amplitude_prisme_px: float = 2.2,
        en_panne: bool = False,
        panne_neutre: bool = False,
    ):
        self.amplitude_prisme_px = float(amplitude_prisme_px)
        self.en_panne = bool(en_panne)
        self.panne_neutre = bool(panne_neutre)
        self.theta1_deg: float = 90.0
        self.theta2_deg: float = -90.0
        self.neutre_confirme: bool = True

    def vecteur_prisme_px(self) -> tuple[float, float]:
        t1 = math.radians(self.theta1_deg)
        t2 = math.radians(self.theta2_deg)
        dx = self.amplitude_prisme_px * (math.cos(t1) + math.cos(t2))
        dy = self.amplitude_prisme_px * (math.sin(t1) + math.sin(t2))
        return dx, dy

    def aller_neutre(self) -> bool:
        if self.panne_neutre:
            self.neutre_confirme = False
            raise IOError("Capteur Hall neutre ADC non atteint")
        self.theta1_deg = 90.0
        self.theta2_deg = -90.0
        self.neutre_confirme = True
        return True

    def positionner(self, theta1_deg: float, theta2_deg: float) -> None:
        if self.en_panne:
            raise IOError("Moteur ADC en défaut")
        self.theta1_deg = float(theta1_deg)
        self.theta2_deg = float(theta2_deg)
        dx, dy = self.vecteur_prisme_px()
        self.neutre_confirme = math.hypot(dx, dy) < 1e-3


class ControleurADC:
    """Pilote déterministe de l'ADC (neutre auto en CP/IR, boucle fermée en planétaire couleur)."""

    def __init__(
        self,
        adc: ADCSimule,
        *,
        seuil_optimal_px: float = 0.35,
        max_iterations: int = 8,
        gain_boucle: float = 0.75,
    ):
        self.adc = adc
        self.seuil_optimal_px = float(seuil_optimal_px)
        self.max_iterations = max(1, int(max_iterations))
        self.gain_boucle = float(gain_boucle)

    @staticmethod
    def doit_etre_neutre(type_cible: str, filtre: str = "") -> bool:
        tc = (type_cible or "").strip().lower()
        flt = (filtre or "").strip().upper()
        if "plan" not in tc:
            return True
        if "UV/IR" in flt or "IR-CUT" in flt or "IRCUT" in flt or "LUMINANCE" in flt:
            return False
        if any(k in flt for k in ("IR685", "IR742", "IR850", "IR890", "CH4", "889", "DARK", "IR-PASS", "IRPASS")):
            return True
        return False

    def preparer_pour_cible(
        self,
        type_cible: str,
        filtre: str,
        hauteur_deg: float,
        angle_parallactique_deg: float,
        *,
        capture_fn: Optional[Callable[[], np.ndarray]] = None,
        journal=None,
    ) -> ResultatADC:
        neutre_requis = self.doit_etre_neutre(type_cible, filtre)

        if neutre_requis:
            try:
                self.adc.aller_neutre()
                if journal is not None:
                    journal.evenement("adc", f"retour neutre optique ({type_cible} / {filtre})")
                return ResultatADC(
                    statut="neutre",
                    cible_autorisee=True,
                    theta1_deg=self.adc.theta1_deg,
                    theta2_deg=self.adc.theta2_deg,
                    detail="neutre optique confirmé",
                )
            except Exception as exc:
                if journal is not None:
                    journal.evenement("adc", f"échec retour neutre ADC : {exc}")
                return ResultatADC(
                    statut="panne",
                    cible_autorisee=False,
                    theta1_deg=self.adc.theta1_deg,
                    theta2_deg=self.adc.theta2_deg,
                    detail=f"panne ADC (neutre non confirmé : {exc})",
                )

        # Planétaire couleur : pré-réglage analytique puis boucle fermée sur `mesurer_dispersion`
        try:
            t1, t2 = pre_reglage_analytique(hauteur_deg, angle_parallactique_deg)
            self.adc.positionner(t1, t2)
            disp_px: Optional[float] = None
            it = 0
            if capture_fn is not None:
                for it in range(1, self.max_iterations + 1):
                    img = capture_fn()
                    mes: MesureADC = mesurer_dispersion(img)
                    disp_px = float(mes.dispersion_px)
                    if mes.qualite == "Optimal" or disp_px < self.seuil_optimal_px:
                        if journal is not None:
                            journal.evenement("adc", f"ADC optimal en {it} itérations ({disp_px:.2f} px)")
                        return ResultatADC(
                            statut="optimal",
                            cible_autorisee=True,
                            theta1_deg=self.adc.theta1_deg,
                            theta2_deg=self.adc.theta2_deg,
                            dispersion_finale_px=disp_px,
                            iterations=it,
                            detail=f"dispersion réduite à {disp_px:.2f} px",
                        )
                    # Mise à jour vectorielle du couple de prismes pour annuler (dx_rb, dy_rb)
                    px_cur, py_cur = self.adc.vecteur_prisme_px()
                    px_cible = px_cur - self.gain_boucle * mes.dx_rb
                    py_cible = py_cur - self.gain_boucle * mes.dy_rb
                    amp_cible = math.hypot(px_cible, py_cible)
                    max_amp = 2.0 * self.adc.amplitude_prisme_px
                    ratio = max(0.0, min(1.0, amp_cible / max(1e-6, max_amp)))
                    phi_new = math.degrees(math.atan2(py_cible, px_cible))
                    alpha_new = math.degrees(math.acos(ratio))
                    self.adc.positionner(phi_new + alpha_new, phi_new - alpha_new)

            return ResultatADC(
                statut="optimal" if (disp_px is not None and disp_px < self.seuil_optimal_px) else "partiel",
                cible_autorisee=True,
                theta1_deg=self.adc.theta1_deg,
                theta2_deg=self.adc.theta2_deg,
                dispersion_finale_px=disp_px,
                iterations=it,
                detail="pré-réglage analytique / boucle fermée terminée",
            )
        except Exception as exc:
            # Gestion de panne sans arrêter la nuit : tentative de repli neutre
            try:
                self.adc.aller_neutre()
                if journal is not None:
                    journal.evenement("adc", f"panne ADC ({exc}) -> repli neutre OK, cible planétaire couleur sautée")
                return ResultatADC(
                    statut="repli_neutre",
                    cible_autorisee=False,
                    theta1_deg=self.adc.theta1_deg,
                    theta2_deg=self.adc.theta2_deg,
                    detail=f"repli neutre après panne ({exc})",
                )
            except Exception as exc2:
                if journal is not None:
                    journal.evenement("adc", f"panne ADC critique ({exc} / {exc2})")
                return ResultatADC(
                    statut="panne",
                    cible_autorisee=False,
                    theta1_deg=self.adc.theta1_deg,
                    theta2_deg=self.adc.theta2_deg,
                    detail=f"panne ADC sans neutre ({exc} / {exc2})",
                )
