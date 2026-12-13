"""Contrôle logiciel de la roue focale 4 positions (Natif / Barlow / Réducteur 0,5× / Libre).

Conforme à `docs/PROPOSITION_ROUE_FOCALE.md` :
- Gestion de 4 positions avec facteur mesuré (ASTAP) et décalage de mise au point (`offset_pas`),
- Recalcul exact de la focale effective et de l'échelle `arcsec/px` après chaque bascule,
- Garde thermique sur l'apprentissage des décalages (même règle `ecart_temp_max_c = 0,5 °C` que la roue à filtres),
- Sélection automatique selon cible/filtre/seeing (Barlow activée uniquement si `valide_sur_ciel = True`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ProfilFocale:
    nom: str
    position: int                     # 0..3
    facteur_mesure: float = 1.0       # 1.0 pour Natif ; calibré par ASTAP pour Barlow / Réducteur
    offset_pas: int = 0               # décalage focuser par rapport à Natif
    valide_sur_ciel: bool = False     # True requis avant usage auto de la Barlow ou du Réducteur


def profils_focale_defaut() -> dict[str, ProfilFocale]:
    """Table par défaut : Natif validé (1,0×), Barlow et Réducteur en attente de validation sur ciel."""
    return {
        "Natif": ProfilFocale("Natif", position=0, facteur_mesure=1.0, offset_pas=0, valide_sur_ciel=True),
        "Barlow": ProfilFocale("Barlow", position=1, facteur_mesure=1.6, offset_pas=0, valide_sur_ciel=False),
        "Reducteur": ProfilFocale("Reducteur", position=2, facteur_mesure=0.72, offset_pas=0, valide_sur_ciel=False),
        "Libre": ProfilFocale("Libre", position=3, facteur_mesure=1.0, offset_pas=0, valide_sur_ciel=False),
    }


def calculer_facteur_paraxial(distance_d_mm: float, focale_lentille_mm: float) -> tuple[float, float]:
    """Retourne `(facteur_K, decalage_foyer_mm)` en optique paraxiale mince.

    - Lentille divergente (Barlow, `focale_lentille_mm < 0`) :
      `M = 1 + d / |f_B|`, recul du foyer `d^2 / (|f_B| + d)`.
    - Lentille convergente (Réducteur, `focale_lentille_mm > 0`, exige `d < f_R`) :
      `R = 1 - d / f_R`, avance du foyer `d^2 / (f_R - d)`.
    """
    d = float(distance_d_mm)
    f = float(focale_lentille_mm)
    if d < 0:
        raise ValueError("La distance lentille-capteur d doit être >= 0.")
    if f == 0:
        raise ValueError("La focale de la lentille ne peut pas être nulle.")
    if f < 0:
        fb = abs(f)
        m = 1.0 + d / fb
        df = (d * d) / (fb + d)
        return m, df
    if d >= f:
        raise ValueError(f"Distance d ({d} mm) >= focale réducteur ({f} mm) : foyer divergent.")
    r = 1.0 - d / f
    df = (d * d) / (f - d)
    return r, df


class RoueFocaleSimulee:
    """Roue focale 4 positions simulée (28BYJ-48 + capteur Hall d'origine, zéro matériel réel)."""

    def __init__(self, positions: tuple[str, ...] = ("Natif", "Barlow", "Reducteur", "Libre"), en_panne: bool = False):
        self._positions = tuple(positions)
        self._index = 0
        self.en_panne = bool(en_panne)
        self.origine_faite = False
        self.historique: list[int] = [0]

    def positions(self) -> list[str]:
        return list(self._positions)

    def position(self) -> int:
        return self._index

    def nom_courant(self) -> str:
        return self._positions[self._index]

    def origine_hall(self) -> bool:
        if self.en_panne:
            raise IOError("Capteur Hall roue focale non atteint dans le délai")
        self._index = 0
        self.origine_faite = True
        self.historique.append(0)
        return True

    def aller_a(self, index: int) -> None:
        if self.en_panne:
            raise IOError("Moteur roue focale en défaut")
        if not (0 <= index < len(self._positions)):
            raise ValueError(f"Position roue focale hors bornes : {index}")
        self._index = int(index)
        self.historique.append(self._index)


class GestRoueFocale:
    """Gestionnaire de la roue focale (profils, focale effective, échelle, garde thermique)."""

    def __init__(
        self,
        roue: RoueFocaleSimulee,
        profils: Optional[dict[str, ProfilFocale]] = None,
        *,
        focale_native_mm: float = 1800.0,
        pixel_um: float = 2.9,
        ecart_temp_max_c: float = 0.5,
    ):
        self.roue = roue
        self.profils = dict(profils) if profils is not None else profils_focale_defaut()
        self.focale_native_mm = float(focale_native_mm)
        self.pixel_um = float(pixel_um)
        self.ecart_temp_max_c = float(ecart_temp_max_c)

    def profil_courant(self) -> ProfilFocale:
        nom = self.roue.nom_courant()
        return self.profils.get(nom, ProfilFocale(nom, self.roue.position(), 1.0, 0, True))

    def focale_effective_mm(self) -> float:
        return self.focale_native_mm * float(self.profil_courant().facteur_mesure)

    def echelle_arcsec_px(self) -> float:
        """Échelle angulaire recalculée dynamiquement après bascule (arcsec/pixel)."""
        return 206.264806 * self.pixel_um / self.focale_effective_mm()

    def changer(self, nom: str, focuser=None) -> ProfilFocale:
        if nom not in self.profils:
            raise KeyError(f"Position focale inconnue : {nom!r}")
        ancien = self.profil_courant()
        cible = self.profils[nom]
        self.roue.aller_a(cible.position)
        delta_pas = int(cible.offset_pas) - int(ancien.offset_pas)
        if focuser is not None and delta_pas != 0:
            pos_act = int(focuser.position())
            if hasattr(focuser, "aller_a"):
                focuser.aller_a(pos_act + delta_pas)
                if hasattr(focuser, "attendre"):
                    focuser.attendre()
        return cible

    def choisir_position(self, type_cible: str, filtre: str = "", seeing_bon: bool = False) -> str:
        """Sélectionne automatiquement Natif / Barlow / Réducteur selon cible, filtre et validation ciel."""
        tc = (type_cible or "").strip().lower()
        flt = (filtre or "").strip().upper()
        if any(k in tc for k in ("galax", "neb")):
            p_red = self.profils.get("Reducteur")
            if p_red and p_red.valide_sur_ciel:
                return "Reducteur"
            return "Natif"
        if "plan" in tc:
            if "CH4" in flt:
                return "Natif"
            if seeing_bon:
                p_bar = self.profils.get("Barlow")
                if p_bar and p_bar.valide_sur_ciel:
                    return "Barlow"
            return "Natif"
        return "Natif"

    def apprendre_offset(
        self,
        nom: str,
        pos_focuser: int,
        pos_ref_natif: int,
        *,
        temperature_c: Optional[float] = None,
        temp_ref_c: Optional[float] = None,
    ) -> tuple[bool, str]:
        """Enregistre `offset_pas` sous garde thermique (`|T - T_ref| <= ecart_temp_max_c`)."""
        if nom not in self.profils:
            return False, f"position inconnue : {nom}"
        if temperature_c is not None and temp_ref_c is not None:
            ecart = abs(float(temperature_c) - float(temp_ref_c))
            if ecart > self.ecart_temp_max_c:
                return False, f"dérive thermique trop forte ({ecart:.2f} °C > {self.ecart_temp_max_c:.2f} °C)"
            self.profils[nom].offset_pas = int(pos_focuser) - int(pos_ref_natif)
            return True, f"offset {nom} = {self.profils[nom].offset_pas} pas (ΔT = {ecart:.2f} °C)"
        self.profils[nom].offset_pas = int(pos_focuser) - int(pos_ref_natif)
        return True, f"offset {nom} = {self.profils[nom].offset_pas} pas (avertissement : température inconnue)"
