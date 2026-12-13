"""Client série Python et simulateur du nœud Environnement / Anti-buée / MLX90614.

Aligné sur `firmware/environnement/environnement_logique.h` (`9600` bauds, trames `:<CMD>#`) :
- `:ENV#`  -> télémétrie complète (températures, point de rosée, PWM, état ciel, pluie, batterie, défaut)
- `:SKY#`  -> résumé rapide ciel / pluie / inclinaison
- `:MPU#`  -> garde-fou indépendant MPU6050 (inclinaison, vibration g, tube sous horizon, vent, parc)
- `:DEWA#` / `:DEWM<0..100>#` / `:DEW0#` -> pilotage anti-buée (toujours borné par coupure 35 °C et défaut)
- `:ENVR#` -> réarmement défaut électrique si alimentation redevenue saine
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from .client_train_optique import TransportFn, parse_trame_kv


NOMS_ETAT_CIEL = {
    0: "CLAIR",
    1: "VOILE",
    2: "COUVERT",
    3: "PLUIE",
    4: "INCONNU",
}


@dataclass
class TelemetrieEnvironnement:
    t_amb_c: float
    humidite_pct: float
    t_rosee_c: float
    t_tube_c: float
    delta_t_ciel_c: float
    pwm_pct: int
    mode_repli_sonde: bool
    coupure_surchauffe: bool
    code_ciel: int
    etat_ciel: str
    pluie_detectee: bool
    tension_batt_v: float
    courant_chauff_ma: float
    defaut_electrique: bool


@dataclass
class ResumeCiel:
    code_ciel: int
    etat_ciel: str
    delta_t_ciel_c: float
    pluie_detectee: bool
    inclinaison_deg: float
    defaut_electrique: bool


@dataclass
class EtatMpu6050:
    mpu_ok: bool
    inclinaison_deg: float
    vibration_g: float
    tube_sous_horizon: bool
    alerte_vent: bool
    parc_confirme: bool


def calculer_point_de_rosee_c(t_amb_c: float, humidite_pct: float) -> float:
    """Formule de Magnus-Tetens identique au firmware C++."""
    rh = max(1.0, min(100.0, float(humidite_pct)))
    a, b = 17.625, 243.04
    gamma = math.log(rh / 100.0) + (a * float(t_amb_c)) / (b + float(t_amb_c))
    return (b * gamma) / (a - gamma)


class ClientEnvironnementSerie:
    """Client série déterministe pour le nœud ESP32-C6 `firmware/environnement/`."""

    def __init__(self, transport: TransportFn):
        self._transport = transport

    def envoyer(self, cmd: str) -> dict[str, int]:
        trame = cmd.strip()
        if not trame.startswith(":"):
            trame = ":" + trame
        if not trame.endswith("#"):
            trame = trame + "#"
        return parse_trame_kv(self._transport(trame))

    def lire_telemetrie(self) -> TelemetrieEnvironnement:
        d = self.envoyer(":ENV#")
        code_ciel = int(d["CIEL"])
        return TelemetrieEnvironnement(
            t_amb_c=int(d["TAMB"]) / 10.0,
            humidite_pct=int(d["RH"]) / 10.0,
            t_rosee_c=int(d["TROSEE"]) / 10.0,
            t_tube_c=int(d["TTUBE"]) / 10.0,
            delta_t_ciel_c=int(d["DT"]) / 10.0,
            pwm_pct=int(d["PWM"]),
            mode_repli_sonde=bool(d["REPLI"]),
            coupure_surchauffe=bool(d["SURCH"]),
            code_ciel=code_ciel,
            etat_ciel=NOMS_ETAT_CIEL.get(code_ciel, "INCONNU"),
            pluie_detectee=bool(d["PLUIE"]),
            tension_batt_v=int(d["VBATT"]) / 100.0,
            courant_chauff_ma=float(d["MA"]),
            defaut_electrique=bool(d["DEF"]),
        )

    def lire_ciel(self) -> ResumeCiel:
        d = self.envoyer(":SKY#")
        code_ciel = int(d["CIEL"])
        return ResumeCiel(
            code_ciel=code_ciel,
            etat_ciel=NOMS_ETAT_CIEL.get(code_ciel, "INCONNU"),
            delta_t_ciel_c=int(d["DT"]) / 10.0,
            pluie_detectee=bool(d["PLUIE"]),
            inclinaison_deg=int(d["TILT"]) / 10.0,
            defaut_electrique=bool(d["DEF"]),
        )

    def lire_mpu(self) -> EtatMpu6050:
        d = self.envoyer(":MPU#")
        return EtatMpu6050(
            mpu_ok=bool(d["OK"]),
            inclinaison_deg=int(d["TILT"]) / 10.0,
            vibration_g=int(d["VIB"]) / 1000.0,
            tube_sous_horizon=bool(d["SOUS_HORIZ"]),
            alerte_vent=bool(d["VENT"]),
            parc_confirme=bool(d["PARC"]),
        )

    def mode_auto(self) -> None:
        self.envoyer(":DEWA#")

    def couper_chauffage(self) -> None:
        self.envoyer(":DEW0#")

    def regler_pwm_manuel(self, pct: int) -> None:
        if not (0 <= int(pct) <= 100):
            raise ValueError(f"PWM anti-buée hors bornes (0..100) : {pct}")
        self.envoyer(f":DEWM{int(pct)}#")

    def rearmer(self) -> bool:
        self.envoyer(":ENVR#")
        return True

    # --- Aides haut niveau pour intégration pilote automatique ---

    def pluie_detectee(self) -> bool:
        return self.lire_ciel().pluie_detectee

    def ciel_exploitable(self) -> bool:
        r = self.lire_ciel()
        return (not r.pluie_detectee) and (not r.defaut_electrique) and (r.etat_ciel in ("CLAIR", "VOILE"))


class StationEnvironnementSimulee:
    """Simulateur fidèle à `firmware/environnement/environnement_logique.h` (tests PC, zéro matériel)."""

    TEMP_COUPURE_C = 35.0
    PWM_REPLI_PCT = 20
    MARGE_CIBLE_C = 3.0
    BANDE_PROP_C = 4.0
    BATT_MIN_V = 11.2
    COURANT_MAX_MA = 2200.0
    SEUIL_CLAIR_C = 18.0
    SEUIL_COUVERT_C = 8.0
    HYSTERESIS_C = 2.0
    MPU_HORIZON_MIN_DEG = -2.0
    MPU_PARC_ANGLE_DEG = 45.0
    MPU_PARC_TOL_DEG = 5.0
    MPU_VIB_ALERTE_G = 0.12

    def __init__(
        self,
        *,
        t_amb_c: float = 10.0,
        humidite_pct: float = 80.0,
        t_tube_c: float = 7.7,
        t_ciel_ir_c: float = -12.0,
        pluie: bool = False,
        inclinaison_deg: float = 42.5,
        vibration_g: float = 0.01,
        tension_batt_v: float = 12.8,
        courant_chauff_ma: float = 850.0,
        sht41_ok: bool = True,
        ds18b20_ok: bool = True,
        mlx_ok: bool = True,
        mpu_ok: bool = True,
        ina_ok: bool = True,
    ):
        self.t_amb_c = float(t_amb_c)
        self.humidite_pct = float(humidite_pct)
        self.t_tube_c = float(t_tube_c)
        self.t_ciel_ir_c = float(t_ciel_ir_c)
        self.pluie = bool(pluie)
        self.inclinaison_deg = float(inclinaison_deg)
        self.vibration_g = float(vibration_g)
        self.tension_batt_v = float(tension_batt_v)
        self.courant_chauff_ma = float(courant_chauff_ma)
        self.sht41_ok = bool(sht41_ok)
        self.ds18b20_ok = bool(ds18b20_ok)
        self.mlx_ok = bool(mlx_ok)
        self.mpu_ok = bool(mpu_ok)
        self.ina_ok = bool(ina_ok)

        self.mode = "AUTO"
        self.pwm_manuel = 0
        self.code_ciel = 4
        self.defaut_electrique = False
        self.batterie_faible = False
        self.tube_sous_horizon = False
        self.parc_confirme_mpu = False
        self.alerte_vent = False
        self.t_rosee_c = 0.0
        self.delta_t_ciel_c = 0.0
        self.pwm_effectif = 0
        self.mode_repli_sonde = False
        self.coupure_surchauffe = False
        self.mettre_a_jour()

    def mettre_a_jour(self) -> None:
        if (not self.ina_ok) or self.courant_chauff_ma > self.COURANT_MAX_MA:
            self.defaut_electrique = True
        self.batterie_faible = self.ina_ok and (self.tension_batt_v < self.BATT_MIN_V)

        if self.sht41_ok:
            self.t_rosee_c = calculer_point_de_rosee_c(self.t_amb_c, self.humidite_pct)
        if self.mlx_ok:
            self.delta_t_ciel_c = self.t_amb_c - self.t_ciel_ir_c

        if self.mpu_ok:
            self.tube_sous_horizon = self.inclinaison_deg < self.MPU_HORIZON_MIN_DEG
            self.parc_confirme_mpu = abs(self.inclinaison_deg - self.MPU_PARC_ANGLE_DEG) <= self.MPU_PARC_TOL_DEG
            self.alerte_vent = self.vibration_g >= self.MPU_VIB_ALERTE_G
        else:
            self.tube_sous_horizon = False
            self.parc_confirme_mpu = False
            self.alerte_vent = False

        # Classification ciel avec hystérésis
        if self.pluie:
            self.code_ciel = 3
        elif not self.mlx_ok:
            self.code_ciel = 4
        elif self.code_ciel == 0:
            if self.delta_t_ciel_c < self.SEUIL_CLAIR_C - self.HYSTERESIS_C:
                self.code_ciel = 2 if self.delta_t_ciel_c <= self.SEUIL_COUVERT_C else 1
        elif self.code_ciel == 2:
            if self.delta_t_ciel_c > self.SEUIL_COUVERT_C + self.HYSTERESIS_C:
                self.code_ciel = 0 if self.delta_t_ciel_c >= self.SEUIL_CLAIR_C else 1
        else:
            if self.delta_t_ciel_c >= self.SEUIL_CLAIR_C:
                self.code_ciel = 0
            elif self.delta_t_ciel_c <= self.SEUIL_COUVERT_C:
                self.code_ciel = 2
            else:
                self.code_ciel = 1

        self.coupure_surchauffe = self.ds18b20_ok and (self.t_tube_c >= self.TEMP_COUPURE_C)
        self.mode_repli_sonde = False

        if (
            self.defaut_electrique
            or self.batterie_faible
            or self.pluie
            or self.coupure_surchauffe
            or self.mode == "ARRET"
        ):
            self.pwm_effectif = 0
            return

        if self.mode == "MANUEL":
            self.pwm_effectif = max(0, min(100, int(self.pwm_manuel)))
            return

        if (not self.ds18b20_ok) or (not self.sht41_ok):
            self.mode_repli_sonde = True
            self.pwm_effectif = self.PWM_REPLI_PCT
            return

        deficit = (self.t_rosee_c + self.MARGE_CIBLE_C) - self.t_tube_c
        if deficit <= 0.0:
            self.pwm_effectif = 0
        elif deficit >= self.BANDE_PROP_C:
            self.pwm_effectif = 100
        else:
            self.pwm_effectif = int(round((deficit / self.BANDE_PROP_C) * 100.0))

    def traiter_commande(self, trame: str) -> str:
        self.mettre_a_jour()
        cmd = trame.strip()
        if cmd.startswith(":"):
            cmd = cmd[1:]
        if cmd.endswith("#"):
            cmd = cmd[:-1]

        if cmd == "ENV":
            return (
                f"OK TAMB={round(self.t_amb_c * 10)} RH={round(self.humidite_pct * 10)} "
                f"TROSEE={round(self.t_rosee_c * 10)} TTUBE={round(self.t_tube_c * 10)} "
                f"DT={round(self.delta_t_ciel_c * 10)} PWM={self.pwm_effectif} "
                f"REPLI={int(self.mode_repli_sonde)} SURCH={int(self.coupure_surchauffe)} "
                f"CIEL={self.code_ciel} PLUIE={int(self.pluie)} "
                f"VBATT={round(self.tension_batt_v * 100)} MA={round(self.courant_chauff_ma)} "
                f"DEF={int(self.defaut_electrique or self.batterie_faible)}#"
            )
        if cmd == "SKY":
            return (
                f"OK CIEL={self.code_ciel} DT={round(self.delta_t_ciel_c * 10)} "
                f"PLUIE={int(self.pluie)} TILT={round(self.inclinaison_deg * 10)} "
                f"DEF={int(self.defaut_electrique or self.batterie_faible)}#"
            )
        if cmd == "MPU":
            return (
                f"OK OK={int(self.mpu_ok)} TILT={round(self.inclinaison_deg * 10)} "
                f"VIB={round(self.vibration_g * 1000)} SOUS_HORIZ={int(self.tube_sous_horizon)} "
                f"VENT={int(self.alerte_vent)} PARC={int(self.parc_confirme_mpu)}#"
            )
        if cmd == "ENVR":
            if (not self.ina_ok) or self.courant_chauff_ma > self.COURANT_MAX_MA or self.tension_batt_v < self.BATT_MIN_V:
                return "ERR#"
            self.defaut_electrique = False
            self.batterie_faible = False
            self.mettre_a_jour()
            return "OK#"
        if cmd == "DEWA":
            self.mode = "AUTO"
            self.mettre_a_jour()
            return "OK#"
        if cmd == "DEW0":
            self.mode = "ARRET"
            self.mettre_a_jour()
            return "OK#"
        if cmd.startswith("DEWM"):
            try:
                pct = int(cmd[4:])
            except ValueError:
                return "ERR_FMT#"
            if pct < 0 or pct > 100:
                return "ERR_RANGE#"
            self.mode = "MANUEL"
            self.pwm_manuel = pct
            self.mettre_a_jour()
            return "OK#"
        return "ERR_CMD#"
