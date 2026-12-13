"""Clients série Python et simulateurs des nœuds ESP32-C6 du train optique et du Flip-Flat MF90.

Protocole série 9600 bauds (trames `:<CMD>#`) aligné sur les firmwares C++ :
- Nœud `ADC + Roue focale` (`firmware/train_optique/`) :
  `:RFH#`, `:RFG<0..3>#`, `:RFP#`, `:ADH#`, `:ADG<t1_ddeg>,<t2_ddeg>#`, `:ADP#`, `:XTS#`, `:XTR#`.
- Nœud `Roue à filtres 2" (7 pos) + Flip-Flat MF90` (`firmware/roue_2p_flipflat/`) :
  `:FWH#`, `:FWG<0..6>#`, `:FWP#`, `:FFC#`, `:FFO#`, `:FFL<canal>,<pwm>#`, `:FFS#`, `:XFR#`.

Compatibilité `PiloteAutomatique` : `ClientRoue2PFlipFlatSerie` et `FlipFlatMF90Simule` exposent
`fermer_capot()`, `ouvrir_capot()`, `est_ferme()`, `eclairer_pour_filtre(filtre, pwm)`, `eteindre()`
et `lumiere_confirmee()` sans accéder à aucun port série réel en mode test / simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Optional


TransportFn = Callable[[str], str]

CANAL_LED_BLANC = 0
CANAL_LED_IR740 = 1
CANAL_LED_IR880 = 2


def canal_led_pour_filtre(filtre: str) -> int:
    """Choisit le canal LED du Flip-Flat (0=blanc, 1=740 nm, 2=880/890 nm) selon le filtre."""
    flt = (filtre or "").strip().upper()
    if any(k in flt for k in ("CH4", "889", "IR850", "IR890", "880")):
        return CANAL_LED_IR880
    if any(k in flt for k in ("IR685", "IR742", "IR-PASS", "IRPASS", "740")):
        return CANAL_LED_IR740
    return CANAL_LED_BLANC


def parse_trame_kv(reponse: str) -> dict[str, int]:
    """Valide une trame `OK [K=V ...]#` et renvoie le dictionnaire des champs entiers.

    Lève `IOError` sur trame vide, tronquée ou réponse d'erreur (`ERR*#`).
    """
    brute = (reponse or "").strip()
    if not brute or not brute.endswith("#"):
        raise IOError(f"Trame firmware invalide ou incomplète : {reponse!r}")
    corps = brute[:-1].strip()
    if corps.startswith("ERR"):
        raise IOError(f"Erreur firmware : {brute}")
    if corps == "OK":
        return {}
    if not corps.startswith("OK "):
        raise IOError(f"Préfixe de trame inattendu : {brute}")
    champs: dict[str, int] = {}
    for jeton in corps[3:].split():
        if "=" not in jeton:
            raise IOError(f"Champ clé=valeur malformé dans {brute!r}")
        cle, val = jeton.split("=", 1)
        try:
            champs[cle.strip().upper()] = int(val.strip())
        except ValueError as exc:
            raise IOError(f"Valeur entière invalide pour {cle!r} dans {brute!r}") from exc
    return champs


@dataclass
class EtatRoueFocale:
    position: int
    pas: int
    en_mouvement: bool
    homing_ok: bool
    erreur_blocage: bool


@dataclass
class EtatADC:
    theta1_deg: float
    theta2_deg: float
    en_mouvement: bool
    neutre_confirme: bool
    erreur_blocage: bool


@dataclass
class EtatTrainOptiqueGlobal:
    defaut_electrique: bool
    rf_position: int
    rf_erreur: bool
    adc1_deg: float
    adc2_deg: float
    adc_erreur: bool


@dataclass
class EtatRoue2P:
    position: int
    pas: int
    en_mouvement: bool
    homing_ok: bool
    erreur_blocage: bool
    defaut_electrique: bool


@dataclass
class EtatFlipFlat:
    code_etat: int
    capot_confirme_ferme: bool
    erreur_capot: bool
    led_canal: int
    led_pwm: int
    lumiere_confirmee: bool
    defaut_electrique: bool


class ClientTrainOptiqueSerie:
    """Client série déterministe pour le firmware unifié `ADC + Roue focale` (`firmware/train_optique/`)."""

    def __init__(
        self,
        transport: TransportFn,
        *,
        delai_sondage_s: float = 0.0,
        max_sondages: int = 200,
    ):
        self._transport = transport
        self._delai_sondage_s = max(0.0, float(delai_sondage_s))
        self._max_sondages = max(1, int(max_sondages))

    def envoyer(self, cmd: str) -> dict[str, int]:
        trame = cmd.strip()
        if not trame.startswith(":"):
            trame = ":" + trame
        if not trame.endswith("#"):
            trame = trame + "#"
        return parse_trame_kv(self._transport(trame))

    def statut_global(self) -> EtatTrainOptiqueGlobal:
        d = self.envoyer(":XTS#")
        return EtatTrainOptiqueGlobal(
            defaut_electrique=bool(d["DEF"]),
            rf_position=int(d["RF_POS"]),
            rf_erreur=bool(d["RF_ERR"]),
            adc1_deg=int(d["ADC1"]) / 10.0,
            adc2_deg=int(d["ADC2"]) / 10.0,
            adc_erreur=bool(d["ADC_ERR"]),
        )

    def rearmer(self) -> bool:
        self.envoyer(":XTR#")
        return True

    def etat_roue_focale(self) -> EtatRoueFocale:
        d = self.envoyer(":RFP#")
        return EtatRoueFocale(
            position=int(d["POS"]),
            pas=int(d["PAS"]),
            en_mouvement=bool(d["MVT"]),
            homing_ok=bool(d["HOM"]),
            erreur_blocage=bool(d["ERR"]),
        )

    def homing_roue_focale(self, attendre: bool = True) -> EtatRoueFocale:
        self.envoyer(":RFH#")
        return self._attendre_rf() if attendre else self.etat_roue_focale()

    def aller_position_focale(self, index: int, attendre: bool = True) -> EtatRoueFocale:
        if not (0 <= int(index) <= 3):
            raise ValueError(f"Position roue focale hors bornes (0..3) : {index}")
        self.envoyer(f":RFG{int(index)}#")
        return self._attendre_rf() if attendre else self.etat_roue_focale()

    def _attendre_rf(self) -> EtatRoueFocale:
        for _ in range(self._max_sondages):
            st = self.etat_roue_focale()
            if st.erreur_blocage:
                raise IOError("Blocage mécanique roue focale détecté par le firmware")
            if not st.en_mouvement:
                return st
            if self._delai_sondage_s > 0:
                time.sleep(self._delai_sondage_s)
        raise IOError("Délai dépassé en attente de la roue focale")

    def etat_adc(self) -> EtatADC:
        d = self.envoyer(":ADP#")
        return EtatADC(
            theta1_deg=int(d["T1"]) / 10.0,
            theta2_deg=int(d["T2"]) / 10.0,
            en_mouvement=bool(d["MVT"]),
            neutre_confirme=bool(d["NEUTRE"]),
            erreur_blocage=bool(d["ERR"]),
        )

    def homing_adc(self, attendre: bool = True) -> EtatADC:
        self.envoyer(":ADH#")
        return self._attendre_adc() if attendre else self.etat_adc()

    def positionner_adc_deg(self, theta1_deg: float, theta2_deg: float, attendre: bool = True) -> EtatADC:
        t1_ddeg = int(round(float(theta1_deg) * 10.0))
        t2_ddeg = int(round(float(theta2_deg) * 10.0))
        self.envoyer(f":ADG{t1_ddeg},{t2_ddeg}#")
        return self._attendre_adc() if attendre else self.etat_adc()

    def _attendre_adc(self) -> EtatADC:
        for _ in range(self._max_sondages):
            st = self.etat_adc()
            if st.erreur_blocage:
                raise IOError("Blocage mécanique ADC détecté par le firmware")
            if not st.en_mouvement:
                return st
            if self._delai_sondage_s > 0:
                time.sleep(self._delai_sondage_s)
        raise IOError("Délai dépassé en attente de l'ADC")


class ClientRoue2PFlipFlatSerie:
    """Client série déterministe pour `Roue à filtres 2" (7 pos) + Flip-Flat MF90`.

    Expose directement l'interface `flip_flat` attendue par `PiloteAutomatique`.
    """

    def __init__(
        self,
        transport: TransportFn,
        *,
        delai_sondage_s: float = 0.0,
        max_sondages: int = 200,
    ):
        self._transport = transport
        self._delai_sondage_s = max(0.0, float(delai_sondage_s))
        self._max_sondages = max(1, int(max_sondages))

    def envoyer(self, cmd: str) -> dict[str, int]:
        trame = cmd.strip()
        if not trame.startswith(":"):
            trame = ":" + trame
        if not trame.endswith("#"):
            trame = trame + "#"
        return parse_trame_kv(self._transport(trame))

    def rearmer(self) -> bool:
        self.envoyer(":XFR#")
        return True

    def etat_roue_filtres(self) -> EtatRoue2P:
        d = self.envoyer(":FWP#")
        return EtatRoue2P(
            position=int(d["POS"]),
            pas=int(d["PAS"]),
            en_mouvement=bool(d["MVT"]),
            homing_ok=bool(d["HOM"]),
            erreur_blocage=bool(d["ERR"]),
            defaut_electrique=bool(d["DEF"]),
        )

    def homing_roue_filtres(self, attendre: bool = True) -> EtatRoue2P:
        self.envoyer(":FWH#")
        return self._attendre_fw() if attendre else self.etat_roue_filtres()

    def aller_filtre(self, index: int, attendre: bool = True) -> EtatRoue2P:
        if not (0 <= int(index) <= 6):
            raise ValueError(f"Position roue à filtres 2\" hors bornes (0..6) : {index}")
        self.envoyer(f":FWG{int(index)}#")
        return self._attendre_fw() if attendre else self.etat_roue_filtres()

    def _attendre_fw(self) -> EtatRoue2P:
        for _ in range(self._max_sondages):
            st = self.etat_roue_filtres()
            if st.defaut_electrique:
                raise IOError("Défaut électrique verrouillé sur le nœud roue 2\" / Flip-Flat")
            if st.erreur_blocage:
                raise IOError("Blocage mécanique roue à filtres 2\" détecté")
            if not st.en_mouvement:
                return st
            if self._delai_sondage_s > 0:
                time.sleep(self._delai_sondage_s)
        raise IOError("Délai dépassé en attente de la roue à filtres 2\"")

    def etat_flip_flat(self) -> EtatFlipFlat:
        d = self.envoyer(":FFS#")
        return EtatFlipFlat(
            code_etat=int(d["ETAT"]),
            capot_confirme_ferme=bool(d["FERME"]),
            erreur_capot=bool(d["ERR"]),
            led_canal=int(d["CANAL"]),
            led_pwm=int(d["PWM"]),
            lumiere_confirmee=bool(d["LUM"]),
            defaut_electrique=bool(d["DEF"]),
        )

    # --- Interface compatible `PiloteAutomatique.flip_flat` ---

    def est_ferme(self) -> bool:
        st = self.etat_flip_flat()
        return st.capot_confirme_ferme and (not st.erreur_capot) and (not st.defaut_electrique)

    def lumiere_confirmee(self) -> bool:
        st = self.etat_flip_flat()
        return st.lumiere_confirmee and st.led_pwm > 0

    def eteindre(self) -> None:
        self.envoyer(":FFL0,0#")

    def fermer_capot(self) -> bool:
        self.envoyer(":FFC#")
        for _ in range(self._max_sondages):
            st = self.etat_flip_flat()
            if st.defaut_electrique or st.erreur_capot:
                return False
            if st.capot_confirme_ferme and st.code_etat == 2:
                return True
            if self._delai_sondage_s > 0:
                time.sleep(self._delai_sondage_s)
        return False

    def ouvrir_capot(self) -> bool:
        self.envoyer(":FFO#")
        for _ in range(self._max_sondages):
            st = self.etat_flip_flat()
            if st.defaut_electrique or st.erreur_capot:
                return False
            if st.code_etat == 0 and (not st.capot_confirme_ferme):
                return True
            if self._delai_sondage_s > 0:
                time.sleep(self._delai_sondage_s)
        return False

    def eclairer_pour_filtre(self, filtre: str, pwm: int = 180) -> bool:
        if not (0 <= int(pwm) <= 255):
            raise ValueError(f"PWM hors bornes (0..255) : {pwm}")
        if int(pwm) == 0:
            self.eteindre()
            return True
        if not self.est_ferme():
            raise IOError("Éclairage Flip-Flat interdit : capot non confirmé fermé par le capteur Reed")
        canal = canal_led_pour_filtre(filtre)
        self.envoyer(f":FFL{canal},{int(pwm)}#")
        st = self.etat_flip_flat()
        if not st.lumiere_confirmee:
            raise IOError("Panneau flat commandé mais éclairage non confirmé par la photorésistance")
        return True


class NoeudTrainOptiqueSimule:
    """Simulateur de protocole fidèle à `firmware/train_optique/train_optique_logique.h` (tests PC)."""

    def __init__(self, *, defaut_electrique: bool = False, panne_hall_rf: bool = False, panne_hall_adc: bool = False):
        self.defaut_electrique = bool(defaut_electrique)
        self.alim_saine = not self.defaut_electrique
        self.panne_hall_rf = bool(panne_hall_rf)
        self.panne_hall_adc = bool(panne_hall_adc)
        self.rf_pos = 0
        self.rf_pas = 0
        self.rf_homing = False
        self.rf_err = False
        self.adc_homing = False
        self.adc_t1_ddeg = 0
        self.adc_t2_ddeg = 0
        self.adc_err = False

    def traiter_commande(self, trame: str) -> str:
        cmd = trame.strip()
        if cmd.startswith(":"):
            cmd = cmd[1:]
        if cmd.endswith("#"):
            cmd = cmd[:-1]

        if cmd == "XTS":
            return (
                f"OK DEF={int(self.defaut_electrique)} RF_POS={self.rf_pos} "
                f"RF_ERR={int(self.rf_err)} ADC1={self.adc_t1_ddeg} "
                f"ADC2={self.adc_t2_ddeg} ADC_ERR={int(self.adc_err)}#"
            )
        if cmd == "XTR":
            if not self.alim_saine:
                return "ERR#"
            self.defaut_electrique = False
            self.rf_err = False
            self.adc_err = False
            return "OK#"
        if cmd == "RFP":
            return f"OK POS={self.rf_pos} PAS={self.rf_pas} MVT=0 HOM={int(self.rf_homing)} ERR={int(self.rf_err)}#"
        if cmd == "ADP":
            neutre = self.adc_homing and self.adc_t1_ddeg == 0 and self.adc_t2_ddeg == 0
            return f"OK T1={self.adc_t1_ddeg} T2={self.adc_t2_ddeg} MVT=0 NEUTRE={int(neutre)} ERR={int(self.adc_err)}#"
        if self.defaut_electrique:
            return "ERR_DEF#"
        if cmd == "RFH":
            if self.panne_hall_rf:
                self.rf_err = True
                self.rf_homing = False
            else:
                self.rf_pos = 0
                self.rf_pas = 0
                self.rf_homing = True
                self.rf_err = False
            return "OK#"
        if cmd.startswith("RFG"):
            if not self.rf_homing:
                return "ERR_NO_HOME#"
            pos = int(cmd[3:])
            if pos < 0 or pos >= 4:
                return "ERR_RANGE#"
            self.rf_pos = pos
            self.rf_pas = pos * 2560
            return "OK#"
        if cmd == "ADH":
            if self.panne_hall_adc:
                self.adc_err = True
                self.adc_homing = False
            else:
                self.adc_t1_ddeg = 0
                self.adc_t2_ddeg = 0
                self.adc_homing = True
                self.adc_err = False
            return "OK#"
        if cmd.startswith("ADG"):
            if not self.adc_homing:
                return "ERR_NO_HOME#"
            try:
                s1, s2 = cmd[3:].split(",", 1)
                t1, t2 = int(s1), int(s2)
            except ValueError:
                return "ERR_FMT#"
            if t1 < -450 or t1 > 450 or t2 < -450 or t2 > 450:
                return "ERR_RANGE#"
            self.adc_t1_ddeg = t1
            self.adc_t2_ddeg = t2
            return "OK#"
        return "ERR_CMD#"


class FlipFlatMF90Simule:
    """Simulateur du nœud `Roue à filtres 2" (7 pos) + Flip-Flat MF90` (protocole + interface `PiloteAutomatique`)."""

    def __init__(
        self,
        *,
        panne_reed: bool = False,
        panne_photores: bool = False,
        defaut_electrique: bool = False,
    ):
        self.panne_reed = bool(panne_reed)
        self.panne_photores = bool(panne_photores)
        self.defaut_electrique = bool(defaut_electrique)
        self.alim_saine = not self.defaut_electrique

        self.fw_pos = 0
        self.fw_pas = 0
        self.fw_homing = False
        self.fw_err = False

        self.code_etat = 0  # 0=OUVERT, 2=FERME, 4=ERREUR
        self.capot_confirme_ferme = False
        self.erreur_capot = False
        self.led_canal = 0
        self.led_pwm = 0
        self.lumiere_detectee = False
        self.historique_commandes: list[str] = []

    def traiter_commande(self, trame: str) -> str:
        self.historique_commandes.append(trame)
        cmd = trame.strip()
        if cmd.startswith(":"):
            cmd = cmd[1:]
        if cmd.endswith("#"):
            cmd = cmd[:-1]

        if cmd == "FWP":
            return (
                f"OK POS={self.fw_pos} PAS={self.fw_pas} MVT=0 HOM={int(self.fw_homing)} "
                f"ERR={int(self.fw_err)} DEF={int(self.defaut_electrique)}#"
            )
        if cmd == "FFS":
            return (
                f"OK ETAT={self.code_etat} FERME={int(self.capot_confirme_ferme)} "
                f"ERR={int(self.erreur_capot)} CANAL={self.led_canal} PWM={self.led_pwm} "
                f"LUM={int(self.lumiere_detectee)} DEF={int(self.defaut_electrique)}#"
            )
        if cmd == "XFR":
            if not self.alim_saine:
                return "ERR#"
            self.defaut_electrique = False
            self.fw_err = False
            self.erreur_capot = False
            return "OK#"
        if self.defaut_electrique:
            return "ERR_DEF#"
        if cmd == "FWH":
            self.fw_pos = 0
            self.fw_pas = 0
            self.fw_homing = True
            self.fw_err = False
            return "OK#"
        if cmd.startswith("FWG"):
            if not self.fw_homing:
                return "ERR_NO_HOME#"
            pos = int(cmd[3:])
            if pos < 0 or pos >= 7:
                return "ERR_RANGE#"
            self.fw_pos = pos
            self.fw_pas = round(pos * 4000 / 7)
            return "OK#"
        if cmd == "FFC":
            self.led_pwm = 0
            self.lumiere_detectee = False
            if self.panne_reed:
                self.code_etat = 4
                self.capot_confirme_ferme = False
                self.erreur_capot = True
            else:
                self.code_etat = 2
                self.capot_confirme_ferme = True
                self.erreur_capot = False
            return "OK#"
        if cmd == "FFO":
            self.led_pwm = 0
            self.lumiere_detectee = False
            self.code_etat = 0
            self.capot_confirme_ferme = False
            self.erreur_capot = False
            return "OK#"
        if cmd.startswith("FFL"):
            try:
                sc, sp = cmd[3:].split(",", 1)
                canal, pwm = int(sc), int(sp)
            except ValueError:
                return "ERR_FMT#"
            if pwm <= 0:
                self.led_pwm = 0
                self.lumiere_detectee = False
                return "OK#"
            if not self.capot_confirme_ferme:
                self.led_pwm = 0
                self.lumiere_detectee = False
                return "ERR_OUVERT#"
            if canal < 0 or canal > 2 or pwm > 255:
                return "ERR_RANGE#"
            self.led_canal = canal
            self.led_pwm = pwm
            self.lumiere_detectee = not self.panne_photores
            return "OK#"
        return "ERR_CMD#"

    # --- Interface directe compatible `PiloteAutomatique` ---

    def _client(self) -> ClientRoue2PFlipFlatSerie:
        return ClientRoue2PFlipFlatSerie(self.traiter_commande)

    def est_ferme(self) -> bool:
        return self._client().est_ferme()

    def fermer_capot(self) -> bool:
        return self._client().fermer_capot()

    def ouvrir_capot(self) -> bool:
        return self._client().ouvrir_capot()

    def eclairer_pour_filtre(self, filtre: str, pwm: int = 180) -> bool:
        return self._client().eclairer_pour_filtre(filtre, pwm=pwm)

    def eteindre(self) -> None:
        self._client().eteindre()

    def lumiere_confirmee(self) -> bool:
        return self._client().lumiere_confirmee()
