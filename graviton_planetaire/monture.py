"""Monture équatoriale : protocole LX200 (ESP32), simulateur EQ5 et autoguidage planétaire / stellaire."""

import json
import math
import os
import threading
import time

import numpy as np
import serial

CHEMIN_PEC_DEFAUT = os.path.join(os.path.expanduser("~"), ".graviton_planetaire_pec.json")

# Une dent de la roue de 144 dents par tour de vis : la vis fait un tour en 1/144 de jour sidéral.
PERIODE_VIS_EQ5_S = 86164.0905 / 144.0
# NEMA 17 à 200 pas en prise directe : 50 cycles électriques (4 pas complets chacun) par tour de vis.
CYCLES_ELEC_NEMA17 = 50


class Monture:
    # Vitesses de la raquette en multiples de la vitesse sidérale : celles que la monture fait vraiment.
    VITESSES_MANUELLES = (0.5, 2.0, 8.0, 16.0, 64.0, 400.0)
    def position(self) -> tuple[float, float]: ...
    def aller_a(self, ra_deg: float, dec_deg: float) -> None: ...
    def synchroniser(self, ra_deg: float, dec_deg: float) -> None: ...
    def arreter(self) -> None: ...
    def en_mouvement(self) -> bool: ...
    def suivi(self, mode: str) -> None: ...
    def impulsion_guidage(self, direction: str, duree_ms: int) -> None: ...
    def definir_compensation(self, ra_arcsec_s: float, dec_arcsec_s: float) -> None: pass
    def annuler_compensation(self) -> None:
        self.definir_compensation(0.0, 0.0)
    def vitesse_manuelle(self, ra_x_sidereal: float, dec_x_sidereal: float) -> None: ...

    def cote_pilier(self):
        """« ouest » (tube à l'ouest du pilier, avant le méridien), « est » (après retournement),
        ou None si la monture ne sait pas le dire."""
        return None

    @staticmethod
    def coordonnees_depart(longitude_deg: float, moment=None) -> tuple[float, float]:
        """Position de départ (contrepoids en bas, tube vers le pôle) : Déc 90°, AD = TSL + 6 h."""
        from .catalogue_ciel import temps_sideral_local_deg
        return (temps_sideral_local_deg(longitude_deg, moment) + 90.0) % 360.0, 90.0

    def position_depart(self, longitude_deg: float) -> None:
        """Déclare la monture en position de départ."""
        self.synchroniser(*self.coordonnees_depart(longitude_deg))

    def parquer(self, longitude_deg: float) -> bool:
        """Ramène la monture en position de départ. Vrai si elle coupe son suivi seule à l'arrivée ;
        sinon c'est à l'appelant de le couper une fois le GOTO fini."""
        self.aller_a(*self.coordonnees_depart(longitude_deg))
        return False

    def etat_observation(self) -> tuple[int, bool, bool]:
        """Suivi, GOTO et blocage. Cette lecture exige une source connue."""
        raise IOError("télémétrie de suivi non qualifiée")

    def telemetrie(self) -> dict:
        ra, dec = self.position()
        return {"mode_suivi": 1, "en_goto": bool(self.en_mouvement()), "ra_deg": ra, "dec_deg": dec,
                "step_ra": 0, "step_dec": 0, "comp_ra_as": 0.0, "comp_dec_as": 0.0, "rtt_ms": 0.0}
    def fermer(self) -> None: ...

    def attendre(self, delai_max: float = 60.0, pas: float = 0.05) -> None:
        fin = time.monotonic() + delai_max
        while self.en_mouvement():
            if time.monotonic() > fin:
                raise TimeoutError("la monture n'a pas terminé son pointage")
            time.sleep(pas)


def _format_hms(ra_deg: float) -> str:
    h = (ra_deg % 360.0) / 15.0
    tot = int(round(h * 3600.0)) % 86400
    hh, rem = divmod(tot, 3600)
    mm, ss = divmod(rem, 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def _format_dms(dec_deg: float) -> str:
    sgn = "+" if dec_deg >= 0 else "-"
    tot = int(round(abs(dec_deg) * 3600.0))
    dd, rem = divmod(tot, 3600)
    mm, ss = divmod(rem, 60)
    return f"{sgn}{dd:02d}*{mm:02d}:{ss:02d}"


def _parse_hms(texte: str) -> float:
    hh, mm, ss = texte.strip().split(":")
    return (int(hh) + int(mm) / 60.0 + float(ss) / 3600.0) * 15.0


def _parse_dms(texte: str) -> float:
    t = texte.strip().replace("*", ":").replace("°", ":")
    sgn = -1.0 if t.startswith("-") else 1.0
    if t[0] in "+-":
        t = t[1:]
    dd, mm, ss = t.split(":")
    return sgn * (int(dd) + int(mm) / 60.0 + float(ss) / 3600.0)


class MontureLX200(Monture):
    """Pilote série LX200 pour l'ESP32 monture Graviton (ou OnStep / AstroEQ)."""

    # :RG :RC :RM :RS du firmware Graviton (guidage, centrage, moyen, rapide).
    VITESSES_MANUELLES = (1.0, 16.0, 64.0, 360.0)
    # Homme mort (firmware Graviton 0.3.3+) : la monture arrête un mouvement manuel non reconfirmé dans ce
    # délai ; le pilote le reconfirme tant qu'il dure. Si Graviton plante ou si l'USB lâche, elle s'arrête.
    HOMME_MORT_MS = 1500
    RAFRAICHIR_S = 0.4

    def __init__(self, port: str, vitesse: int = 9600, delai: float = 0.30, attente_boot: float = 4.0):
        self._ligne = serial.serial_for_url(port, vitesse, timeout=delai)   # COM14, /dev/ttyUSB0 ou socket://…
        self._verrou = threading.Lock()
        self._verrou_prio = threading.Lock()
        self._prioritaires = 0
        self._comp_ra = 0.0
        self._comp_dec = 0.0
        self._tc_accepte = False
        self._mode_suivi = 1
        self._gm_connu = None
        self._gs_connu = None
        self._mouvements = []            # commandes :M…# du mouvement manuel en cours
        self._verrou_mvt = threading.RLock()   # un STOP ne peut pas passer entre lecture et renvoi
        self.homme_mort = False
        self._fin = threading.Event()
        time.sleep(0.6)
        fin = time.monotonic() + attente_boot
        while time.monotonic() < fin:
            self._ligne.reset_input_buffer()
            try:
                self.position()
                break
            except Exception:
                time.sleep(0.25)
        else:
            self._ligne.close()
            raise IOError("la monture ne répond pas après le démarrage")
        try:
            self.homme_mort = self._cmd(f"hW{self.HOMME_MORT_MS}", "1char") == "1"
        except IOError:
            self.homme_mort = False          # monture qui ne connaît pas :hW# (OnStep, firmware < 0.3.3)
        if self.homme_mort:
            threading.Thread(target=self._reconfirmer, daemon=True).start()
        # Vitesse max réglable (firmware Graviton 0.3.5+, :XV#) : GOTO, parc et « rapide » la suivent.
        self.vitesse_max = None
        try:
            v = int(self._cmd("XV", "#"))
            if 1 <= v <= 360:
                self.vitesse_max = v
                self.VITESSES_MANUELLES = self._vitesses_pour(v)
        except (IOError, ValueError):
            pass                             # firmware < 0.3.5, OnStep… : vitesses fixes

    @staticmethod
    def _vitesses_pour(vmax: int) -> tuple:
        # :RM# vaut min(64, vmax) et :RS# vaut vmax dans le firmware.
        return tuple(sorted({1.0, 16.0, float(min(64, vmax)), float(vmax)}))

    def regler_vitesse_max(self, vmax: int) -> int:
        """Règle la vitesse max de la monture (1 à 360× sidéral) ; renvoie la valeur relue."""
        if self.vitesse_max is None:
            raise IOError("cette monture ne connaît pas :XV# (firmware Graviton 0.3.5 ou plus)")
        vmax = max(1, min(360, int(vmax)))
        if self._cmd(f"XV{vmax}", "1char") != "1":
            raise IOError("la monture a refusé la vitesse max")
        self.vitesse_max = int(self._cmd("XV", "#"))
        self.VITESSES_MANUELLES = self._vitesses_pour(self.vitesse_max)
        return self.vitesse_max

    def _reconfirmer(self):
        while not self._fin.wait(self.RAFRAICHIR_S):
            with self._verrou_mvt:
                for c in self._mouvements:
                    try:
                        self._cmd(c, prioritaire=True)
                    except Exception:
                        pass

    def _cmd(
        self,
        texte: str,
        attente_jusqua: str = "",
        *,
        prioritaire: bool = False,
        delai: float | None = None,
    ) -> str:
        verrou_prio = getattr(self, "_verrou_prio", None)
        if prioritaire and verrou_prio is not None:
            with verrou_prio:
                self._prioritaires = getattr(self, "_prioritaires", 0) + 1
        elif not prioritaire:
            fin_ceder = time.monotonic() + 0.05
            while getattr(self, "_prioritaires", 0) > 0 and time.monotonic() < fin_ceder:
                time.sleep(0.002)
        try:
            with self._verrou:
                ancien_timeout = getattr(self._ligne, "timeout", None)
                changer = delai is not None and ancien_timeout is not None and abs(float(delai) - float(ancien_timeout)) > 1e-4
                if changer:
                    self._ligne.timeout = float(delai)
                try:
                    if attente_jusqua:
                        self._ligne.reset_input_buffer()
                    self._ligne.write(f":{texte}#".encode("ascii"))
                    if not attente_jusqua:
                        return ""
                    if attente_jusqua == "1char":
                        c = self._ligne.read(1).decode("ascii", "replace")
                        if not c:
                            raise IOError(f"pas de réponse à {texte}")
                        return c
                    brut = self._ligne.read_until(attente_jusqua.encode("ascii")).decode("ascii", "replace")
                    if not brut.endswith(attente_jusqua):
                        raise IOError(f"réponse incomplète à {texte}: {brut!r}")
                    return brut[:-len(attente_jusqua)]
                finally:
                    if changer:
                        self._ligne.timeout = ancien_timeout
        finally:
            if prioritaire and verrou_prio is not None:
                with verrou_prio:
                    self._prioritaires = max(0, getattr(self, "_prioritaires", 1) - 1)

    def position(self, delai: float | None = None) -> tuple[float, float]:
        # Privilégie :GS# compact si supporté, sinon :GR# + :GD# LX200 standard
        try:
            gs = self._cmd("GS", "#", delai=delai).split(",")
            if len(gs) >= 4:
                return float(gs[2]) * 15.0, float(gs[3])
        except Exception:
            pass
        ra = _parse_hms(self._cmd("GR", "#", delai=delai))
        dec = _parse_dms(self._cmd("GD", "#", delai=delai))
        return ra, dec

    def aller_a(self, ra_deg: float, dec_deg: float) -> None:
        if self._mouvements:                 # un GOTO remplace le mouvement manuel en cours
            self.vitesse_manuelle(0.0, 0.0)
        self._cmd(f"Sr{_format_hms(ra_deg)}", "1char", prioritaire=True)
        self._cmd(f"Sd{_format_dms(dec_deg)}", "1char", prioritaire=True)
        res = self._cmd("MS", "1char", prioritaire=True)
        if res != "0":
            raise RuntimeError("pointage refusé par la monture")

    def synchroniser(self, ra_deg: float, dec_deg: float) -> None:
        self._cmd(f"Sr{_format_hms(ra_deg)}", "1char", prioritaire=True)
        self._cmd(f"Sd{_format_dms(dec_deg)}", "1char", prioritaire=True)
        self._cmd("CM", "#", prioritaire=True)

    def arreter(self) -> None:
        with self._verrou_mvt:
            self._mouvements = []            # sinon le mouvement serait reconfirmé juste après le STOP
            self._cmd("Q", prioritaire=True)

    def definir_site_heure(self, latitude_deg: float, longitude_deg: float, moment=None) -> int:
        """Envoie date, heure (en TU) et site par les commandes LX200 standard. La longitude LX200
        compte positivement vers l'ouest. Renvoie le nombre de réglages acceptés."""
        import datetime
        t = moment or datetime.datetime.now(datetime.timezone.utc)
        t = t.astimezone(datetime.timezone.utc)
        lon_o = (-float(longitude_deg)) % 360.0
        d_lon = int(round(lon_o * 60.0))
        lat = float(latitude_deg)
        d_lat = int(round(abs(lat) * 60.0))
        commandes = [
            "SG+00",
            t.strftime("SC%m/%d/%y"),
            t.strftime("SL%H:%M:%S"),
            f"Sg{(d_lon // 60) % 360:03d}*{d_lon % 60:02d}",
            f"St{'-' if lat < 0 else '+'}{d_lat // 60:02d}*{d_lat % 60:02d}",
        ]
        acceptes = 0
        for c in commandes:
            try:
                if self._cmd(c, "1char") == "1":
                    acceptes += 1
            except IOError:
                pass
        return acceptes

    def position_depart(self, longitude_deg: float) -> None:
        # :hF# (OnStep, firmware Graviton v0.3) : la monture se place elle-même en position de départ,
        # avec le bon côté du pilier. Sans réponse, on se synchronise sur le pôle.
        self._cmd("hF")
        time.sleep(0.1)
        if self.position()[1] < 89.9:
            super().position_depart(longitude_deg)

    def parquer(self, longitude_deg: float) -> bool:
        try:
            if self._cmd("hP", "1char") == "1":
                return True
        except IOError:
            pass
        return super().parquer(longitude_deg)

    def cote_pilier(self):
        # :Gm# d'OnStep : E, W ou N. Une monture qui ne connaît pas la commande ne répond rien :
        # on ne la redemande pas à chaque pose.
        if self._gm_connu is False:
            return None
        try:
            rep = self._cmd("Gm", "#").strip().upper()
        except IOError:
            self._gm_connu = False
            return None
        self._gm_connu = True
        return {"E": "est", "W": "ouest"}.get(rep[:1])

    def en_mouvement(self) -> bool:
        return self._cmd("D", "#") != ""

    def suivi(self, mode: str) -> None:
        code = {"sidereal": "TQ", "lunar": "TL", "off": "Td"}[mode]
        reponse = self._cmd(code, "1char", prioritaire=True)
        if mode == "off" and self.vitesse_max is not None and reponse != "1":
            raise IOError("arrêt du suivi refusé par le firmware")

    def definir_compensation(self, ra_arcsec_s: float, dec_arcsec_s: float) -> None:
        """Applique une compensation prédictive continue sur l'ESP32 (:Tc±R,±D#)."""
        self._comp_ra = float(ra_arcsec_s)
        self._comp_dec = float(dec_arcsec_s)
        try:
            if self._cmd(f"Tc{ra_arcsec_s:+.4f},{dec_arcsec_s:+.4f}", "1char", prioritaire=True) == "1":
                self._tc_accepte = True
        except Exception:
            pass

    def annuler_compensation(self) -> None:
        # :XV identifie le firmware Graviton 0.3.5. Garder la compatibilité des autres LX200
        # auxquels le pilote n'a jamais réussi à envoyer de correction :Tc.
        if self.vitesse_max is not None or self._tc_accepte:
            if self._cmd("Tc+0,+0", "1char", prioritaire=True) != "1":
                raise IOError("annulation de la compensation refusée par le firmware")
        self._comp_ra = self._comp_dec = 0.0

    def etat_observation(self) -> tuple[int, bool, bool]:
        champs = self._cmd("GS", "#").split(",")
        # 0.3.5 historique : butée, parc. INA219 : défaut de courant en dernier.
        if (len(champs) not in (9, 10) or champs[0] not in ("0", "1", "2")
                or any(bit not in ("0", "1") for bit in (champs[1], *champs[7:]))):
            raise IOError("état de suivi Graviton invalide")
        return int(champs[0]), champs[1] == "1", "1" in champs[7:]

    def telemetrie(self, delai: float | None = None) -> dict:
        t0 = time.perf_counter()
        try:
            gs = self._cmd("GS", "#", delai=delai).split(",")
            rtt = (time.perf_counter() - t0) * 1000.0
            if len(gs) >= 6:
                self._gs_connu = True
                self._mode_suivi = int(gs[0])
                return {
                    "mode_suivi": int(gs[0]),
                    "en_goto": bool(int(gs[1])),
                    "ra_deg": float(gs[2]) * 15.0,
                    "dec_deg": float(gs[3]),
                    "step_ra": int(gs[4]),
                    "step_dec": int(gs[5]),
                    "comp_ra_as": self._comp_ra,
                    "comp_dec_as": self._comp_dec,
                    "rtt_ms": round(rtt, 2),
                }
        except IOError:
            if getattr(self, "_gs_connu", None) is True:
                raise
        except Exception:
            pass
        ra, dec = self.position(delai=delai)
        rtt = (time.perf_counter() - t0) * 1000.0
        return {"mode_suivi": self._mode_suivi, "en_goto": False, "ra_deg": ra, "dec_deg": dec,
                "step_ra": 0, "step_dec": 0, "comp_ra_as": self._comp_ra, "comp_dec_as": self._comp_dec,
                "rtt_ms": round(rtt, 2)}

    def impulsion_guidage(self, direction: str, duree_ms: int) -> None:
        d = direction.lower()[0]
        if d not in "nsew":
            raise ValueError(f"direction invalide : {direction}")
        ms = max(0, min(9999, int(round(duree_ms))))
        if ms > 0:
            self._cmd(f"Mg{d}{ms:04d}", prioritaire=True)

    def vitesse_manuelle(self, ra_x_sidereal: float, dec_x_sidereal: float) -> None:
        with self._verrou_mvt:
            self._vitesse_manuelle(ra_x_sidereal, dec_x_sidereal)

    def _vitesse_manuelle(self, ra_x_sidereal: float, dec_x_sidereal: float) -> None:
        self._mouvements = []
        self._cmd("Q", prioritaire=True)
        mag = max(abs(ra_x_sidereal), abs(dec_x_sidereal))
        if mag < 0.1:
            return
        if mag <= 2:
            self._cmd("RG", prioritaire=True)
        elif mag <= 20:
            self._cmd("RC", prioritaire=True)
        elif getattr(self, "vitesse_max", None) is not None and mag > 64:
            self._cmd("RS", prioritaire=True)                  # « rapide » = vitesse max réglée (:XV#)
        elif mag <= 100:
            self._cmd("RM", prioritaire=True)
        else:
            self._cmd("RS", prioritaire=True)
        mouvements = []
        if ra_x_sidereal > 0:
            mouvements.append("Mw")
        elif ra_x_sidereal < 0:
            mouvements.append("Me")
        if dec_x_sidereal > 0:
            mouvements.append("Mn")
        elif dec_x_sidereal < 0:
            mouvements.append("Ms")
        for c in mouvements:
            self._cmd(c, prioritaire=True)
        self._mouvements = mouvements

    def fermer(self) -> None:
        self._fin.set()
        with self._verrou_mvt:
            self._mouvements = []
            try:
                self._cmd("Q")
            except Exception:
                pass
        self._ligne.close()


class MontureSimulee(Monture):
    """Simulateur réaliste d'EQ5 : GoTo, suivi, erreur périodique, dérive polaire et PulseGuide."""

    V_SID_ARCSEC_S = 15.041

    def __init__(self, ra_deg: float = 90.0, dec_deg: float = 20.0,
                 vitesse_slew_deg_s: float = 5.0,
                 amplitude_ep_arcsec: float = 6.0, periode_vis_s: float = 60.0,
                 derive_ra_arcsec_s: float = 0.0, derive_dec_arcsec_s: float = 0.0,
                 harmoniques_ep: tuple = (), longitude_deg: float = None,
                 limite_meridien_deg: float = 0.0, horloge=None):
        # Avec une longitude, la monture simulée choisit le côté du pilier au GOTO, comme OnStep :
        # elle garde son côté tant que la cible ne dépasse pas la limite du méridien.
        self._lon = longitude_deg
        self._limite = float(limite_meridien_deg)
        self._horloge = horloge
        self._cote = "ouest"
        self._ra = float(ra_deg) % 360.0
        self._dec = float(dec_deg)
        self._cible_ra = self._ra
        self._cible_dec = self._dec
        self._en_goto = False
        self._v_slew = float(vitesse_slew_deg_s)
        self._mode_suivi = "sidereal"
        self._man_ra = 0.0
        self._man_dec = 0.0
        self._ep_amp = float(amplitude_ep_arcsec)
        self._ep_per = float(periode_vis_s)
        self._ep_harm = tuple(harmoniques_ep)   # [(mult_freq, amp_arcsec, phase_rad), ...]
        self._derive_ra = float(derive_ra_arcsec_s)
        self._derive_dec = float(derive_dec_arcsec_s)
        self._comp_ra = 0.0
        self._comp_dec = 0.0
        self._guidage_ra_fin = 0.0
        self._guidage_ra_sgn = 0.0
        self._guidage_dec_fin = 0.0
        self._guidage_dec_sgn = 0.0
        self._t0 = time.monotonic()
        self._dernier = self._t0
        self._verrou = threading.Lock()

    def _avancer(self) -> None:
        t = time.monotonic()
        dt = t - self._dernier
        if dt <= 0:
            return
        self._dernier = t

        if self._en_goto:
            dra = ((self._cible_ra - self._ra + 180.0) % 360.0) - 180.0
            ddec = self._cible_dec - self._dec
            dist = math.hypot(dra, ddec)
            pas = self._v_slew * dt
            if dist <= pas:
                self._ra, self._dec = self._cible_ra, self._cible_dec
                self._en_goto = False
            else:
                self._ra = (self._ra + dra * (pas / dist)) % 360.0
                self._dec += ddec * (pas / dist)
            return

        # Dérive polaire/planétaire + compensation prédictive + vitesse manuelle
        comp_ra = self._comp_ra if self._mode_suivi != "off" else 0.0
        comp_dec = self._comp_dec if self._mode_suivi != "off" else 0.0
        # « Ouest » (vitesse positive) emmène le tube vers l'ouest, là où l'AD est plus petite, comme sur la
        # vraie monture : le moteur tourne dans le sens du suivi (firmware 0.3.2).
        # La compensation :Tc# va dans le même sens que l'impulsion ouest (moteur +), comme dans le firmware.
        v_ra_arcsec = self._derive_ra - comp_ra - self._man_ra * self.V_SID_ARCSEC_S
        v_dec_arcsec = self._derive_dec + comp_dec + self._man_dec * self.V_SID_ARCSEC_S
        if self._mode_suivi == "off":
            v_ra_arcsec += self.V_SID_ARCSEC_S

        # Impulsions PulseGuide actives (0,5× vitesse sidérale)
        if self._guidage_ra_sgn and t < self._guidage_ra_fin + dt:
            eff = min(dt, max(0.0, self._guidage_ra_fin - (t - dt)))
            self._ra = (self._ra + self._guidage_ra_sgn * 0.5 * self.V_SID_ARCSEC_S * eff / 3600.0) % 360.0
            if t >= self._guidage_ra_fin:
                self._guidage_ra_sgn = 0.0
        if self._guidage_dec_sgn and t < self._guidage_dec_fin + dt:
            eff = min(dt, max(0.0, self._guidage_dec_fin - (t - dt)))
            self._dec = max(-90.0, min(90.0, self._dec + self._guidage_dec_sgn * 0.5 * self.V_SID_ARCSEC_S * eff / 3600.0))
            if t >= self._guidage_dec_fin:
                self._guidage_dec_sgn = 0.0

        self._ra = (self._ra + v_ra_arcsec * dt / 3600.0) % 360.0
        self._dec = max(-90.0, min(90.0, self._dec + v_dec_arcsec * dt / 3600.0))

    def position(self) -> tuple[float, float]:
        with self._verrou:
            self._avancer()
            return self._ra, self._dec

    def position_optique(self) -> tuple[float, float]:
        """Position réelle sur le ciel incluant l'erreur périodique (et harmoniques) de la vis sans fin."""
        with self._verrou:
            self._avancer()
            ep = 0.0
            if self._mode_suivi != "off":
                dt_t0 = self._dernier - self._t0
                phase = 2.0 * math.pi * dt_t0 / self._ep_per
                if self._ep_amp:
                    ep += self._ep_amp * math.sin(phase)
                for mult, amp, phi0 in self._ep_harm:
                    ep += amp * math.sin(mult * phase + phi0)
            return (self._ra + ep / 3600.0) % 360.0, self._dec

    def aller_a(self, ra_deg: float, dec_deg: float) -> None:
        with self._verrou:
            self._avancer()
            self._cible_ra = float(ra_deg) % 360.0
            self._cible_dec = max(-90.0, min(90.0, float(dec_deg)))
            self._en_goto = True
            if self._lon is not None:
                from .catalogue_ciel import temps_sideral_local_deg
                moment = self._horloge() if self._horloge else None
                ah = ((temps_sideral_local_deg(self._lon, moment) - self._cible_ra + 180.0) % 360.0) - 180.0
                if self._cote == "ouest" and ah > self._limite:
                    self._cote = "est"
                elif self._cote == "est" and ah < -self._limite:
                    self._cote = "ouest"

    def cote_pilier(self):
        return self._cote if self._lon is not None else None

    def position_depart(self, longitude_deg: float) -> None:
        super().position_depart(longitude_deg)
        with self._verrou:
            self._cote = "ouest"

    def synchroniser(self, ra_deg: float, dec_deg: float) -> None:
        with self._verrou:
            self._avancer()
            self._en_goto = False
            self._ra = float(ra_deg) % 360.0
            self._dec = max(-90.0, min(90.0, float(dec_deg)))

    def arreter(self) -> None:
        with self._verrou:
            self._avancer()
            self._en_goto = False
            self._man_ra = self._man_dec = 0.0
            self._guidage_ra_sgn = self._guidage_dec_sgn = 0.0

    def en_mouvement(self) -> bool:
        with self._verrou:
            self._avancer()
            return self._en_goto

    def suivi(self, mode: str) -> None:
        with self._verrou:
            self._avancer()
            self._mode_suivi = mode

    def definir_compensation(self, ra_arcsec_s: float, dec_arcsec_s: float) -> None:
        with self._verrou:
            self._avancer()
            self._comp_ra = float(ra_arcsec_s)
            self._comp_dec = float(dec_arcsec_s)

    def impulsion_guidage(self, direction: str, duree_ms: int) -> None:
        d = direction.lower()[0]
        if d not in "nsew":
            raise ValueError(f"direction invalide : {direction}")
        dt_s = max(0.0, min(10.0, duree_ms / 1000.0))
        with self._verrou:
            self._avancer()
            t = self._dernier
            if d in "ew":
                self._guidage_ra_sgn = -1.0 if d == "w" else 1.0     # impulsion ouest : l'AD visée baisse
                self._guidage_ra_fin = t + dt_s
            else:
                self._guidage_dec_sgn = 1.0 if d == "n" else -1.0
                self._guidage_dec_fin = t + dt_s

    def vitesse_manuelle(self, ra_x_sidereal: float, dec_x_sidereal: float) -> None:
        with self._verrou:
            self._avancer()
            self._man_ra = float(ra_x_sidereal)
            self._man_dec = float(dec_x_sidereal)

    def etat_observation(self) -> tuple[int, bool, bool]:
        etat = self.telemetrie()
        return etat["mode_suivi"], etat["en_goto"], False

    def telemetrie(self) -> dict:
        pas_deg = (144.0 * 200.0 * 64.0) / 360.0
        with self._verrou:
            self._avancer()
            m_code = {"off": 0, "sidereal": 1, "lunar": 2}.get(self._mode_suivi, 1)
            return {
                "mode_suivi": m_code,
                "en_goto": bool(self._en_goto),
                "ra_deg": round(self._ra, 6),
                "dec_deg": round(self._dec, 6),
                "step_ra": int(round(self._ra * pas_deg)),
                "step_dec": int(round(self._dec * pas_deg)),
                "comp_ra_as": round(self._comp_ra, 4),
                "comp_dec_as": round(self._comp_dec, 4),
                "rtt_ms": 0.15,
            }

    def fermer(self) -> None:
        pass


class ReseauPEC:
    """Ensemble de petits MLP NumPy (une couche tanh) appris sur le résidu de suivi.

    Entrées : harmoniques sin/cos(k·ω·t) de la phase de la vis sans fin (k = 1..n_harm) et, si on
    le connaît, du cycle électrique du moteur pas à pas (k = 1..n_harm_elec). Chaque membre part
    d'une graine différente ; leur désaccord mesure l'incertitude, et la correction est atténuée
    là où ils ne sont pas d'accord (phases jamais vues pendant l'apprentissage, par exemple).
    """

    def __init__(self, omega: float, caches: int = 16, graine: int = 0, n_harm: int = 4,
                 n_membres: int = 1, omega_elec: float = None, n_harm_elec: int = 2):
        self.omega = float(omega)
        self.n_harm = int(n_harm)
        self.omega_elec = float(omega_elec) if omega_elec else None
        self.n_harm_elec = int(n_harm_elec) if self.omega_elec else 0
        self.caches = int(caches)
        self.echelle_y = 1.0
        self.sig_ref = 0.0
        self.stats = {}
        dim = 2 * (self.n_harm + self.n_harm_elec)
        self.membres = []
        for m in range(max(1, int(n_membres))):
            rng = np.random.default_rng(graine + 101 * m)
            self.membres.append({
                "w1": rng.normal(0.0, 0.30, (dim, self.caches)),
                "b1": np.zeros((1, self.caches)),
                "w2": rng.normal(0.0, 0.15, (self.caches, 1)),
                "b2": np.zeros((1, 1)),
            })

    # Les anciens appels (résumés, figures) lisent les poids du premier membre.
    @property
    def w1(self):
        return self.membres[0]["w1"]

    @property
    def w2(self):
        return self.membres[0]["w2"]

    def _features(self, t) -> tuple[np.ndarray, np.ndarray]:
        t_v = np.atleast_1d(np.asarray(t, dtype=np.float64))
        cols, dcols = [], []
        for om, n in ((self.omega, self.n_harm), (self.omega_elec, self.n_harm_elec)):
            for k in range(1, n + 1):
                kw = float(k) * om
                ang = kw * t_v
                s, c = np.sin(ang), np.cos(ang)
                cols.extend((s, c))
                dcols.extend((kw * c, -kw * s))
        return np.column_stack(cols), np.column_stack(dcols)

    @staticmethod
    def _sortie(m: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.tanh(x @ m["w1"] + m["b1"])
        return h, (h @ m["w2"] + m["b2"])[:, 0]

    def _entrainer_membre(self, m: dict, x, y, x_val, y_val, epochs: int, lr: float, l2: float,
                          poids=None, poids_val=None) -> tuple[float, int]:
        params = [m["w1"], m["b1"], m["w2"], m["b2"]]
        mom = [np.zeros_like(p) for p in params]
        var = [np.zeros_like(p) for p in params]
        w = np.ones(len(y)) if poids is None else np.asarray(poids, dtype=float)
        w = w / max(float(w.sum()), 1e-12)
        wv = None if x_val is None else (np.ones(len(y_val)) if poids_val is None else np.asarray(poids_val, dtype=float))
        meilleur_mse, meilleurs, meilleur_ep = math.inf, None, epochs
        patience, sans_progres = max(40, epochs // 6), 0
        for ep in range(1, epochs + 1):
            lr_ep = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
            h = np.tanh(x @ m["w1"] + m["b1"])
            pred = (h @ m["w2"] + m["b2"])[:, 0]
            err = ((pred - y) * w)[:, None]
            gw2 = h.T @ err + l2 * m["w2"]
            gb2 = np.sum(err, axis=0, keepdims=True)
            dh = (err @ m["w2"].T) * (1.0 - h * h)
            gw1 = x.T @ dh + l2 * m["w1"]
            gb1 = np.sum(dh, axis=0, keepdims=True)
            for idx, (p, g) in enumerate(zip(params, (gw1, gb1, gw2, gb2))):
                mom[idx] = 0.9 * mom[idx] + 0.1 * g
                var[idx] = 0.999 * var[idx] + 0.001 * (g * g)
                mh = mom[idx] / (1.0 - 0.9 ** ep)
                vh = var[idx] / (1.0 - 0.999 ** ep)
                p -= lr_ep * mh / (np.sqrt(vh) + 1e-8)
            if x_val is None:
                continue
            if ep % 5 == 0 or ep == epochs:
                _, pv = self._sortie(m, x_val)
                mse = float(np.average((pv - y_val) ** 2, weights=wv))
                if mse < meilleur_mse * 0.999:
                    meilleur_mse, meilleurs, meilleur_ep = mse, [p.copy() for p in params], ep
                    sans_progres = 0
                else:
                    sans_progres += 5
                    if sans_progres >= patience:
                        break
        if meilleurs is not None:
            for p, best in zip(params, meilleurs):
                p[...] = best
            return meilleur_mse, meilleur_ep
        _, pt = self._sortie(m, x)
        return float(np.average((pt - y) ** 2, weights=w)), epochs

    def entrainer(self, t, residus, epochs: int = 400, lr: float = 0.03,
                  part_validation: float = 0.2, l2: float = 1e-3, validation: str = "fin",
                  poids=None, t_val=None, y_val=None, poids_val=None) -> dict:
        """Entraîne chaque membre et l'arrête quand il ne progresse plus sur des données mises de côté.

        validation = "fin" : la fin de la série ; "blocs" : 2 blocs sur 10 répartis dans la série ;
        ou un jeu de validation fourni (t_val, y_val), par exemple un autre tour de vis.
        """
        t = np.asarray(t, dtype=np.float64)
        y = np.asarray(residus, dtype=np.float64)
        w = np.ones(len(t)) if poids is None else np.asarray(poids, dtype=np.float64)
        self.echelle_y = max(0.5, float(np.sqrt(np.average(y * y, weights=w))) * 2.0)
        x, _ = self._features(t)
        yn = y / self.echelle_y
        if t_val is not None:
            x_tr, y_tr, w_tr = x, yn, w
            x_va = self._features(np.asarray(t_val, dtype=np.float64))[0]
            y_va = np.asarray(y_val, dtype=np.float64) / self.echelle_y
            w_va = np.ones(len(y_va)) if poids_val is None else np.asarray(poids_val, dtype=np.float64)
        else:
            n_val = int(len(t) * part_validation) if part_validation > 0 and len(t) >= 60 else 0
            val = np.zeros(len(t), dtype=bool)
            if n_val and validation == "blocs":
                blocs = np.minimum((np.arange(len(t)) * 10) // len(t), 9)
                val = (blocs == 2) | (blocs == 7)
            elif n_val:
                val[-n_val:] = True
            if val.any():
                x_tr, y_tr, w_tr, x_va, y_va, w_va = x[~val], yn[~val], w[~val], x[val], yn[val], w[val]
            else:
                x_tr, y_tr, w_tr, x_va, y_va, w_va = x, yn, w, None, None, None
        res = [self._entrainer_membre(m, x_tr, y_tr, x_va, y_va, epochs, lr, l2, w_tr, w_va) for m in self.membres]
        self.epochs_retenus = int(np.median([r[1] for r in res]))
        e2 = self.echelle_y ** 2
        if x_va is not None:
            moy = np.mean([self._sortie(m, x_va)[1] for m in self.membres], axis=0)
            mse_ens = float(np.average((moy - y_va) ** 2, weights=w_va))
            base = float(np.average(y_va ** 2, weights=w_va))
        else:
            moy = np.mean([self._sortie(m, x_tr)[1] for m in self.membres], axis=0)
            mse_ens = float(np.average((moy - y_tr) ** 2, weights=w_tr))
            base = float(np.average(y_tr ** 2, weights=w_tr))
        self._calibrer_attenuation()
        self.stats = {
            "membres": len(self.membres),
            "n_validation": 0 if x_va is None else len(y_va),
            "epochs": self.epochs_retenus,
            "mse_validation": mse_ens * e2,
            "mse_sans_reseau": base * e2,
            "gain_validation": 1.0 - mse_ens / max(base, 1e-12),
        }
        return self.stats

    def _calibrer_attenuation(self) -> None:
        # Amplitude typique de la correction sur un tour complet : sert d'échelle pour l'atténuation.
        tour = np.linspace(0.0, 2.0 * math.pi / self.omega, 512, endpoint=False)
        moy, _, _ = self._predire_ensemble(tour)
        self.sig_ref = max(0.05, float(np.sqrt(np.mean(moy ** 2))))

    def _predire_ensemble(self, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, dx_dt = self._features(t)
        pos, vit = [], []
        for m in self.membres:
            h, o = self._sortie(m, x)
            pos.append(o)
            dy_dx = ((1.0 - h * h) * m["w2"][:, 0]) @ m["w1"].T
            vit.append(np.sum(dy_dx * dx_dt, axis=-1))
        pos = np.asarray(pos) * self.echelle_y
        vit = np.asarray(vit) * self.echelle_y
        return pos.mean(axis=0), vit.mean(axis=0), pos.std(axis=0)

    def incertitude(self, t) -> np.ndarray:
        """Écart-type entre membres (") : grand là où le réseau extrapole."""
        return self._predire_ensemble(t)[2]

    def predire_avec_vitesse(self, t) -> tuple[np.ndarray, np.ndarray]:
        """Position et vitesse prédites (", "/s), atténuées là où les membres divergent."""
        pos, vit, std = self._predire_ensemble(t)
        if len(self.membres) == 1 or self.sig_ref <= 0.0:
            return pos, vit
        s = self.sig_ref ** 2 / (self.sig_ref ** 2 + std ** 2)
        return pos * s, vit * s

    def vers_dict(self) -> dict:
        m0 = self.membres[0]
        return {
            "version": 2,
            "omega": self.omega, "n_harm": self.n_harm,
            "omega_elec": self.omega_elec, "n_harm_elec": self.n_harm_elec,
            "echelle_y": self.echelle_y, "sig_ref": self.sig_ref, "stats": self.stats,
            "membres": [{k: v.tolist() for k, v in m.items()} for m in self.membres],
            # Premier membre à plat, pour les lecteurs de l'ancien format.
            "w1": m0["w1"].tolist(), "b1": m0["b1"].tolist(),
            "w2": m0["w2"].tolist(), "b2": m0["b2"].tolist(),
        }

    @classmethod
    def depuis_dict(cls, d: dict) -> "ReseauPEC":
        brut = d.get("membres") or [{k: d[k] for k in ("w1", "b1", "w2", "b2")}]
        membres = [{k: np.asarray(v, dtype=np.float64) for k, v in m.items()} for m in brut]
        n_harm_elec = int(d.get("n_harm_elec") or 0)
        n_harm = int(d.get("n_harm") or max(1, membres[0]["w1"].shape[0] // 2 - n_harm_elec))
        r = cls(d["omega"], caches=membres[0]["w1"].shape[1], n_harm=n_harm, n_membres=len(membres),
                omega_elec=d.get("omega_elec"), n_harm_elec=n_harm_elec or 2)
        r.membres = membres
        r.echelle_y = float(d["echelle_y"])
        r.sig_ref = float(d.get("sig_ref", 0.0))
        r.stats = d.get("stats", {})
        return r


class Autoguideur:
    """Calibration caméra <-> AD/DEC et boucle de guidage PI."""

    def __init__(self, gain_p: float = 0.75, impulsion_max_ms: int = 1200, zone_morte_px: float = 0.4):
        self.gain_p = gain_p
        self.impulsion_max_ms = impulsion_max_ms
        self.zone_morte_px = zone_morte_px
        self.matrice_inv = None   # convertit (dx_px, dy_px) -> (impulsion_ra_ms, impulsion_dec_ms) signés
        self.echelle_cal = None
        self.compensation = (0.0, 0.0)
        self.loi_suivi = None     # dictionnaire du modèle prédictif appris (linéaire / harmonique)
        self._nn = {}              # réseaux ReseauPEC actifs par axe
        self._adapt = None         # état de l'apprentissage en continu pendant le suivi
        self._mouvement_en_attente = None   # mouvement propre de la cible (éphémérides)

    def calibrer(self, monture: Monture, detecter_xy, duree_impulsion_ms: int = 600,
                 attente_s: float = None) -> dict:
        """Envoie une impulsion W et une impulsion N pour mesurer les vecteurs caméra."""
        if attente_s is None:
            attente_s = duree_impulsion_ms / 1000.0 + 0.05
        p0 = np.array(detecter_xy(), dtype=float)

        monture.impulsion_guidage("w", duree_impulsion_ms)
        time.sleep(attente_s)
        pw = np.array(detecter_xy(), dtype=float)
        monture.impulsion_guidage("e", duree_impulsion_ms)
        time.sleep(attente_s)

        p1 = np.array(detecter_xy(), dtype=float)
        monture.impulsion_guidage("n", duree_impulsion_ms)
        time.sleep(attente_s)
        pn = np.array(detecter_xy(), dtype=float)
        monture.impulsion_guidage("s", duree_impulsion_ms)
        time.sleep(attente_s)

        vw = (pw - p0) / (duree_impulsion_ms / 1000.0)   # px / s d'impulsion W
        vn = (pn - p1) / (duree_impulsion_ms / 1000.0)   # px / s d'impulsion N
        m = np.column_stack([vw, vn])
        det = float(np.linalg.det(m))
        if abs(det) < 1e-3:
            raise RuntimeError("calibration impossible : déplacement caméra trop faible")
        self.matrice_inv = np.linalg.inv(m) * 1000.0     # s -> ms
        # Vitesse sidérale 0,5× = 7,52"/s -> angle et échelle
        v_moy = 0.5 * (np.linalg.norm(vw) + np.linalg.norm(vn))
        self.echelle_cal = 7.5205 / max(v_moy, 1e-6)
        angle_deg = math.degrees(math.atan2(vw[1], vw[0]))
        return {"angle_deg": angle_deg, "arcsec_par_px": self.echelle_cal, "det": det}

    def definir_calibration_manuelle(self, angle_deg: float, arcsec_par_px: float) -> None:
        v_px_s = 7.5205 / arcsec_par_px
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        # Une impulsion W emmène le tube vers l'ouest (AD visée qui baisse) : l'astre se décale vers +X
        # capteur (une AD visée qui monte le décalerait vers -X). Une impulsion N (Déc+) le décale vers +Y.
        vw = np.array([c, s]) * v_px_s
        vn = np.array([-s, c]) * v_px_s
        self.matrice_inv = np.linalg.inv(np.column_stack([vw, vn])) * 1000.0
        self.echelle_cal = arcsec_par_px

    def retourner_calibration(self) -> None:
        """Après un retournement au méridien, l'image a tourné de 180° : AD et Déc changent de sens
        sur le capteur. Les impulsions restent en coordonnées du ciel (N reste N)."""
        if self.matrice_inv is not None:
            self.matrice_inv = -self.matrice_inv

    def erreur_arcsec(self, dx_px: float, dy_px: float) -> tuple[float, float]:
        """Décompose une erreur capteur (px) en erreur ciel (d_RA_arcsec, d_DEC_arcsec)."""
        if self.matrice_inv is None:
            return float(dx_px), float(dy_px)
        t_ra_ms, t_dec_ms = self.matrice_inv @ np.array([dx_px, dy_px], dtype=float)
        return float(t_ra_ms) * 7.5205 / 1000.0, float(t_dec_ms) * 7.5205 / 1000.0

    @staticmethod
    def _fn_position_loi(coeffs, nn_obj, omega: float, gain_nn: float = 1.0,
                         courbure: float = 0.0, t_courbure: float = 0.0, cible=(0.0, 0.0)):
        """Erreur de suivi prédite (") : dérive (avec sa courbure) + harmoniques de la vis + réseau
        + mouvement propre de la cible donné par les éphémérides (cible = (vitesse, accélération))."""
        c = np.asarray(coeffs, dtype=float)
        nb_paires = max(0, (len(c) - 2) // 2)
        v_c, a_c = float(cible[0]), float(cible[1])

        def position(tv) -> np.ndarray:
            tv = np.atleast_1d(np.asarray(tv, dtype=float))
            # Une cible qui avance de +v en AD (ou Déc) fait décroître l'erreur mesurée de v.
            p = c[0] + c[1] * tv + 0.5 * courbure * (tv - t_courbure) ** 2 - (v_c * tv + 0.5 * a_c * tv * tv)
            for k in range(nb_paires):
                kw = float(k + 1) * omega
                p = p + c[2 + 2 * k] * np.cos(kw * tv) + c[3 + 2 * k] * np.sin(kw * tv)
            if nn_obj is not None and gain_nn:
                p = p + gain_nn * nn_obj.predire_avec_vitesse(tv)[0]
            return p

        return position

    @classmethod
    def _fn_vitesse_loi(cls, coeffs, nn_obj, omega: float, gain_nn: float = 1.0, horizon_s: float = 0.0,
                        courbure: float = 0.0, t_courbure: float = 0.0, cible=(0.0, 0.0)):
        """Vitesse à compenser ("/s). Avec horizon_s > 0 : vitesse moyenne sur le prochain intervalle
        de commande, puisque le taux :Tc# reste appliqué tel quel jusqu'à la mise à jour suivante."""
        c = np.asarray(coeffs, dtype=float)
        nb_paires = max(0, (len(c) - 2) // 2)
        position = cls._fn_position_loi(c, nn_obj, omega, gain_nn, courbure, t_courbure, cible)
        v_c, a_c = float(cible[0]), float(cible[1])

        def vitesse_a(t_rel: float) -> float:
            if horizon_s > 0.0:
                p = position([t_rel, t_rel + horizon_s])
                v = float(p[1] - p[0]) / horizon_s
            else:
                v = float(c[1]) + courbure * (t_rel - t_courbure) - (v_c + a_c * t_rel)
                for idx_k in range(nb_paires):
                    kw = float(idx_k + 1) * omega
                    v += float(-c[2 + 2 * idx_k] * kw * math.sin(kw * t_rel) + c[3 + 2 * idx_k] * kw * math.cos(kw * t_rel))
                if nn_obj is not None and gain_nn:
                    _, dv = nn_obj.predire_avec_vitesse(t_rel)
                    v += gain_nn * float(dv[0])
            # Garde-fou physique EQ5 autour de la dérive
            v_derive = float(c[1]) + courbure * (t_rel - t_courbure) - (v_c + a_c * t_rel)
            return float(np.clip(v, v_derive - 4.5, v_derive + 4.5))

        return vitesse_a

    def _collecter_mesures(self, detecter_xy, duree_s: float, intervalle_s: float,
                           stop=None, rappel=None, monture: Monture = None,
                           maintenir_centre: bool = False) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
        """Collecte la dérive; si maintenir_centre=True, garde l'astre centré et reconstruit l'erreur totale."""
        ts, eras, edecs = [], [], []
        t0 = time.monotonic()
        p0 = None
        cum_ra, cum_dec, max_exc = 0.0, 0.0, 0.0
        cap_ms = min(self.impulsion_max_ms, max(60, int(intervalle_s * 650)))
        fin = t0 + max(1.0, float(duree_s))
        while time.monotonic() < fin:
            if stop is not None and stop.is_set():
                break
            xy = detecter_xy()
            att = 0.0
            if xy is not None:
                if p0 is None:
                    p0 = (float(xy[0]), float(xy[1]))
                dx, dy = float(xy[0]) - p0[0], float(xy[1]) - p0[1]
                max_exc = max(max_exc, math.hypot(dx, dy))
                e_ra_cap, e_dec_cap = self.erreur_arcsec(dx, dy)
                e_ra = e_ra_cap - cum_ra
                e_dec = e_dec_cap - cum_dec
                ts.append(time.monotonic() - t0)
                eras.append(e_ra)
                edecs.append(e_dec)
                if rappel:
                    rappel(len(ts), dx, dy, e_ra, e_dec)
                if maintenir_centre and monture is not None and math.hypot(dx, dy) > 1.8:
                    t_ra, t_dec = self.corriger(monture, dx, dy, max_ms=cap_ms, gain=0.85)
                    if t_ra != 0 or t_dec != 0:
                        att = max(abs(t_ra), abs(t_dec)) / 1000.0 + 0.015
                        time.sleep(att)
                        cum_ra += t_ra * 7.5205 / 1000.0
                        cum_dec += t_dec * 7.5205 / 1000.0
            reste = max(0.02, intervalle_s - att)
            time.sleep(reste)
        if len(ts) < 3 or ts[-1] - ts[0] < 0.5:
            raise RuntimeError("trop peu de mesures valides pour estimer la loi de suivi")
        return t0, np.asarray(ts, dtype=float), np.asarray(eras, dtype=float), np.asarray(edecs, dtype=float), max_exc

    @classmethod
    def _ajuster_serie(cls, t_arr: np.ndarray, y_arr: np.ndarray, periode_vis_s: float,
                       neuronal: bool = True, cycles_elec: int = None, n_membres: int = 5) -> tuple:
        """Dérive linéaire + harmoniques de la vis (moindres carrés robustes), puis ensemble ReseauPEC
        sur le résidu, gardé seulement s'il prédit mieux la fin de la série qu'il n'a pas vue."""
        t_arr = np.asarray(t_arr, dtype=float)
        y_arr = np.asarray(y_arr, dtype=float)
        span = float(t_arr[-1] - t_arr[0])
        omega = 2.0 * math.pi / max(10.0, float(periode_vis_s))
        couverture = span / max(10.0, float(periode_vis_s))
        # On ne demande pas plus d'harmoniques que la durée observée ne permet d'en distinguer.
        if len(t_arr) < 24 or couverture < 0.35:
            n_harm = 0
        elif couverture < 0.6:
            n_harm = 1
        elif couverture < 0.95:
            n_harm = 2
        else:
            n_harm = 4

        def build_design(t):
            cols = [np.ones_like(t), t]
            for k in range(1, n_harm + 1):
                cols += [np.cos(k * omega * t), np.sin(k * omega * t)]
            return np.column_stack(cols)

        reg = np.diag([0.0, 0.0] + [1e-4 * len(t_arr)] * (2 * n_harm))
        masque = np.ones(len(t_arr), dtype=bool)
        coeffs = None
        for _ in range(3):
            A = build_design(t_arr[masque])
            coeffs = np.linalg.solve(A.T @ A + reg, A.T @ y_arr[masque])
            res = y_arr - build_design(t_arr) @ coeffs
            mad = max(0.15, float(np.median(np.abs(res))) * 1.4826)
            nouv = np.abs(res) <= 2.8 * mad
            if nouv.sum() >= max(4, len(t_arr) // 2):
                masque = nouv

        y_base = build_design(t_arr) @ coeffs
        reseau = None
        y_pred = y_base
        if neuronal and n_harm >= 1 and int(masque.sum()) >= 30 and float(np.std((y_arr - y_base)[masque])) > 0.08:
            omega_e = omega * cycles_elec if cycles_elec else None
            if omega_e:
                dt_med = float(np.median(np.diff(t_arr)))
                # Le cycle électrique n'est gardé que si l'échantillonnage le résout (4 points par période).
                if 2.0 * math.pi / omega_e < 4.0 * dt_med:
                    omega_e = None
            reseau = ReseauPEC(omega=omega, n_membres=n_membres, omega_elec=omega_e)
            residu = y_arr - y_base
            if couverture >= 1.5:
                # Au moins deux tours : on replie les mesures sur un seul tour de vis (moyenne par phase),
                # ce qui divise le bruit de seeing. Le réseau apprend sur les tours pairs et il est jugé
                # sur les tours impairs, puis il est ré-entraîné sur tous les tours.
                p_vis = 2.0 * math.pi / omega
                n_bins = int(np.clip(len(t_arr) // 6, 60, 720))
                pairs = (np.floor((t_arr - t_arr[0]) / p_vis).astype(int) % 2) == 0
                ta, ya, wa = cls._replier_par_phase(t_arr[masque & pairs], residu[masque & pairs], p_vis, n_bins)
                tb, yb, wb = cls._replier_par_phase(t_arr[masque & ~pairs], residu[masque & ~pairs], p_vis, n_bins)
                st = reseau.entrainer(ta, ya, poids=wa, t_val=tb, y_val=yb, poids_val=wb)
                if st["gain_validation"] >= 0.05:
                    tt, yy, ww = cls._replier_par_phase(t_arr[masque], residu[masque], p_vis, n_bins)
                    final = ReseauPEC(omega=omega, n_membres=n_membres, omega_elec=omega_e, graine=7)
                    final.entrainer(tt, yy, epochs=max(60, reseau.epochs_retenus), poids=ww, part_validation=0.0)
                    final.stats = dict(st, repliement_points=n_bins)
                    reseau = final
            else:
                st = reseau.entrainer(t_arr[masque], residu[masque], validation="blocs")
            if st["n_validation"] and st["gain_validation"] < 0.05:
                reseau = None
            else:
                p_res, _ = reseau.predire_avec_vitesse(t_arr)
                # Ré-estimation conjointe de la dérive et des harmoniques sur (y - réseau)
                A_m = build_design(t_arr[masque])
                coeffs_j = np.linalg.solve(A_m.T @ A_m + reg, A_m.T @ (y_arr - p_res)[masque])
                y_cand = build_design(t_arr) @ coeffs_j + p_res
                if float(np.sum((y_arr[masque] - y_cand[masque]) ** 2)) < float(np.sum((y_arr[masque] - y_base[masque]) ** 2)) * 0.98:
                    coeffs = coeffs_j
                    y_pred = y_cand
                else:
                    reseau = None

        ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))
        ss_res = float(np.sum((y_arr - y_pred) ** 2))
        r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-6 else 1.0
        vitesse_a = cls._fn_vitesse_loi(coeffs, reseau, omega)

        if reseau is not None:
            modele_nom = f"MLP Neuronal (ensemble de {len(reseau.membres)}) + {n_harm} Harmoniques EQ5"
        elif n_harm:
            modele_nom = f"Linéaire + {n_harm} Harmoniques vis EQ5"
        else:
            modele_nom = "Linéaire robuste"
        return coeffs, reseau, r2, vitesse_a, modele_nom

    @staticmethod
    def _replier_par_phase(t, y, periode_s: float, n_bins: int):
        """Moyenne des mesures par phase de la vis : renvoie (t du centre de chaque case, moyenne, effectif)."""
        idx = np.minimum((np.mod(t, periode_s) / periode_s * n_bins).astype(int), n_bins - 1)
        n = np.bincount(idx, minlength=n_bins).astype(float)
        s = np.bincount(idx, weights=y, minlength=n_bins)
        ok = n > 0
        centres = (np.arange(n_bins) + 0.5) * periode_s / n_bins
        return centres[ok], s[ok] / n[ok], n[ok]

    def predire_compensation_a(self, t_abs: float = None) -> tuple[float, float]:
        """Retourne le taux de compensation (RA, DEC en \"/s) évalué à l'instant t_abs."""
        if not self.loi_suivi:
            return self.compensation
        t_rel = (time.monotonic() if t_abs is None else t_abs) - self.loi_suivi["t0"]
        cra = float(np.clip(-self.loi_suivi["fn_v_ra"](t_rel), -12.0, 12.0))
        cdec = float(np.clip(-self.loi_suivi["fn_v_dec"](t_rel), -12.0, 12.0))
        return cra, cdec

    def _reconstruire_fns(self) -> None:
        """Recalcule les fonctions de vitesse à partir de la loi active (coefficients, réseaux, gains)."""
        l = self.loi_suivi
        omega = 2.0 * math.pi / max(10.0, float(l["periode_vis_s"]))
        for axe in ("ra", "dec"):
            l[f"fn_v_{axe}"] = self._fn_vitesse_loi(
                l[f"coeffs_{axe}"], self._nn.get(axe), omega,
                float(l.get(f"gain_nn_{axe}", 1.0)), float(l.get("horizon_s", 0.0)),
                float(l.get(f"courbure_{axe}", 0.0)), float(l.get("t_courbure", 0.0)),
                self._mouvement_cible(axe),
            )

    def _mouvement_cible(self, axe: str) -> tuple[float, float]:
        m = (self.loi_suivi or {}).get("mouvement_cible") or {}
        return float(m.get(f"v_{axe}", 0.0)), float(m.get(f"a_{axe}", 0.0))

    def _deplacement_cible(self, axe: str, t_rel) -> np.ndarray:
        """Part de l'erreur due au mouvement propre de la cible (") depuis l'origine de la loi."""
        v, a = self._mouvement_cible(axe)
        t_rel = np.asarray(t_rel, dtype=float)
        return -(v * t_rel + 0.5 * a * t_rel * t_rel)

    def definir_mouvement_cible(self, nom: str = None, v_ra: float = 0.0, v_dec: float = 0.0,
                                a_ra: float = 0.0, a_dec: float = 0.0) -> None:
        """Donne à la loi le mouvement de la cible par rapport aux étoiles (" de coordonnée par seconde,
        et par seconde² ; voir ephemerides.vitesse_apparente). Le mouvement appris par la monture n'est
        pas touché : changer de cible change seulement ce terme, sans réapprendre."""
        mvt = {"nom": nom, "v_ra": float(v_ra), "v_dec": float(v_dec), "a_ra": float(a_ra), "a_dec": float(a_dec)}
        self._mouvement_en_attente = mvt
        if self.loi_suivi:
            self.loi_suivi["mouvement_cible"] = mvt
            if self._adapt is not None:
                self._adapt["ref"] = None
            self._reconstruire_fns()

    def actualiser_derive_en_ligne(self, err_ra_arcsec: float, err_dec_arcsec: float,
                                   dt_s: float, alpha: float = 0.12) -> None:
        """Ancienne mise à jour de la seule pente (gardée pour compatibilité ; voir observer_suivi)."""
        if not self.loi_suivi or dt_s < 0.4:
            return
        self.loi_suivi["coeffs_ra"][1] += float(np.clip(err_ra_arcsec / dt_s, -0.5, 0.5)) * alpha
        self.loi_suivi["coeffs_dec"][1] += float(np.clip(err_dec_arcsec / dt_s, -0.5, 0.5)) * alpha
        self._reconstruire_fns()

    def apprendre_depuis_mesures(self, t0: float, t_arr: np.ndarray, eras: np.ndarray, edecs: np.ndarray,
                                 periode_vis_s: float = PERIODE_VIS_EQ5_S, neuronal: bool = True,
                                 cycles_elec: int = None, horizon_s: float = 1.0,
                                 max_exc: float = 0.0) -> dict:
        """Construit la loi de suivi à partir d'une série d'erreurs déjà mesurée (t relatif à t0)."""
        t_arr = np.asarray(t_arr, dtype=float)
        mvt = getattr(self, "_mouvement_en_attente", None)
        if mvt is None and self.loi_suivi:
            mvt = self.loi_suivi.get("mouvement_cible")
        self.loi_suivi = {"mouvement_cible": mvt}
        eras = np.asarray(eras, dtype=float) - self._deplacement_cible("ra", t_arr)
        edecs = np.asarray(edecs, dtype=float) - self._deplacement_cible("dec", t_arr)
        c_ra, nn_ra, r2_ra, _, nom_ra = self._ajuster_serie(t_arr, eras, periode_vis_s, neuronal, cycles_elec)
        c_dec, nn_dec, r2_dec, _, nom_dec = self._ajuster_serie(t_arr, edecs, periode_vis_s, neuronal, cycles_elec)
        nom_m = nom_ra if "Neuronal" in nom_ra else nom_dec
        r2_tot = 0.5 * (r2_ra + r2_dec)
        self._nn = {"ra": nn_ra, "dec": nn_dec}
        self._adapt = None
        self.loi_suivi = {
            "version": 2,
            "t0": t0,
            "periode_vis_s": float(periode_vis_s),
            "cycles_elec": cycles_elec,
            "horizon_s": float(horizon_s),
            "coeffs_ra": c_ra.tolist(),
            "coeffs_dec": c_dec.tolist(),
            "gain_nn_ra": 1.0,
            "gain_nn_dec": 1.0,
            "nn_ra": nn_ra.vers_dict() if nn_ra else None,
            "nn_dec": nn_dec.vers_dict() if nn_dec else None,
            "r2_ra": r2_ra,
            "r2_dec": r2_dec,
            "modele": nom_m,
            "nb_points": len(t_arr),
            "duree_s": float(t_arr[-1]),
            "mouvement_cible": mvt,
        }
        self._reconstruire_fns()
        comp_ra, comp_dec = self.predire_compensation_a(t0 + float(t_arr[-1]))
        self.compensation = (comp_ra, comp_dec)
        return {
            "v_ra_arcsec_s": comp_ra,
            "v_dec_arcsec_s": comp_dec,
            "derive_totale_arcsec_s": math.hypot(comp_ra, comp_dec),
            "r2": r2_tot,
            "fiable": r2_tot >= 0.72 and ("Harmonique" in nom_m or "Neuronal" in nom_m),
            "max_excursion_px": max_exc,
            "modele": nom_m,
            "nb_points": len(t_arr),
            "duree_s": float(t_arr[-1]),
        }

    def apprendre_derive(self, monture: Monture, detecter_xy, duree_s: float = 20.0,
                         intervalle_s: float = 0.25, periode_vis_s: float = PERIODE_VIS_EQ5_S,
                         neuronal: bool = True, maintenir_centre: bool = True,
                         sauver_chemin: str = None, stop=None, rappel=None,
                         cycles_elec: int = None, horizon_s: float = 1.0) -> dict:
        """Mesure la dérive sur 1 caméra en gardant l'astre centré, entraîne (Fourier + réseau) et active :Tc#."""
        if self.matrice_inv is None:
            raise RuntimeError("calibre d'abord les axes caméra avant d'apprendre la dérive")
        monture.definir_compensation(0.0, 0.0)
        t0, t_arr, eras, edecs, max_exc = self._collecter_mesures(
            detecter_xy, duree_s, intervalle_s, stop=stop, rappel=rappel,
            monture=monture, maintenir_centre=maintenir_centre,
        )
        info = self.apprendre_depuis_mesures(t0, t_arr, eras, edecs, periode_vis_s, neuronal,
                                             cycles_elec, horizon_s, max_exc)
        if sauver_chemin and ("Harmonique" in info["modele"] or "Neuronal" in info["modele"]):
            self.sauver_loi(sauver_chemin)
        comp_ra, comp_dec = self.predire_compensation_a(time.monotonic())
        self.compensation = (comp_ra, comp_dec)
        monture.definir_compensation(comp_ra, comp_dec)
        info.update(v_ra_arcsec_s=comp_ra, v_dec_arcsec_s=comp_dec,
                    derive_totale_arcsec_s=math.hypot(comp_ra, comp_dec))
        return info

    def resynchroniser_phase(self, monture: Monture, detecter_xy, duree_s: float = None,
                             intervalle_s: float = 0.25, stop=None, rappel=None) -> dict:
        """Recale la phase mécanique de la vis et la dérive locale sur une loi PEC déjà chargée.

        Par défaut on mesure 40 % d'un tour de vis (4 min sur une EQ5) : en simulation avec un seeing
        réaliste, une série de 12 à 60 s ressemble à plusieurs endroits de la vis et la phase est ambiguë.
        """
        if duree_s is None:
            duree_s = 0.4 * max(10.0, float(self.loi_suivi["periode_vis_s"])) if self.loi_suivi else 240.0
        if self.matrice_inv is None:
            raise RuntimeError("calibre d'abord les axes caméra")
        if not self.loi_suivi:
            raise RuntimeError("aucune loi PEC chargée à resynchroniser")
        monture.definir_compensation(0.0, 0.0)
        t0, t_arr, eras, edecs, _ = self._collecter_mesures(
            detecter_xy, duree_s, intervalle_s, stop=stop, rappel=rappel,
            monture=monture, maintenir_centre=True,
        )
        return self.resynchroniser_depuis_mesures(t0, t_arr, eras, edecs, monture)

    def resynchroniser_depuis_mesures(self, t0: float, t_arr, eras, edecs, monture: Monture = None) -> dict:
        """Cherche la phase de la vis qui explique le mieux une courte série (grille puis affinage)."""
        t_arr = np.asarray(t_arr, dtype=float)
        p_vis = max(10.0, float(self.loi_suivi["periode_vis_s"]))
        omega = 2.0 * math.pi / p_vis
        c_ra = np.asarray(self.loi_suivi["coeffs_ra"], dtype=float)
        c_dec = np.asarray(self.loi_suivi["coeffs_dec"], dtype=float)
        nn_ra, nn_dec = self._nn.get("ra"), self._nn.get("dec")
        g_ra = float(self.loi_suivi.get("gain_nn_ra", 1.0))
        g_dec = float(self.loi_suivi.get("gain_nn_dec", 1.0))

        def eval_periodique(c, nn, gain, tv):
            val = np.zeros_like(tv)
            for idx_k in range(max(0, (len(c) - 2) // 2)):
                kw = float(idx_k + 1) * omega
                val += c[2 + 2 * idx_k] * np.cos(kw * tv) + c[3 + 2 * idx_k] * np.sin(kw * tv)
            if nn is not None and gain:
                val += gain * nn.predire_avec_vitesse(tv)[0]
            return val

        x_lin = np.column_stack([np.ones_like(t_arr), t_arr])
        # La dérive est ré-estimée, mais tenue près de celle apprise (elle varie peu d'une nuit à l'autre) :
        # sans cette retenue, sur une série courte, la dérive libre avale le signal de la vis.
        sig_bruit, sig_pente = 0.7, 0.01
        retenue = math.sqrt(len(t_arr)) * sig_bruit / sig_pente / max(1.0, float(np.ptp(t_arr)))
        x_aug = np.vstack([x_lin, [0.0, retenue]])

        def pente_retenue(res, b0):
            b, *_ = np.linalg.lstsq(x_aug, np.append(res, retenue * b0), rcond=None)
            return b

        def essai(phi):
            tv = t_arr + phi
            res_ra = eras - eval_periodique(c_ra, nn_ra, g_ra, tv)
            res_dec = edecs - eval_periodique(c_dec, nn_dec, g_dec, tv)
            b_ra = pente_retenue(res_ra, float(c_ra[1]))
            b_dec = pente_retenue(res_dec, float(c_dec[1]))
            err = float(np.mean((res_ra - x_lin @ b_ra) ** 2 + (res_dec - x_lin @ b_dec) ** 2))
            return err, float(b_ra[1]), float(b_dec[1])

        grille = np.linspace(0.0, p_vis, 120, endpoint=False)
        errs = [essai(phi)[0] for phi in grille]
        i_best = int(np.argmin(errs))
        # Affinage autour du meilleur point de la grille (le pas de grille vaut P/120, soit 5 s sur une EQ5).
        pas = p_vis / 120.0
        fins = grille[i_best] + np.linspace(-pas, pas, 21)
        candidats = [(essai(phi), phi) for phi in fins]
        (err_min, v_ra_loc, v_dec_loc), best_phi = min(candidats, key=lambda c: c[0][0])
        best_phi = float(best_phi % p_vis)
        err_med = max(float(np.median(errs)), 1e-6)
        confiance = float(np.clip(1.0 - err_min / err_med, 0.0, 1.0))
        c_ra[1] = v_ra_loc
        c_dec[1] = v_dec_loc
        self.loi_suivi["t0"] = t0 - best_phi
        self.loi_suivi["coeffs_ra"] = c_ra.tolist()
        self.loi_suivi["coeffs_dec"] = c_dec.tolist()
        self._reconstruire_fns()
        self.reinitialiser_reference_adaptation()

        comp_ra, comp_dec = self.predire_compensation_a(t0 + float(t_arr[-1]) if monture is None else None)
        self.compensation = (comp_ra, comp_dec)
        if monture is not None:
            monture.definir_compensation(comp_ra, comp_dec)
        return {
            "phase_s": best_phi,
            "confiance": round(confiance, 3),
            "v_ra_arcsec_s": comp_ra,
            "v_dec_arcsec_s": comp_dec,
            "rms_res_arcsec": math.sqrt(max(err_min, 0.0)),
            "nb_points": len(t_arr),
            "modele": self.loi_suivi["modele"],
        }

    def sauver_loi(self, chemin: str = CHEMIN_PEC_DEFAUT) -> None:
        if not self.loi_suivi or not chemin:
            return
        data = {k: v for k, v in self.loi_suivi.items() if k not in ("fn_v_ra", "fn_v_dec")}
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def charger_loi(self, chemin: str = CHEMIN_PEC_DEFAUT) -> bool:
        if not chemin or not os.path.isfile(chemin):
            return False
        with open(chemin, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._nn = {axe: (ReseauPEC.depuis_dict(data[f"nn_{axe}"]) if data.get(f"nn_{axe}") else None)
                    for axe in ("ra", "dec")}
        data["t0"] = time.monotonic()
        # La loi enregistrée a pu être apprise sur une autre cible : on garde la cible actuelle.
        if self._mouvement_en_attente is not None:
            data["mouvement_cible"] = self._mouvement_en_attente
        self.loi_suivi = data
        self._adapt = None
        self._reconstruire_fns()
        return True

    # ----- Apprentissage en continu pendant le suivi -----

    def demarrer_adaptation(self) -> None:
        """Active l'apprentissage en continu : à chaque mesure de suivi, la dérive, les harmoniques
        et le poids du réseau sont recalés par un filtre de Kalman sur l'erreur qui reste."""
        self._adapt = {"ref": None}

    def arreter_adaptation(self) -> None:
        self._adapt = None

    def reinitialiser_reference_adaptation(self) -> None:
        """À appeler quand la position de référence du suivi change."""
        if self._adapt is not None:
            self._adapt["ref"] = None

    def _regresseur(self, axe: str, t_rel: float) -> np.ndarray:
        l = self.loi_suivi
        c = l[f"coeffs_{axe}"]
        omega = 2.0 * math.pi / max(10.0, float(l["periode_vis_s"]))
        phi = [t_rel, 0.5 * (t_rel - float(l.get("t_courbure", 0.0))) ** 2]
        for k in range(1, max(0, (len(c) - 2) // 2) + 1):
            phi += [math.cos(k * omega * t_rel), math.sin(k * omega * t_rel)]
        nn = self._nn.get(axe)
        phi.append(float(nn.predire_avec_vitesse(t_rel)[0][0]) if nn is not None else 0.0)
        return np.asarray(phi, dtype=float)

    def observer_suivi(self, err_ra: float, err_dec: float, t_abs: float = None):
        """Intègre une mesure de suivi (écart à la référence, en ") et recale la loi active."""
        if not self.loi_suivi or self._adapt is None:
            return None
        t_rel = (time.monotonic() if t_abs is None else t_abs) - self.loi_suivi["t0"]
        a = self._adapt
        obs = {"ra": float(err_ra), "dec": float(err_dec)}
        if a["ref"] is None:
            a.update(ref=t_rel, o_ref=obs, cumul={"ra": 0.0, "dec": 0.0}, comp={"ra": 0.0, "dec": 0.0}, axes={})
            if not any(self.loi_suivi.get(f"courbure_{x}") for x in ("ra", "dec")):
                self.loi_suivi["t_courbure"] = t_rel
            for axe in ("ra", "dec"):
                c = self.loi_suivi[f"coeffs_{axe}"]
                n = max(0, (len(c) - 2) // 2)
                phi = self._regresseur(axe, t_rel)
                a["axes"][axe] = {
                    # État : [décalage de la référence, dérive, courbure de la dérive, harmoniques…, gain du
                    # réseau]. Le décalage absorbe le bruit de la toute première mesure, prise comme référence ;
                    # la courbure suit la réfraction et la mise en station, qui changent avec la hauteur.
                    "theta": np.asarray([0.0, c[1], float(self.loi_suivi.get(f"courbure_{axe}", 0.0))] + list(c[2:])
                                        + [float(self.loi_suivi.get(f"gain_nn_{axe}", 1.0))], dtype=float),
                    # Confiance de départ : décalage 1", dérive 0,001"/s, courbure 5e-6"/s², harmoniques 0,2", gain 0,14.
                    "P": np.diag([1.0, 1e-6, 2.5e-11] + [0.04] * (2 * n) + [0.02]),
                    "q": np.asarray([1e-5, 1e-10, 1e-15] + [1e-6] * (2 * n) + [1e-6]),
                    "phi_ref": phi, "phi_prec": phi, "t_prec": t_rel, "t_ref": t_rel, "sig2": 0.5,
                }
            return None
        bilan = {}
        maj = t_rel - a.get("t_maj", -math.inf) >= a.get("periode_maj_s", 1.0)
        for axe in ("ra", "dec"):
            ax = a["axes"][axe]
            phi = self._regresseur(axe, t_rel)
            # Déplacement retiré par la compensation depuis la mesure précédente, avec la loi alors active.
            a["comp"][axe] += float((phi - ax["phi_prec"]) @ ax["theta"][1:])
            a["comp"][axe] += float(self._deplacement_cible(axe, t_rel) - self._deplacement_cible(axe, ax["t_prec"]))
            ax["phi_prec"], ax["t_prec"] = phi, t_rel
            # Bruit de mesure estimé sur l'écart entre deux mesures successives : l'erreur de la monture,
            # lente, s'annule dans la différence ; il ne reste que le seeing.
            if "obs_prec" in ax:
                dv = obs[axe] - ax["obs_prec"]
                ax["sig2"] = 0.99 * ax["sig2"] + 0.01 * min(0.5 * dv * dv, 25.0 * ax["sig2"])
            ax["obs_prec"] = obs[axe]
            if not maj:
                continue
            cible = (obs[axe] - a["o_ref"][axe]) - a["cumul"][axe] + a["comp"][axe]
            cible -= float(self._deplacement_cible(axe, t_rel) - self._deplacement_cible(axe, ax["t_ref"]))
            d = np.concatenate(([1.0], phi - ax["phi_ref"]))
            innov = cible - float(d @ ax["theta"])
            # Les mesures aberrantes sont écrêtées à 3 sigma.
            sig = math.sqrt(max(ax["sig2"], 0.01))
            innov_c = float(np.clip(innov, -3.0 * sig, 3.0 * sig))
            P = ax["P"]
            pd = P @ d
            # Le bruit de centroïde reste corrélé d'une mesure à la suivante : on le compte double.
            s_innov = float(d @ pd) + 2.0 * ax["sig2"]
            # Détection de changement : si l'erreur reste nettement plus grande que prévu pendant ~1 min
            # (charge déplacée, vis qui chauffe…), on rouvre l'incertitude sur les harmoniques et le gain.
            ax["surprise"] = 0.97 * ax.get("surprise", 1.0) + 0.03 * min(innov * innov / s_innov, 25.0)
            if ax["surprise"] > 3.0 and t_rel - ax.get("t_relance", -math.inf) > 60.0:
                bloc = slice(3, len(ax["theta"]))
                P[bloc, bloc] += np.eye(len(ax["theta"]) - 3) * 0.25
                ax["t_relance"] = t_rel
                ax["surprise"] = 1.0
                pd = P @ d
                s_innov = float(d @ pd) + 2.0 * ax["sig2"]
            gain = pd / s_innov
            ax["theta"] = ax["theta"] + gain * innov_c
            ax["theta"][-1] = float(np.clip(ax["theta"][-1], 0.0, 2.0))
            P = P - np.outer(gain, pd) + np.diag(ax["q"])
            ax["P"] = 0.5 * (P + P.T)
            c = self.loi_suivi[f"coeffs_{axe}"]
            th = ax["theta"]
            self.loi_suivi[f"coeffs_{axe}"] = [float(c[0]), float(th[1])] + th[3:-1].tolist()
            self.loi_suivi[f"courbure_{axe}"] = float(th[2])
            self.loi_suivi[f"gain_nn_{axe}"] = float(ax["theta"][-1])
            bilan[axe] = {"innovation": innov, "sigma": sig, "gain_reseau": float(ax["theta"][-1])}
        if maj:
            a["t_maj"] = t_rel
            self._reconstruire_fns()
        return bilan

    def corriger(self, monture: Monture, dx_px: float, dy_px: float,
                 max_ms: int = None, gain: float = None) -> tuple[int, int]:
        """Pousse la monture pour ramener l'erreur (cible - référence) vers (0, 0)."""
        if self.matrice_inv is None:
            raise RuntimeError("autoguideur non calibré")
        if math.hypot(dx_px, dy_px) < self.zone_morte_px:
            return 0, 0
        g = self.gain_p if gain is None else float(gain)
        borne = self.impulsion_max_ms if max_ms is None else int(max_ms)
        # Si cible est à +dx, on veut déplacer la cible de -dx
        t_ra_ms, t_dec_ms = self.matrice_inv @ np.array([-dx_px, -dy_px]) * g
        t_ra = int(round(max(-borne, min(borne, t_ra_ms))))
        t_dec = int(round(max(-borne, min(borne, t_dec_ms))))
        if t_ra != 0:
            monture.impulsion_guidage("w" if t_ra > 0 else "e", abs(t_ra))
        if t_dec != 0:
            monture.impulsion_guidage("n" if t_dec > 0 else "s", abs(t_dec))
        self.enregistrer_impulsions(t_ra * 7.5205 / 1000.0, t_dec * 7.5205 / 1000.0)
        return t_ra, t_dec

    def enregistrer_impulsions(self, d_ra_arcsec: float, d_dec_arcsec: float) -> None:
        """Déplacement (") produit par des impulsions de guidage, retiré par le filtre de la loi pour
        retrouver l'erreur propre de la monture."""
        self.derniere_impulsion = (float(d_ra_arcsec), float(d_dec_arcsec))
        if self._adapt is not None and self._adapt.get("ref") is not None:
            self._adapt["cumul"]["ra"] += float(d_ra_arcsec)
            self._adapt["cumul"]["dec"] += float(d_dec_arcsec)

    def dither(self, monture: Monture, rayon_px: float = 8.0, rng=None) -> tuple[int, int]:
        """Décalage aléatoire entre deux poses longues pour casser le bruit fixe."""
        if self.matrice_inv is None:
            raise RuntimeError("autoguideur non calibré")
        rng = rng or np.random.default_rng()
        ang = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.35 * rayon_px, rayon_px)
        return self.corriger(monture, r * math.cos(ang), r * math.sin(ang))
