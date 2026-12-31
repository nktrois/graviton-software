"""Monture équatoriale : protocole LX200 (ESP32), simulateur EQ5 et autoguidage planétaire / stellaire."""

import math
import threading
import time

import numpy as np
import serial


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
                "step_ra": 0, "step_dec": 0, "rtt_ms": 0.0}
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
        self._mode_suivi = 1
        self._gm_connu = None
        self._gb_connu = None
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
            raise RuntimeError("pointage refusé par la monture" + self._raison_refus())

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
            return super().parquer(longitude_deg)
        if (self.etat_butees() or {}).get("actives"):
            # Le firmware a refusé ce trajet : ne pas le retenter par un simple GOTO.
            raise RuntimeError("parcage refusé par la monture" + self._raison_refus())
        return super().parquer(longitude_deg)

    def etat_butees(self) -> dict | None:
        """État des butées du firmware (:GB#, 0.4.0). None pour une monture qui ne connaît pas la commande."""
        if self._gb_connu is False:
            return None
        try:
            rep = self._cmd("GB", "#")
        except IOError:
            if self._gb_connu:
                raise
            self._gb_connu = False
            return None
        try:
            d = dict(mot.split("=", 1) for mot in rep.split()[1:])
            etat = {"actives": d["ACT"] == "1", "valides": d["VAL"] == "1", "origine": int(d["ORIG"]),
                    "ad_deg": float(d["RA"]), "dec_deg": float(d["DEC"]), "masque": int(d["MASK"]),
                    "zone": int(d["INZ"]), "zones": int(d["ZONES"]),
                    "limites": tuple(float(d[k]) for k in ("MIN_RA", "MAX_RA", "MIN_DEC", "MAX_DEC")), "demande": d.get("REQ", d.get("TRAJET", "NONE"))}
        except (KeyError, ValueError):
            raise IOError("état des butées illisible") from None
        self._gb_connu = True
        return etat

    def _raison_refus(self, trajet: bool = True) -> str:
        """Pourquoi la monture vient de refuser, en clair ; vide si elle ne le dit pas."""
        try:
            b = self.etat_butees()
        except IOError:
            return ""
        if not b:
            return ""
        if b["actives"] and b["origine"] != 1:
            return (" : position de départ à confirmer" if b["origine"] == 0
                    else " : position perdue après une coupure des moteurs, rallumer la monture en position de départ")
        if trajet and b["demande"].startswith("REFUS_"):
            return {"REFUS_ZONE": " : le trajet ou la cible touche une zone interdite",
                    "REFUS_LIMITE": " : la cible est au-delà d'une butée",
                    "REFUS_OCCUPE": " : un trajet est déjà en cours"}.get(b["demande"], "")
        if b["zone"] >= 0 or b["masque"] & 0x10:
            return " : elle est dans une zone interdite, la dégager à la raquette"
        if b["masque"] & 0x0F:
            return " : butée atteinte, la dégager à la raquette"
        return ""

    def confirmer_origine(self) -> None:
        """Fixe le zéro des butées. À n'appeler que si l'opérateur vient de voir la monture en position de départ."""
        if self._cmd("Td", "1char", prioritaire=True) != "1":
            raise IOError("arrêt du suivi refusé par la monture")
        if self._cmd("XOA", "#") != "OK" or self._cmd("XOC", "#") != "OK":
            raise IOError("position de départ refusée : la monture a déjà bougé, la rallumer en position de départ")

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
        if mode != "off" and reponse == "0":
            # Sans ce contrôle, Graviton croirait suivre alors que la monture est immobile.
            raise IOError("suivi refusé par la monture" + self._raison_refus(trajet=False))

    def etat_observation(self) -> tuple[int, bool, bool]:
        champs = self._cmd("GS", "#").split(",")
        # Butée et parc à la fin ; un dixième champ, s'il existe, signale un défaut.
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
                "step_ra": 0, "step_dec": 0, "rtt_ms": round(rtt, 2)}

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
                 longitude_deg: float = None,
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
        self._derive_ra = float(derive_ra_arcsec_s)
        self._derive_dec = float(derive_dec_arcsec_s)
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

        # Dérive de l'alignement et vitesse manuelle
        # « Ouest » (vitesse positive) emmène le tube vers l'ouest, là où l'AD est plus petite, comme sur la
        # vraie monture : le moteur tourne dans le sens du suivi (firmware 0.3.2).
        v_ra_arcsec = self._derive_ra - self._man_ra * self.V_SID_ARCSEC_S
        v_dec_arcsec = self._derive_dec + self._man_dec * self.V_SID_ARCSEC_S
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
        """Position réelle sur le ciel avec l'erreur périodique de la vis sans fin."""
        with self._verrou:
            self._avancer()
            ep = 0.0
            if self._mode_suivi != "off":
                dt_t0 = self._dernier - self._t0
                phase = 2.0 * math.pi * dt_t0 / self._ep_per
                if self._ep_amp:
                    ep += self._ep_amp * math.sin(phase)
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
                "rtt_ms": 0.15,
            }

    def fermer(self) -> None:
        pass


class Autoguideur:
    """Calibration caméra <-> AD/DEC et boucle de guidage PI."""

    def __init__(self, gain_p: float = 0.75, impulsion_max_ms: int = 1200, zone_morte_px: float = 0.4):
        self.gain_p = gain_p
        self.impulsion_max_ms = impulsion_max_ms
        self.zone_morte_px = zone_morte_px
        self.matrice_inv = None   # convertit (dx_px, dy_px) -> (impulsion_ra_ms, impulsion_dec_ms) signés
        self.echelle_cal = None
        self.derniere_impulsion = None   # déplacement (") en AD et Déc de la dernière correction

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
        self.derniere_impulsion = (t_ra * 7.5205 / 1000.0, t_dec * 7.5205 / 1000.0)
        return t_ra, t_dec

    def dither(self, monture: Monture, rayon_px: float = 8.0, rng=None) -> tuple[int, int]:
        """Décalage aléatoire entre deux poses longues pour casser le bruit fixe."""
        if self.matrice_inv is None:
            raise RuntimeError("autoguideur non calibré")
        rng = rng or np.random.default_rng()
        ang = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.35 * rayon_px, rayon_px)
        return self.corriger(monture, r * math.cos(ang), r * math.sin(ang))
