"""Appareils ASCOM Alpaca vus comme des appareils Graviton : monture, focuser, caméra, roue à filtres.

Chaque classe reçoit un ClientAlpaca et le numéro de l'appareil sur le serveur ; elle parle le langage
de Graviton (degrés, millisecondes, « est »/« ouest »…) et traduit vers les propriétés ASCOM.
"""

import datetime
import json
import time

import numpy as np

from .alpaca import ClientAlpaca, ErreurAlpaca
from .camera import Camera, fenetre_capteur
from .focuser import Focuser
from .monture import Monture
from .roue_filtres import RoueFiltres

V_SID_DEG_S = 15.041 / 3600.0


def _essayer(f, defaut=None):
    try:
        return f()
    except (ErreurAlpaca, KeyError, TypeError, ValueError):
        return defaut


class _Appareil:
    TYPE = ""

    def __init__(self, client: ClientAlpaca, numero: int = 0):
        self.client, self.numero = client, int(numero)
        self.ecrire("connected", Connected=True)
        self.nom = _essayer(lambda: self.lire("name"), self.TYPE)

    def lire(self, nom, **p):
        return self.client.lire(self.TYPE, self.numero, nom, **p)

    def ecrire(self, nom, **p):
        return self.client.ecrire(self.TYPE, self.numero, nom, **p)

    def fermer(self):
        _essayer(lambda: self.ecrire("connected", Connected=False))


# ------------------------------------------------------------------ monture

class MontureAlpaca(_Appareil, Monture):
    """Monture ASCOM (Telescope). Graviton travaille en coordonnées de la date ; une monture qui annonce
    du J2000 (EquatorialSystem = 2) est convertie dans les deux sens."""

    TYPE = "telescope"
    VITESSES_MANUELLES = (0.5, 2.0, 8.0, 16.0, 64.0, 400.0)

    def __init__(self, client, numero=0):
        super().__init__(client, numero)
        self.j2000 = _essayer(lambda: int(self.lire("equatorialsystem")), 1) == 2
        self.peut = {k: bool(_essayer(lambda k=k: self.lire(k), False))
                     for k in ("canpulseguide", "canmoveaxis", "cansync", "canpark", "canunpark", "cansetpierside")}

    def _vers_monture(self, ra_deg, dec_deg):
        if self.j2000:
            from .catalogue_ciel import deprecesser
            return deprecesser(ra_deg, dec_deg, datetime.datetime.now(datetime.timezone.utc))
        return ra_deg, dec_deg

    def position(self):
        ra, dec = float(self.lire("rightascension")) * 15.0, float(self.lire("declination"))
        if self.j2000:
            from .catalogue_ciel import precesser
            ra, dec = precesser(ra, dec, datetime.datetime.now(datetime.timezone.utc))
        return ra % 360.0, dec

    def aller_a(self, ra_deg, dec_deg):
        ra, dec = self._vers_monture(ra_deg, dec_deg)
        if _essayer(lambda: self.lire("atpark"), False):
            self.ecrire("unpark")
        self.ecrire("tracking", Tracking=True)        # la norme ASCOM exige le suivi pour un pointage
        self.ecrire("slewtocoordinatesasync", RightAscension=(ra / 15.0) % 24.0, Declination=dec)

    def synchroniser(self, ra_deg, dec_deg):
        ra, dec = self._vers_monture(ra_deg, dec_deg)
        self.ecrire("synctocoordinates", RightAscension=(ra / 15.0) % 24.0, Declination=dec)

    def arreter(self):
        _essayer(lambda: self.ecrire("abortslew"))
        if self.peut["canmoveaxis"]:
            for axe in (0, 1):
                _essayer(lambda axe=axe: self.ecrire("moveaxis", Axis=axe, Rate=0))

    def en_mouvement(self):
        return bool(self.lire("slewing"))

    def suivi(self, mode):
        if mode == "off":
            self.ecrire("tracking", Tracking=False)
            return
        _essayer(lambda: self.ecrire("trackingrate", TrackingRate=1 if mode == "lunar" else 0))
        self.ecrire("tracking", Tracking=True)

    def impulsion_guidage(self, direction, duree_ms):
        d = {"n": 0, "s": 1, "e": 2, "w": 3}.get(direction.lower()[:1])
        if d is None:
            raise ValueError(f"direction invalide : {direction}")
        if int(duree_ms) > 0:
            self.ecrire("pulseguide", Direction=d, Duration=int(duree_ms))

    def vitesse_manuelle(self, ra_x_sidereal, dec_x_sidereal):
        if not self.peut["canmoveaxis"]:
            raise ErreurAlpaca("cette monture ne sait pas bouger à vitesse manuelle (MoveAxis)")
        self.ecrire("moveaxis", Axis=0, Rate=float(ra_x_sidereal) * V_SID_DEG_S)
        self.ecrire("moveaxis", Axis=1, Rate=float(dec_x_sidereal) * V_SID_DEG_S)

    def cote_pilier(self):
        cote = _essayer(lambda: int(self.lire("sideofpier")), -1)
        return {0: "est", 1: "ouest"}.get(cote)

    def definir_site_heure(self, latitude_deg, longitude_deg, moment=None):
        t = (moment or datetime.datetime.now(datetime.timezone.utc)).astimezone(datetime.timezone.utc)
        n = 0
        for nom, p in (("sitelatitude", {"SiteLatitude": latitude_deg}),
                       ("sitelongitude", {"SiteLongitude": longitude_deg}),
                       ("utcdate", {"UTCDate": t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")})):
            if _essayer(lambda nom=nom, p=p: (self.ecrire(nom, **p), True)[1], False):
                n += 1
        return n

    def position_depart(self, longitude_deg):
        # Une monture ASCOM connaît sa position (parc ou alignement) : on la sort seulement du parc.
        if _essayer(lambda: self.lire("atpark"), False) and self.peut["canunpark"]:
            self.ecrire("unpark")

    def parquer(self, longitude_deg):
        if self.peut["canpark"]:
            self.ecrire("park")
            return True
        return super().parquer(longitude_deg)

    def telemetrie(self):
        ra, dec = self.position()
        return {"mode_suivi": int(bool(_essayer(lambda: self.lire("tracking"), True))),
                "en_goto": self.en_mouvement(), "ra_deg": ra, "dec_deg": dec, "step_ra": 0, "step_dec": 0,
                "comp_ra_as": 0.0, "comp_dec_as": 0.0, "rtt_ms": 0.0}


# ------------------------------------------------------------------ focuser

class FocuserAlpaca(_Appareil, Focuser):
    TYPE = "focuser"

    def __init__(self, client, numero=0):
        super().__init__(client, numero)
        if not _essayer(lambda: self.lire("absolute"), True):
            raise ErreurAlpaca("focuser relatif : Graviton demande un focuser à position absolue")
        self.pas_max = int(_essayer(lambda: self.lire("maxstep"), 100000))

    def position(self):
        return int(self.lire("position"))

    def aller_a(self, position):
        self.ecrire("move", Position=int(max(0, min(self.pas_max, position))))

    def en_mouvement(self):
        return bool(self.lire("ismoving"))

    def arreter(self):
        _essayer(lambda: self.ecrire("halt"))

    def definir_position(self, position):
        raise ErreurAlpaca("ASCOM ne permet pas de redéfinir la position d'un focuser absolu")


# ------------------------------------------------------------------ roue à filtres

class RoueAlpaca(_Appareil, RoueFiltres):
    TYPE = "filterwheel"

    def filtres(self):
        return list(_essayer(lambda: self.lire("names"), []) or [])

    def courant(self):
        return int(self.lire("position"))

    def aller_a(self, index):
        self.ecrire("position", Position=int(index))
        fin = time.monotonic() + 60
        while int(_essayer(lambda: self.lire("position"), -1)) == -1 and time.monotonic() < fin:
            time.sleep(0.2)                        # -1 = la roue tourne encore

    # Les noms des filtres viennent du pilote de la roue ; Graviton garde seulement ses réglages
    # (offset de focus, pose) pour les filtres qui y portent le même nom.
    def ajouter(self, nom, offset_pas=0):
        pass

    def supprimer(self, nom):
        pass


# ------------------------------------------------------------------ caméra

_MOTIFS = {(0, 0): "RGGB", (1, 0): "GRBG", (0, 1): "GBRG", (1, 1): "BGGR"}


class CameraAlpaca(_Appareil, Camera):
    """Caméra ASCOM. Pas de vidéo dans Alpaca : l'aperçu est une pose courte, les poses longues sont
    rendues en 16 bits bruts (matrice de Bayer gardée, motif dans motif_bayer), comme pour une ZWO."""

    TYPE = "camera"

    def __init__(self, client, numero=0, couleur=True):
        super().__init__(client, numero)
        self.largeur_max = int(self.lire("cameraxsize"))
        self.hauteur_max = int(self.lire("cameraysize"))
        self.taille_pixel_um = float(_essayer(lambda: self.lire("pixelsizex"), 0.0)) or None
        type_capteur = int(_essayer(lambda: self.lire("sensortype"), 0))
        self.capteur_couleur = type_capteur >= 2
        self.motif_bayer = None
        if self.capteur_couleur:
            dx = int(_essayer(lambda: self.lire("bayeroffsetx"), 0))
            dy = int(_essayer(lambda: self.lire("bayeroffsety"), 0))
            self.motif_bayer = _MOTIFS.get((dx, dy), "RGGB")
        self.est_couleur = bool(couleur and self.capteur_couleur)
        self.adu_max = int(_essayer(lambda: self.lire("maxadu"), 65535))
        self.refroidie = bool(_essayer(lambda: self.lire("cansetccdtemperature"), False))
        self.binning, self.roi = 1, None
        self.largeur, self.hauteur = self.largeur_max, self.hauteur_max
        self.exposition_ms, self.gain = 100.0, None
        actions = _essayer(lambda: self.lire("supportedactions"), []) or []
        self.capture_sur_place = "graviton.capture_ser" in [str(a).lower() for a in actions]
        self.capture_distante = False
        self._appliquer_cadre()

    # --- capture SER sur le PC du télescope (pont Graviton seulement) ---

    def action(self, nom, **parametres):
        texte = self.ecrire("action", Action=nom, Parameters=json.dumps(parametres))
        return json.loads(texte) if texte else {}

    def lancer_capture_distante(self, duree_s, cible="", largeur=None, hauteur=None):
        """Lance une vidéo SER enregistrée sur place, à pleine vitesse ; rend l'état (fichier…)."""
        if not self.capture_sur_place:
            raise ErreurAlpaca("ce serveur Alpaca ne sait pas enregistrer de vidéo sur place (pont Graviton requis)")
        p = {"duree_s": float(duree_s), "cible": cible, "exposition_ms": self.exposition_ms}
        if self.gain is not None:
            p["gain"] = self.gain
        if largeur:
            p.update(largeur=int(largeur), hauteur=int(hauteur or largeur))
        etat = self.action("graviton.capture_ser", **p)
        self.capture_distante = True
        return etat

    def etat_capture_distante(self):
        etat = self.action("graviton.etat_capture")
        self.capture_distante = bool(etat.get("en_cours"))
        return etat

    def arreter_capture_distante(self):
        etat = self.action("graviton.arreter_capture")
        self.capture_distante = False
        return etat

    def _appliquer_cadre(self):
        b = self.binning
        _essayer(lambda: (self.ecrire("binx", BinX=b), self.ecrire("biny", BinY=b)))
        x0, y0, w, h = self.roi or (0, 0, self.largeur_max // b, self.hauteur_max // b)
        self.ecrire("startx", StartX=x0); self.ecrire("starty", StartY=y0)
        self.ecrire("numx", NumX=w); self.ecrire("numy", NumY=h)
        self.largeur, self.hauteur = w, h

    def definir_binning(self, binning):
        maxi = int(_essayer(lambda: self.lire("maxbinx"), 1))
        self.binning = max(1, min(maxi, int(binning)))
        self.roi = None
        self._appliquer_cadre()
        return self.binning

    def definir_roi(self, largeur=None, hauteur=None, cx=None, cy=None):
        if largeur is None:
            self.roi = None
        else:
            self.roi = fenetre_capteur(self.largeur_max // self.binning, self.hauteur_max // self.binning,
                                       largeur, hauteur, cx, cy)
        self._appliquer_cadre()
        return self.roi

    def deplacer_roi(self, dx, dy):
        if self.roi is None:
            return None
        x0, y0, w, h = self.roi
        return self.definir_roi(w, h, x0 + w / 2.0 + dx, y0 + h / 2.0 + dy)

    def regler(self, exposition_ms=None, gain=None):
        if exposition_ms is not None:
            self.exposition_ms = float(exposition_ms)
        if gain is not None:
            self.gain = int(gain)
            _essayer(lambda: self.ecrire("gain", Gain=int(gain)))

    def pose_longue(self, exposition_ms, stop=None):
        self.ecrire("startexposure", Duration=float(exposition_ms) / 1000.0, Light=True)
        fin = time.monotonic() + exposition_ms / 1000.0 + 60.0
        while not self.lire("imageready"):
            if stop is not None and stop.is_set():
                _essayer(lambda: self.ecrire("abortexposure"))
                raise InterruptedError("pose interrompue")
            if time.monotonic() > fin:
                raise TimeoutError("la caméra n'a pas rendu la pose")
            time.sleep(0.05 if exposition_ms < 2000 else 0.25)
        img = self.client.image_binaire(self.numero, self.largeur * self.hauteur * 2)
        return np.clip(img, 0, 65535).astype(np.uint16)

    def image(self):
        """Aperçu : pose courte ramenée en 8 bits, en couleur si le capteur l'est. Pendant une capture SER
        sur place, c'est une image de la vidéo en cours qui sert d'aperçu."""
        if self.capture_distante:
            try:
                self.action("graviton.apercu")
                brut = self.client.image_binaire(self.numero)
            except ErreurAlpaca:
                time.sleep(0.3)                    # première image pas encore là
                raise
            time.sleep(0.25)                       # aperçu léger : quatre images par seconde au plus
            if not self.etat_capture_distante().get("en_cours"):
                self.capture_distante = False
        else:
            brut = self.pose_longue(self.exposition_ms)
        echelle = 255.0 / max(1, self.adu_max)
        img8 = np.clip(brut.astype(np.float32) * echelle, 0, 255).astype(np.uint8)
        if self.est_couleur and self.motif_bayer and img8.ndim == 2:
            from .capture import dematricer
            return dematricer(img8, self.motif_bayer)
        return img8

    def temperature_c(self):
        return _essayer(lambda: float(self.lire("ccdtemperature")))

    def refroidissement(self):
        e = {"temperature": self.temperature_c() or 0.0, "puissance": 0.0, "actif": False, "consigne": None}
        if self.refroidie:
            e["puissance"] = float(_essayer(lambda: self.lire("coolerpower"), 0.0))
            e["actif"] = bool(_essayer(lambda: self.lire("cooleron"), False))
            e["consigne"] = _essayer(lambda: float(self.lire("setccdtemperature")))
        return e

    def regler_refroidissement(self, actif, consigne_c=None, anti_buee=None):
        if not self.refroidie:
            raise RuntimeError("cette caméra n'est pas refroidie")
        if consigne_c is not None:
            self.ecrire("setccdtemperature", SetCCDTemperature=float(consigne_c))
        self.ecrire("cooleron", CoolerOn=bool(actif))
