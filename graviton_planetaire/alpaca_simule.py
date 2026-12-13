"""Serveur ASCOM Alpaca simulé : une monture, un focuser, une caméra couleur et une roue à filtres.

Sert aux tests de bout en bout et à essayer l'écran Équipement sans matériel :

    python -m graviton_planetaire.alpaca_simule          # écoute sur le port 11111 et répond à la découverte
"""

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlparse

import numpy as np

from .alpaca import PORT_DECOUVERTE, bande_image, ecrire_imagebytes


class _Erreur(Exception):
    def __init__(self, code, texte):
        super().__init__(texte)
        self.code = code


class EtatSimule:
    """Ce que les appareils simulés savent d'eux-mêmes ; les tests le lisent pour vérifier les ordres."""

    def __init__(self, j2000=False):
        self.verrou = threading.Lock()
        self.connecte = {}
        # monture
        self.ra_h, self.dec = 6.0, 90.0
        self.suivi, self.vitesse_suivi, self.parquee = False, 0, True
        self.fin_pointage = 0.0
        self.j2000 = j2000
        self.impulsions, self.vitesses_axes = [], {0: 0.0, 1: 0.0}
        self.site = {}
        # focuser
        self.foc_pos, self.foc_fin = 25000, 0.0
        # caméra
        self.cam_l, self.cam_h = 64, 48
        self.cadre = {"startx": 0, "starty": 0, "numx": 64, "numy": 48, "binx": 1, "biny": 1}
        self.gain, self.fin_pose, self.pose_lancee = 100, 0.0, False
        self.froid, self.consigne, self.temp = False, 0.0, 18.0
        # Contrats de métadonnées/STOP pour le MCP, aucun démarrage de capture ajouté.
        self.capture_running, self.capture_files = False, []
        self.requests = []
        # roue
        self.filtres, self.roue_pos, self.roue_fin = ["L", "R", "G", "B"], 0, 0.0

    def image(self):
        """Image de test : la valeur dit où est le pixel (x + 100·y) pour vérifier l'orientation."""
        c = self.cadre
        y, x = np.mgrid[0:c["numy"], 0:c["numx"]]
        return ((x + c["startx"]) + 100 * (y + c["starty"])).astype(np.uint16)


def _valeur(p):
    """Le paramètre d'une écriture à un seul argument (en dehors des identifiants client)."""
    return next(v for k, v in p.items() if k.lower() not in ("clientid", "clienttransactionid"))


def _bool(v):
    return str(v).strip().lower() == "true"


def _telescope(e, nom, p, ecrire):
    maintenant = time.monotonic()
    if not ecrire:
        valeurs = {
            "rightascension": e.ra_h, "declination": e.dec, "tracking": e.suivi, "trackingrate": e.vitesse_suivi,
            "slewing": maintenant < e.fin_pointage, "atpark": e.parquee, "equatorialsystem": 2 if e.j2000 else 1,
            "sideofpier": 1 if ((e.ra_h - 6.0) % 24.0) < 12.0 else 0,
            "canpulseguide": True, "canmoveaxis": True, "cansync": True, "canpark": True, "canunpark": True,
            "cansetpierside": False,
        }
        if nom not in valeurs:
            raise _Erreur(1024, f"{nom} non géré")
        return valeurs[nom]
    if nom == "slewtocoordinatesasync":
        if e.parquee:
            raise _Erreur(1032, "monture parquée")
        e.ra_h, e.dec = float(p["RightAscension"]), float(p["Declination"])
        e.fin_pointage = maintenant + 0.3
    elif nom == "synctocoordinates":
        e.ra_h, e.dec = float(p["RightAscension"]), float(p["Declination"])
    elif nom == "abortslew":
        e.fin_pointage = 0.0
        e.vitesses_axes = {0: 0.0, 1: 0.0}  # comme PiloteMonture.abortslew du pont réel
    elif nom == "tracking":
        e.suivi = _bool(p["Tracking"])
    elif nom == "trackingrate":
        e.vitesse_suivi = int(p["TrackingRate"])
    elif nom == "pulseguide":
        e.impulsions.append((int(p["Direction"]), int(p["Duration"])))
    elif nom == "moveaxis":
        e.vitesses_axes[int(p["Axis"])] = float(p["Rate"])
    elif nom == "park":
        e.ra_h, e.dec, e.suivi, e.parquee = 6.0, 90.0, False, True
    elif nom == "unpark":
        e.parquee = False
    elif nom in ("sitelatitude", "sitelongitude", "utcdate"):
        e.site[nom] = _valeur(p)
    else:
        raise _Erreur(1024, f"{nom} non géré")


def _focuser(e, nom, p, ecrire):
    if not ecrire:
        valeurs = {"position": e.foc_pos, "ismoving": time.monotonic() < e.foc_fin, "absolute": True,
                   "maxstep": 50000, "temperature": 12.5}
        if nom not in valeurs:
            raise _Erreur(1024, f"{nom} non géré")
        return valeurs[nom]
    if nom == "move":
        e.foc_pos, e.foc_fin = int(p["Position"]), time.monotonic() + 0.2
    elif nom == "halt":
        e.foc_fin = 0.0
    else:
        raise _Erreur(1024, f"{nom} non géré")


def _camera(e, nom, p, ecrire):
    if not ecrire:
        valeurs = {"cameraxsize": e.cam_l, "cameraysize": e.cam_h, "pixelsizex": 2.9, "pixelsizey": 2.9,
                   "sensortype": 2, "bayeroffsetx": 0, "bayeroffsety": 0, "maxadu": 65535, "maxbinx": 2,
                   "gain": e.gain, "imageready": e.pose_lancee and time.monotonic() >= e.fin_pose,
                   "camerastate": 2 if e.pose_lancee and time.monotonic() < e.fin_pose else 0,
                   "supportedactions": ["graviton.fichiers", "graviton.etat_capture", "graviton.arreter_capture"],
                   "ccdtemperature": e.temp, "cansetccdtemperature": True, "cooleron": e.froid,
                   "coolerpower": 40.0 if e.froid else 0.0, "setccdtemperature": e.consigne, **e.cadre}
        if nom not in valeurs:
            raise _Erreur(1024, f"{nom} non géré")
        return valeurs[nom]
    if nom == "action":
        action = p.get("Action", "")
        if action == "graviton.fichiers":
            return json.dumps({"dossier": "SIMULATION", "fichiers": list(e.capture_files)})
        if action == "graviton.etat_capture":
            return json.dumps({"en_cours": e.capture_running})
        if action == "graviton.arreter_capture":
            e.capture_running = False
            return json.dumps({"en_cours": False})
        raise _Erreur(0x40C, "action inconnue")
    if nom in e.cadre:
        e.cadre[nom] = int(_valeur(p))
    elif nom == "gain":
        e.gain = int(p["Gain"])
    elif nom == "startexposure":
        e.pose_lancee, e.fin_pose = True, time.monotonic() + float(p["Duration"])
    elif nom == "abortexposure":
        e.pose_lancee = False
    elif nom == "cooleron":
        e.froid = _bool(p["CoolerOn"])
    elif nom == "setccdtemperature":
        e.consigne = float(p["SetCCDTemperature"])
    else:
        raise _Erreur(1024, f"{nom} non géré")


def _roue(e, nom, p, ecrire):
    if not ecrire:
        if nom == "names":
            return list(e.filtres)
        if nom == "position":
            return -1 if time.monotonic() < e.roue_fin else e.roue_pos
        raise _Erreur(1024, f"{nom} non géré")
    if nom == "position":
        e.roue_pos, e.roue_fin = int(p["Position"]), time.monotonic() + 0.2
    else:
        raise _Erreur(1024, f"{nom} non géré")


APPAREILS = {"telescope": ("Monture simulée", _telescope), "focuser": ("Focuser simulé", _focuser),
             "camera": ("Caméra simulée", _camera), "filterwheel": ("Roue simulée", _roue)}


def _gestionnaire(etat):
    class Gestionnaire(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _envoyer(self, valeur=None, code=0, texte="", transaction=0):
            d = {"ClientTransactionID": transaction, "ServerTransactionID": 1, "ErrorNumber": code,
                 "ErrorMessage": texte}
            if valeur is not None:
                d["Value"] = valeur
            corps = json.dumps(d).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def _traiter(self, ecrire):
            url = urlparse(self.path)
            p = dict(parse_qsl(url.query))
            if ecrire:
                n = int(self.headers.get("Content-Length", 0))
                p.update(parse_qsl(self.rfile.read(n).decode("ascii")))
            transaction = int({k.lower(): v for k, v in p.items()}.get("clienttransactionid", 0))
            morceaux = url.path.strip("/").split("/")
            if morceaux[:3] == ["management", "v1", "configureddevices"]:
                return self._envoyer([{"DeviceName": nom, "DeviceType": t.capitalize(), "DeviceNumber": 0,
                                       "UniqueID": f"graviton-simule-{t}"} for t, (nom, _) in APPAREILS.items()],
                                     transaction=transaction)
            if len(morceaux) != 5 or morceaux[:2] != ["api", "v1"] or morceaux[2] not in APPAREILS:
                self.send_error(404)
                return
            type_, nom = morceaux[2], morceaux[4]
            with etat.verrou:
                etat.requests.append(("PUT" if ecrire else "GET", type_, nom, dict(p)))
                if nom == "connected":
                    if ecrire:
                        etat.connecte[type_] = _bool(p["Connected"])
                        return self._envoyer(transaction=transaction)
                    return self._envoyer(etat.connecte.get(type_, False), transaction=transaction)
                if nom == "name":
                    return self._envoyer(APPAREILS[type_][0], transaction=transaction)
                if type_ == "camera" and nom == "imagearray" and not ecrire:
                    img = etat.image()
                    if "imagebytes" in self.headers.get("Accept", ""):
                        demande = next((v for k, v in p.items() if k.lower() == "gravitonbande"), None)
                        bande = bande_image(img, demande)
                        corps = ecrire_imagebytes(img if bande is None else bande, transaction)
                        self.send_response(200)
                        self.send_header("Content-Type", "application/imagebytes")
                        if bande is not None:
                            self.send_header("X-Graviton-Bande", demande)
                        self.send_header("Content-Length", str(len(corps)))
                        self.end_headers()
                        self.wfile.write(corps)
                        return
                    return self._envoyer(img.T.tolist(), transaction=transaction)
                try:
                    valeur = APPAREILS[type_][1](etat, nom, p, ecrire)
                except _Erreur as err:
                    return self._envoyer(code=err.code, texte=str(err), transaction=transaction)
                except (KeyError, ValueError) as err:
                    return self._envoyer(code=1025, texte=f"paramètre invalide : {err}", transaction=transaction)
            self._envoyer(valeur, transaction=transaction)

        def do_GET(self):
            self._traiter(False)

        def do_PUT(self):
            self._traiter(True)

    return Gestionnaire


class ServeurAlpacaSimule:
    def __init__(self, port=0, j2000=False, decouverte=False, port_decouverte=PORT_DECOUVERTE):
        self.etat = EtatSimule(j2000)
        self.http = ThreadingHTTPServer(("127.0.0.1" if not decouverte else "0.0.0.0", port),
                                        _gestionnaire(self.etat))
        self.port = self.http.server_address[1]
        self._udp = None
        if decouverte:
            self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._udp.bind(("", port_decouverte))
            self._udp.settimeout(0.5)
        self._fils = []
        self._actif = True

    def _repondre_decouverte(self):
        while self._actif:
            try:
                donnees, adresse = self._udp.recvfrom(64)
            except (socket.timeout, OSError):
                continue
            if donnees.startswith(b"alpacadiscovery"):
                self._udp.sendto(json.dumps({"AlpacaPort": self.port}).encode(), adresse)

    def demarrer(self):
        self._fils.append(threading.Thread(target=self.http.serve_forever, daemon=True))
        if self._udp is not None:
            self._fils.append(threading.Thread(target=self._repondre_decouverte, daemon=True))
        for f in self._fils:
            f.start()
        return self

    def arreter(self):
        self._actif = False
        self.http.shutdown()
        self.http.server_close()
        if self._udp is not None:
            self._udp.close()


if __name__ == "__main__":
    s = ServeurAlpacaSimule(port=11111, decouverte=True).demarrer()
    print(f"Serveur Alpaca simulé sur le port {s.port} (Ctrl+C pour arrêter)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        s.arreter()
