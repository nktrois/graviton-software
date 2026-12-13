"""ASCOM Alpaca : piloter par le réseau local les montures, caméras, focusers et roues à filtres qui le
parlent (OnStep, ASCOM Remote, pilotes Alpaca des fabricants, ASIAIR, serveurs INDI-Alpaca…).

Découverte : un message UDP « alpacadiscovery1 » diffusé sur le port 32227 ; chaque serveur répond avec
son port HTTP. Puis /management/v1/configureddevices liste ses appareils, et chaque propriété ou
commande est une requête HTTP sur /api/v1/<type>/<numéro>/<nom> (GET pour lire, PUT pour agir), réponse
JSON avec « Value », « ErrorNumber », « ErrorMessage ». Bibliothèque standard seulement.
"""

import json
import socket
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

PORT_DECOUVERTE = 32227
TAILLE_BANDE = 4 << 20          # octets par bande quand une image doit être découpée


class ErreurAlpaca(RuntimeError):
    pass


def decouvrir(delai_s: float = 2.0, adresse_diffusion: str = "255.255.255.255") -> list[tuple[str, int]]:
    """Serveurs Alpaca du réseau local : [(adresse IP, port HTTP)]."""
    trouves = []
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        s.settimeout(0.3)
        s.sendto(b"alpacadiscovery1", (adresse_diffusion, PORT_DECOUVERTE))
        fin = time.monotonic() + delai_s
        while time.monotonic() < fin:
            try:
                donnees, (ip, _) = s.recvfrom(1024)
            except socket.timeout:
                continue
            try:
                port = int(json.loads(donnees.decode("utf-8"))["AlpacaPort"])
            except (ValueError, KeyError):
                continue
            if (ip, port) not in trouves:
                trouves.append((ip, port))
    finally:
        s.close()
    return trouves


class ClientAlpaca:
    """Connexion HTTP à un serveur Alpaca (adresse, port)."""

    _transaction = 0
    _verrou = threading.Lock()

    def __init__(self, hote: str, port: int = 0, delai_s: float = 10.0, client_id: int = 4242):
        # Une adresse complète (https://passerelle:9443/alpaca) sert telle quelle : c'est le cas d'un
        # serveur relais (reverse proxy, Tailscale…) devant le pont, que la découverte réseau ne voit pas.
        self.base = hote.rstrip("/") if "://" in hote else f"http://{hote}:{int(port or 11111)}"
        self.delai_s = delai_s
        self.client_id = client_id

    def _numero(self) -> int:
        with ClientAlpaca._verrou:
            ClientAlpaca._transaction += 1
            return ClientAlpaca._transaction

    def _reponse(self, requete) -> dict:
        try:
            with urllib.request.urlopen(requete, timeout=self.delai_s) as r:
                d = json.loads(r.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise ErreurAlpaca(f"serveur Alpaca injoignable ({self.base}) : {e}") from e
        if d.get("ErrorNumber", 0):
            raise ErreurAlpaca(f"{d.get('ErrorMessage', 'erreur')} (code {d['ErrorNumber']})")
        return d

    def appareils(self) -> list[dict]:
        """[{"DeviceName", "DeviceType", "DeviceNumber", "UniqueID"}, …]"""
        url = f"{self.base}/management/v1/configureddevices?ClientID={self.client_id}&ClientTransactionID={self._numero()}"
        return list(self._reponse(urllib.request.Request(url)).get("Value", []))

    def lire(self, type_: str, numero: int, nom: str, **params):
        q = {"ClientID": self.client_id, "ClientTransactionID": self._numero(), **params}
        url = f"{self.base}/api/v1/{type_.lower()}/{int(numero)}/{nom.lower()}?{urllib.parse.urlencode(q)}"
        return self._reponse(urllib.request.Request(url)).get("Value")

    def ecrire(self, type_: str, numero: int, nom: str, **params):
        q = {"ClientID": self.client_id, "ClientTransactionID": self._numero()}
        q.update({k: (str(v).lower() if isinstance(v, bool) else v) for k, v in params.items()})
        corps = urllib.parse.urlencode(q).encode("ascii")
        url = f"{self.base}/api/v1/{type_.lower()}/{int(numero)}/{nom.lower()}"
        req = urllib.request.Request(url, data=corps, method="PUT",
                                     headers={"Content-Type": "application/x-www-form-urlencoded"})
        return self._reponse(req).get("Value")

    def image_binaire(self, numero: int, octets_estimes: int = 0):
        """imagearray en binaire (« application/imagebytes ») : bien plus léger que le JSON.

        Certains antivirus (AVG, Avast…) inspectent le trafic HTTP et coupent les très grosses réponses.
        Si l'image entière n'arrive pas, elle est redemandée en bandes de lignes ; seul le pont Graviton
        comprend cette demande, un autre serveur l'ignore et renvoie l'image entière."""
        try:
            img, _ = self._image(numero)
            return img
        except (OSError, ErreurAlpaca) as e:
            if not isinstance(e, (ConnectionError, TimeoutError)) and "injoignable" not in str(e):
                raise
        n = max(2, -(-int(octets_estimes) // TAILLE_BANDE)) if octets_estimes else 8
        bandes = []
        for i in range(n):
            for essai in range(3):                # l'antivirus coupe parfois aussi une bande : on la redemande
                try:
                    img, en_bandes = self._image(numero, f"{i}/{n}")
                    break
                except (ConnectionError, TimeoutError):
                    if essai == 2:
                        raise ErreurAlpaca("l'image n'arrive pas : un antivirus (AVG, Avast…) coupe peut-être "
                                           "le trafic du réseau local, voir le guide (pont Alpaca)")
            if not en_bandes:
                return img                        # serveur sans bandes : il a renvoyé l'image entière
            bandes.append(img)
        return np.concatenate(bandes, axis=0)

    def _image(self, numero, bande=None):
        q = {"ClientID": self.client_id, "ClientTransactionID": self._numero()}
        if bande:
            q["GravitonBande"] = bande
        url = f"{self.base}/api/v1/camera/{int(numero)}/imagearray?{urllib.parse.urlencode(q)}"
        req = urllib.request.Request(url, headers={"Accept": "application/imagebytes"})
        try:
            with urllib.request.urlopen(req, timeout=max(self.delai_s, 60.0)) as r:
                type_contenu = r.headers.get("Content-Type", "")
                en_bandes = bool(r.headers.get("X-Graviton-Bande"))
                donnees = r.read()
        except urllib.error.URLError as e:
            raise ErreurAlpaca(f"serveur Alpaca injoignable ({self.base}) : {e}") from e
        if "imagebytes" not in type_contenu:
            d = json.loads(donnees.decode("utf-8"))
            if d.get("ErrorNumber", 0):
                raise ErreurAlpaca(d.get("ErrorMessage", "erreur"))
            return depuis_imagearray(np.array(d["Value"])), en_bandes
        return lire_imagebytes(donnees), en_bandes


# Types d'éléments du protocole imagebytes (ASCOM) → numpy
_TYPES = {1: np.int16, 2: np.int32, 3: np.float64, 4: np.float32, 5: np.uint8, 6: np.int8, 7: np.uint16,
          8: np.uint32, 9: np.int64, 10: np.uint64}


def depuis_imagearray(arr: np.ndarray) -> np.ndarray:
    """ImageArray Alpaca indexé [x][y] (largeur d'abord) → image numpy (hauteur, largeur[, plans])."""
    return np.ascontiguousarray(arr.transpose(1, 0, 2) if arr.ndim == 3 else arr.T)


def lire_imagebytes(donnees: bytes) -> np.ndarray:
    """En-tête de 44 octets (version, erreur, transactions, début des données, types, rang, dimensions),
    puis les pixels dans l'ordre de l'ImageArray [x][y] (le dernier indice varie le plus vite)."""
    (version, erreur, _cli, _srv, debut, _type_img, type_transmis, rang, d1, d2, d3) = struct.unpack_from("<11i", donnees)
    if erreur:
        raise ErreurAlpaca(donnees[debut:].decode("utf-8", "replace"))
    dims = [d1, d2, d3][:rang]
    arr = np.frombuffer(donnees, dtype=_TYPES[type_transmis], offset=debut, count=int(np.prod(dims)))
    return depuis_imagearray(arr.reshape(dims))         # dims = (largeur, hauteur[, plans])


def ecrire_imagebytes(img: np.ndarray, transaction: int = 0) -> bytes:
    """Inverse de lire_imagebytes. Les images entières tenant en 16 bits voyagent en 16 bits (la norme
    déclare alors des Int32 transmis en UInt16) : deux fois moins d'octets sur le réseau."""
    codes = {np.dtype(v): k for k, v in _TYPES.items()}
    if img.dtype.kind in "iu" and img.size and img.min() >= 0 and img.max() <= 65535:
        img = img.astype(np.uint16, copy=False)
    arr = img.transpose(1, 0, 2) if img.ndim == 3 else img.T          # (largeur, hauteur[, plans])
    dims = list(arr.shape) + [0] * (3 - arr.ndim)
    code = codes[arr.dtype]
    type_img = 2 if arr.dtype.kind in "iu" else code                    # ImageArray déclaré en Int32
    entete = struct.pack("<11i", 1, 0, 0, transaction, 44, type_img, code, arr.ndim, *dims)
    return entete + np.ascontiguousarray(arr).tobytes()


def bande_image(img: np.ndarray, demande: str):
    """Côté serveur : lignes de la bande « i/n » demandée par le client Graviton, ou None."""
    try:
        i, n = (int(x) for x in demande.split("/"))
    except (AttributeError, ValueError):
        return None
    if not 0 <= i < n:
        return None
    h = img.shape[0]
    return img[h * i // n: h * (i + 1) // n]
