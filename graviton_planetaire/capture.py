"""Enregistrement et lecture haute vitesse .SER v3 et poses longues .FITS pour l'imagerie planétaire."""

import datetime
import os
import re
import struct

import unicodedata

import numpy as np

from .nettete import centroide_planete, zone_planete

_SER_TAILLE_ENTETE = 178


# Matrices de Bayer : identifiant de couleur SER et code OpenCV qui donne les bonnes couleurs (OpenCV
# nomme ses codes d'après un autre coin de la matrice : RGGB se dématrice avec « BayerBG »).
SER_BAYER = {"RGGB": 8, "GRBG": 9, "GBRG": 10, "BGGR": 11}
_CV_BAYER = {8: "COLOR_BayerBG2RGB", 9: "COLOR_BayerGB2RGB", 10: "COLOR_BayerGR2RGB", 11: "COLOR_BayerRG2RGB"}


def dematricer(brut: np.ndarray, motif: str) -> np.ndarray:
    """Image couleur RGB à partir du brut d'une matrice de Bayer (RGGB, GRBG, GBRG, BGGR)."""
    import cv2
    return cv2.cvtColor(brut, getattr(cv2, _CV_BAYER[SER_BAYER[motif]]))


class EnregistreurSER:
    """Écrit un flux vidéo brut au format standard .SER v3 (compatible AutoStakkert / AstroSurface)."""

    def __init__(self, chemin: str, largeur: int, hauteur: int, couleur: bool = False,
                 suivi_roi: bool = False, roi_taille: tuple[int, int] = None, bayer: str = None):
        self.chemin = chemin
        # Brut d'une caméra couleur : un octet par pixel, la couleur se calcule à l'empilement.
        self.bayer = bayer if bayer in SER_BAYER else None
        self.largeur_src = int(largeur)
        self.hauteur_src = int(hauteur)
        self.couleur = bool(couleur)
        self.suivi_roi = bool(suivi_roi)
        if roi_taille is not None:
            self.largeur, self.hauteur = int(roi_taille[0]), int(roi_taille[1])
        else:
            self.largeur, self.hauteur = self.largeur_src, self.hauteur_src
        self.nb_frames = 0
        self._f = open(chemin, "wb")
        self._ecrire_entete(0)

    def _ecrire_entete(self, nb_frames: int):
        color_id = SER_BAYER[self.bayer] if self.bayer else (100 if self.couleur else 0)   # 0 MONO, 100 RGB
        entete = bytearray(_SER_TAILLE_ENTETE)
        entete[:14] = b"LUCAM-RECORDER"
        struct.pack_into(
            "<IIIIIII",
            entete,
            14,
            0,                   # LuID
            color_id,            # ColorID
            1,                   # LittleEndian
            self.largeur,
            self.hauteur,
            8,                   # PixelDepthPerPlane (uint8)
            int(nb_frames),
        )
        obs = b"Graviton".ljust(40, b"\x00")[:40]
        ins = b"Graviton-Planetaire".ljust(40, b"\x00")[:40]
        tel = b"EQ5".ljust(40, b"\x00")[:40]
        entete[42:82] = obs
        entete[82:122] = ins
        entete[122:162] = tel
        # DateTime & DateTimeUTC (ticks 100ns depuis 0001-01-01)
        ticks = int((datetime.datetime.now(datetime.timezone.utc) - datetime.datetime(1, 1, 1, tzinfo=datetime.timezone.utc)).total_seconds() * 10_000_000)
        struct.pack_into("<QQ", entete, 162, ticks, ticks)
        self._f.seek(0)
        self._f.write(entete)

    def _recadrer_roi(self, img: np.ndarray) -> np.ndarray:
        if (img.shape[1], img.shape[0]) == (self.largeur, self.hauteur):
            return img
        H, W = img.shape[:2]
        if self.suivi_roi:
            z = zone_planete(img)
            c = centroide_planete(img, z) if z else None
            cx, cy = c if c else (W / 2.0, H / 2.0)
        else:
            cx, cy = W / 2.0, H / 2.0
        x0 = max(0, min(W - self.largeur, int(round(cx - self.largeur / 2.0))))
        y0 = max(0, min(H - self.hauteur, int(round(cy - self.hauteur / 2.0))))
        return img[y0:y0 + self.hauteur, x0:x0 + self.largeur]

    def ajouter(self, img: np.ndarray):
        frame = self._recadrer_roi(img)
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)
        self._f.write(frame.tobytes())
        self.nb_frames += 1

    def fermer(self):
        if self._f and not self._f.closed:
            pos = self._f.tell()
            self._ecrire_entete(self.nb_frames)
            self._f.seek(pos)
            self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.fermer()


class LecteurSER:
    """Lecture d'un .SER image par image, sans tout charger : une capture planétaire plein capteur
    pèse des dizaines de gigaoctets."""

    def __init__(self, chemin: str):
        self._f = open(chemin, "rb")
        entete = self._f.read(_SER_TAILLE_ENTETE)
        if len(entete) < _SER_TAILLE_ENTETE or entete[:14] != b"LUCAM-RECORDER":
            self._f.close()
            raise ValueError("fichier SER invalide")
        _, self.color_id, _, self.largeur, self.hauteur, self.bpp, n = struct.unpack_from("<IIIIIII", entete, 14)
        self.motif = next((m for m, i in SER_BAYER.items() if i == self.color_id), None)
        self.canaux = 3 if self.color_id in (100, 101) else 1
        self.dtype = np.uint16 if self.bpp > 8 else np.uint8
        self.taille_image = self.largeur * self.hauteur * self.canaux * np.dtype(self.dtype).itemsize
        taille_fichier = os.fstat(self._f.fileno()).st_size
        self.nb_images = min(n, (taille_fichier - _SER_TAILLE_ENTETE) // max(1, self.taille_image))

    def image(self, i: int, dematricer_bayer: bool = True) -> np.ndarray:
        self._f.seek(_SER_TAILLE_ENTETE + i * self.taille_image)
        arr = np.frombuffer(self._f.read(self.taille_image), dtype=self.dtype)
        if self.canaux == 3:
            arr = arr.reshape((self.hauteur, self.largeur, 3))
            if self.color_id == 101:
                arr = arr[..., ::-1]
        else:
            arr = arr.reshape((self.hauteur, self.largeur))
            if self.motif and dematricer_bayer:
                return dematricer(arr, self.motif)
        return arr.copy()

    def __len__(self):
        return self.nb_images

    def fermer(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.fermer()


def lire_ser(chemin: str, max_frames: int = None) -> tuple[list[np.ndarray], dict]:
    """Lit un fichier .SER v3 et renvoie (frames, infos)."""
    with open(chemin, "rb") as f:
        entete = f.read(_SER_TAILLE_ENTETE)
        if len(entete) < _SER_TAILLE_ENTETE or entete[:14] != b"LUCAM-RECORDER":
            raise ValueError("fichier SER invalide")
        _, color_id, _, largeur, hauteur, bpp, nb_frames = struct.unpack_from("<IIIIIII", entete, 14)
        canaux = 3 if color_id in (100, 101) else 1
        dtype = np.uint16 if bpp > 8 else np.uint8
        if max_frames is not None:
            nb_frames = min(nb_frames, int(max_frames))
        taille_px = largeur * hauteur * canaux * np.dtype(dtype).itemsize
        frames = []
        for _ in range(nb_frames):
            brut = f.read(taille_px)
            if len(brut) < taille_px:
                break
            arr = np.frombuffer(brut, dtype=dtype)
            if canaux == 3:
                arr = arr.reshape((hauteur, largeur, 3))
                if color_id == 101:   # BGR -> RGB
                    arr = arr[..., ::-1]
            else:
                arr = arr.reshape((hauteur, largeur))
                motif = next((m for m, i in SER_BAYER.items() if i == color_id), None)
                if motif:
                    arr = dematricer(arr, motif)
            frames.append(arr.copy())
    if color_id in SER_BAYER.values():
        canaux = 3
    return frames, {"largeur": largeur, "hauteur": hauteur, "bpp": bpp, "canaux": canaux, "nb_frames": len(frames)}


def _ascii_fits(texte: str) -> str:
    """La norme FITS n'accepte que l'ASCII imprimable : « Mak 150 · ciel profond » → « Mak 150 - ciel profond »."""
    t = str(texte).replace("·", "-").replace("×", "x").replace("°", "d").replace("″", '"').replace("′", "'")
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii")
    return "".join(ch if 32 <= ord(ch) < 127 else " " for ch in t)


def _carte_fits(cle: str, valeur, commentaire: str = "") -> bytes:
    c = f"{cle[:8]:<8}= "
    if isinstance(valeur, np.bool_):
        valeur = bool(valeur)
    elif isinstance(valeur, np.integer):
        valeur = int(valeur)
    elif isinstance(valeur, np.floating):
        valeur = float(valeur)
    if isinstance(valeur, bool):
        v = f"{'T' if valeur else 'F':>20}"
    elif isinstance(valeur, int):
        v = f"{valeur:>20d}"
    elif isinstance(valeur, float):
        v = f"{valeur:>20.6f}"
    else:
        s = _ascii_fits(valeur).replace("'", "''")[:64]
        v = f"'{s:<8}'"
    ligne = f"{c}{v}"
    if commentaire:
        ligne += f" / {_ascii_fits(commentaire)}"
    return ligne[:80].ljust(80).encode("ascii")


def ecrire_fits(chemin: str, img: np.ndarray, entete: dict = None):
    """Écrit une image 2D ou 3D (RGB) au format FITS standard (blocs 2880 octets)."""
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        bitpix = 8
        fits_dtype = ">u1"
    elif arr.dtype == np.uint16:
        bitpix = 16
        fits_dtype = ">i2"
    else:
        bitpix = -32
        fits_dtype = ">f4"
        arr = arr.astype(np.float32)

    if arr.ndim == 3:
        # FITS place les axes (NAXIS1=W, NAXIS2=H, NAXIS3=3) -> ordre mémoire (3, H, W)
        data = np.transpose(arr, (2, 0, 1))
        naxis_dims = [arr.shape[1], arr.shape[0], arr.shape[2]]
    else:
        data = arr
        naxis_dims = [arr.shape[1], arr.shape[0]]

    cartes = [
        _carte_fits("SIMPLE", True, "Standard FITS"),
        _carte_fits("BITPIX", bitpix),
        _carte_fits("NAXIS", len(naxis_dims)),
    ]
    for i, dim in enumerate(naxis_dims, start=1):
        cartes.append(_carte_fits(f"NAXIS{i}", int(dim)))
    if bitpix == 16:
        cartes.append(_carte_fits("BZERO", 32768))
        cartes.append(_carte_fits("BSCALE", 1))
    # Les mots-clés de structure décrivent ce fichier-ci : ceux d'un en-tête relu ailleurs (BITPIX=16,
    # BZERO=32768 d'une pose brute) fausseraient la lecture d'une image en flottants.
    structure = {"SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "BZERO", "BSCALE", "EXTEND", "END"}
    entete_eff = {k: v for k, v in (entete or {}).items() if str(k).upper()[:8] not in structure}
    cles_up = {str(k).upper()[:8] for k in entete_eff}
    # La norme FITS place la ligne du bas en premier ; Graviton écrit celle du haut. Ce mot-clé (celui de
    # NINA et des pilotes de caméras) indique l'ordre aux autres logiciels, sinon l'image y apparaît en miroir.
    if "ROWORDER" not in cles_up:
        entete_eff["ROWORDER"] = "TOP-DOWN"
    if "DATE-OBS" not in cles_up:
        entete_eff["DATE-OBS"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    for k, v in entete_eff.items():
        cartes.append(_carte_fits(str(k).upper()[:8], v))
    cartes.append(b"END".ljust(80))

    hdr = b"".join(cartes)
    hdr += b" " * ((2880 - len(hdr) % 2880) % 2880)

    if bitpix == 16:
        brut = (data.astype(np.int32) - 32768).astype(fits_dtype).tobytes()
    else:
        brut = data.astype(fits_dtype).tobytes()
    pad = b"\x00" * ((2880 - len(brut) % 2880) % 2880)
    with open(chemin, "wb") as f:
        f.write(hdr)
        f.write(brut)
        f.write(pad)


def lire_fits(chemin: str) -> tuple[np.ndarray, dict]:
    """Lit un fichier FITS 2D ou 3D et renvoie (img, entete)."""
    with open(chemin, "rb") as f:
        hdr_blocs = []
        while True:
            bloc = f.read(2880)
            hdr_blocs.append(bloc)
            if b"END" + b" " * 77 in bloc:
                break
        hdr_txt = b"".join(hdr_blocs).decode("ascii", errors="ignore")
        cartes = {}
        for i in range(0, len(hdr_txt), 80):
            c = hdr_txt[i:i + 80]
            if c.startswith("END"):
                break
            if "=" in c[:10]:
                k, v = c.split("=", 1)
                k = k.strip()
                brut = v.strip()
                if brut.startswith("'"):
                    # Chaîne : jusqu'à l'apostrophe fermante ('' = apostrophe dans le texte) ; un « / »
                    # à l'intérieur n'est pas un commentaire (« Mak 150/1800 », « UV/IR-Cut »).
                    j, txt = 1, []
                    while j < len(brut):
                        if brut[j] == "'":
                            if j + 1 < len(brut) and brut[j + 1] == "'":
                                txt.append("'")
                                j += 2
                                continue
                            break
                        txt.append(brut[j])
                        j += 1
                    cartes[k] = "".join(txt).strip()
                    continue
                v = brut.split("/", 1)[0].strip()
                if v == "T":
                    cartes[k] = True
                elif v == "F":
                    cartes[k] = False
                elif v.startswith("'") and v.endswith("'"):
                    cartes[k] = v[1:-1].strip()
                else:
                    try:
                        cartes[k] = int(v)
                    except ValueError:
                        try:
                            cartes[k] = float(v)
                        except ValueError:
                            cartes[k] = v
        bitpix = int(cartes["BITPIX"])
        naxis = int(cartes["NAXIS"])
        dims = [int(cartes[f"NAXIS{k}"]) for k in range(1, naxis + 1)]
        bzero = float(cartes.get("BZERO", 0.0))
        bscale = float(cartes.get("BSCALE", 1.0))
        dt_map = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}
        dt = np.dtype(dt_map[bitpix])
        count = 1
        for d in dims:
            count *= d
        brut = f.read(count * dt.itemsize)
        arr = np.frombuffer(brut, dtype=dt)
        if naxis == 3:
            arr = arr.reshape((dims[2], dims[1], dims[0]))
            arr = np.transpose(arr, (1, 2, 0))
        else:
            arr = arr.reshape((dims[1], dims[0]))
        if bzero != 0 or bscale != 1:
            arr = arr.astype(np.float32) * bscale + bzero
            if bitpix == 16 and bzero == 32768 and bscale == 1:
                arr = np.clip(arr, 0, 65535).astype(np.uint16)
        # Fichier déclaré « bas en premier » (norme FITS) : on remet le haut en haut. Sans le mot-clé, on
        # garde l'ordre lu, celui des fichiers écrits par Graviton avant l'ajout de ROWORDER.
        if str(cartes.get("ROWORDER", "")).strip().upper() == "BOTTOM-UP":
            arr = arr[::-1] if naxis == 2 else arr[::-1, :, :]
        return arr.copy(), cartes


_RE_WINJUPOS = re.compile(r"(?<!\d)(20\d{2})-(\d{2})-(\d{2})-(\d{2})(\d{2})_(\d)(?!\d)")
_RE_ISO_SEP = re.compile(r"(?<!\d)(20\d{2})[-_](\d{2})[-_](\d{2})[T _-](\d{2})[-_:](\d{2})[-_:](\d{2})(?!\d)")
_RE_COMPACT = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})[_T-](\d{2})(\d{2})(\d{2})(?!\d)")


def extraire_horodatage_fichier(chemin: str, entete_fits: dict = None) -> tuple[float, str]:
    """Renvoie (timestamp_utc_s, source) fiable même après copie sur clé USB.

    Ordre de priorité :
      1. En-tête FITS (`DATE-OBS` + `TIME-OBS` éventuel, ou `EXPSTART` en MJD + demi-pose) ;
      2. Nom de fichier WinJUPOS (`YYYY-MM-DD-HHMM_d`, où `_d` = dixièmes de minute UTC) ;
      3. Nom de fichier horodaté (`YYYYMMDD_HHMMSS` ou `YYYY-MM-DD_HH-MM-SS`) ;
      4. Date système du fichier (`os.path.getmtime`) en dernier recours.
    """
    if entete_fits:
        date_obs = entete_fits.get("DATE-OBS")
        if isinstance(date_obs, str) and date_obs.strip():
            txt = date_obs.strip().rstrip("Z")
            time_obs = entete_fits.get("TIME-OBS")
            if "T" not in txt and isinstance(time_obs, str) and time_obs.strip():
                txt = f"{txt}T{time_obs.strip().rstrip('Z')}"
            try:
                dt = datetime.datetime.fromisoformat(txt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=datetime.timezone.utc)
                return dt.timestamp(), "FITS"
            except ValueError:
                pass
        expstart = entete_fits.get("EXPSTART")
        if expstart is not None:
            try:
                mjd = float(expstart)
                exptime = float(entete_fits.get("EXPTIME", 0.0) or 0.0)
                return (mjd - 40587.0) * 86400.0 + 0.5 * exptime, "FITS"
            except (TypeError, ValueError):
                pass

    nom = os.path.basename(chemin)
    m = _RE_WINJUPOS.search(nom)
    if m:
        y, mo, d, hh, mm, dix = map(int, m.groups())
        try:
            dt = datetime.datetime(y, mo, d, hh, mm, dix * 6, tzinfo=datetime.timezone.utc)
            return dt.timestamp(), "WinJUPOS"
        except ValueError:
            pass
    for rx in (_RE_ISO_SEP, _RE_COMPACT):
        m = rx.search(nom)
        if m:
            y, mo, d, hh, mm, ss = map(int, m.groups())
            try:
                dt = datetime.datetime(y, mo, d, hh, mm, ss, tzinfo=datetime.timezone.utc)
                return dt.timestamp(), "nom"
            except ValueError:
                pass

    return float(os.path.getmtime(chemin)), "fichier"
