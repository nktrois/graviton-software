"""Caméra : ZWO réelle ou observatoire simulé (toutes planètes, satellites, dispersion ADC, champ d'étoiles, dérive)."""

import math
import time
import numpy as np

try:
    import cv2
except ImportError:          # le pont Alpaca d'un PC de télescope s'en passe ; la simulation en a besoin
    cv2 = None

from .ephemerides import decalage_tangentiel_arcsec


class Camera:
    largeur = 640
    hauteur = 480
    est_couleur = False

    def image(self) -> np.ndarray: ...
    def regler(self, exposition_ms: float = None, gain: int = None) -> None: ...
    def fermer(self) -> None: ...


def _satellites_autour(x: np.ndarray, y: np.ndarray, coords_flux) -> np.ndarray:
    """Dessine des satellites faibles ou étoiles compagnes ponctuels autour d'une planète."""
    couche = np.zeros_like(x, dtype=np.float32)
    for sx, sy, amp in coords_flux:
        couche += amp * np.exp(-(((x - sx) ** 2 + (y - sy) ** 2) / (2.0 * 0.018 ** 2)))
    return couche


def planete_modele(taille: int = 220, rng=None, couleur: bool = False, cible: str = "Jupiter") -> np.ndarray:
    """Génère un modèle synthétique réaliste selon la cible (Jupiter, Saturne, Mars, Vénus, Lune, Uranus, Neptune...)."""
    rng = rng or np.random.default_rng(1)
    y, x = np.mgrid[-1:1:taille * 1j, -1:1:taille * 1j]
    nom = (cible or "Jupiter").split()[0]

    def _ret(r, g, b):
        if couleur:
            return np.stack([r, g, b], axis=-1).astype(np.float32)
        return (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float32)

    if nom == "Saturne":
        # Globe doré aplati + anneaux inclinés avec division de Cassini + Titan faible
        ang = math.radians(-18.0)
        xr = x * math.cos(ang) - y * math.sin(ang)
        yr = x * math.sin(ang) + y * math.cos(ang)
        r_globe = np.hypot(x / 0.42, y / 0.38)
        globe = r_globe < 1.0
        mu = np.sqrt(np.clip(1.0 - r_globe * r_globe, 0.0, 1.0))
        bandes = 0.82 + 0.10 * np.sin(yr * 14.0)
        lum_g = np.where(globe, bandes * (0.40 + 0.60 * mu), 0.0)

        rho = np.hypot(xr / 0.94, yr / 0.30)
        en_anneau = (rho > 0.56) & (rho < 0.96)
        cassini = (rho > 0.77) & (rho < 0.82)
        anneau_profil = np.where(rho > 0.82, 0.72, 0.92)
        # L'anneau passe devant le globe pour yr > 0 et derrière pour yr < 0
        devant = yr >= 0
        anneau_vis = en_anneau & (~cassini) & ((~globe) | devant)
        lunes = _satellites_autour(x, y, [(0.88, -0.62, 0.055), (-0.82, 0.52, 0.025)])
        lum = np.where(anneau_vis, anneau_profil * 0.78, lum_g) + lunes
        r = lum * 1.06
        g = lum * 0.96
        b = lum * 0.74
        return _ret(r, g, b)

    if nom == "Mars":
        # Disque rouille + calotte polaire blanche + formations sombres type Syrtis Major
        r_d = np.hypot(x / 0.58, y / 0.57)
        disque = r_d < 1.0
        mu = np.sqrt(np.clip(1.0 - r_d * r_d, 0.0, 1.0))
        syrtis = np.exp(-(((x + 0.06) / 0.14) ** 2 + ((y - 0.02) / 0.22) ** 2))
        albedo = 0.88 - 0.36 * syrtis - 0.12 * np.sin(x * 7.0 + 0.4) * np.cos(y * 5.0)
        calotte = np.exp(-(((x) / 0.14) ** 2 + ((y + 0.50) / 0.06) ** 2))
        omb = 0.35 + 0.65 * mu
        r = np.where(disque, (albedo * 1.12 + 0.35 * calotte) * omb, 0.0)
        g = np.where(disque, (albedo * 0.64 + 0.60 * calotte) * omb, 0.0)
        b = np.where(disque, (albedo * 0.42 + 0.68 * calotte) * omb, 0.0)
        return _ret(r, g, b)

    if nom == "Vénus":
        # Phase gibbeuse / quartier très lumineuse blanc-crème
        r2 = (x / 0.56) ** 2 + (y / 0.56) ** 2
        disque = r2 < 1.0
        limb = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        terminateur = np.clip((x / 0.56 + 0.18 * limb) * 3.2 + 0.45, 0.0, 1.0)
        nuages = 0.92 + 0.07 * np.sin(y * 8.0 + 1.5 * np.abs(x))
        lum = np.where(disque, nuages * terminateur * (0.45 + 0.55 * limb), 0.0)
        return _ret(lum * 1.04, lum * 0.99, lum * 0.88)

    if nom == "Mercure":
        r2 = (x / 0.36) ** 2 + (y / 0.36) ** 2
        disque = r2 < 1.0
        limb = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        term = np.clip((-x / 0.36 + 0.15 * limb) * 3.0 + 0.55, 0.0, 1.0)
        crat = 0.82 + 0.15 * cv2.GaussianBlur(rng.normal(0, 1, (taille, taille)).astype(np.float32), (0, 0), 2.5)
        lum = np.where(disque, crat * term * (0.35 + 0.65 * limb), 0.0)
        return _ret(lum * 0.92, lum * 0.90, lum * 0.86)

    if nom == "Lune":
        # Surface lunaire cratérisée + mers sombres pour tester mise au point et Multi-AP
        base = 0.52 + 0.18 * np.sin(x * 2.3 + 0.5) * np.cos(y * 2.1 - 0.3)
        mers = np.exp(-(((x + 0.30) / 0.38) ** 2 + ((y + 0.18) / 0.32) ** 2))
        mer2 = np.exp(-(((x - 0.34) / 0.28) ** 2 + ((y - 0.25) / 0.24) ** 2))
        terrain = base - 0.24 * mers - 0.20 * mer2
        rng_l = np.random.default_rng(7)
        for _ in range(28):
            cx, cy = rng_l.uniform(-0.85, 0.85, 2)
            rad = rng_l.uniform(0.03, 0.14)
            dist = np.hypot(x - cx, y - cy) / rad
            anneau = np.exp(-((dist - 1.0) / 0.20) ** 2) * (0.28 + 0.15 * (x - cx) / max(0.02, rad))
            fond_c = np.exp(-(dist ** 2) * 2.2) * 0.14
            terrain += anneau - fond_c
        r_m = np.hypot(x, y)
        env = np.clip((0.96 - r_m) * 14.0, 0.0, 1.0)
        lum = np.clip(terrain, 0.08, 1.0) * env
        return _ret(lum, lum * 0.99, lum * 0.96)

    if nom in ("Uranus", "Neptune"):
        # Petits disques glacés cyan / azur + satellites faibles détectables en pose longue
        rayon = 0.27 if nom == "Uranus" else 0.23
        r2 = (x / rayon) ** 2 + (y / rayon) ** 2
        disque = r2 < 1.0
        mu = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        lum_d = np.where(disque, 0.45 + 0.55 * mu, 0.0)
        if nom == "Uranus":
            lunes = _satellites_autour(x, y, [(0.62, -0.35, 0.045), (-0.70, 0.48, 0.040)])
            return _ret(lum_d * 0.62 + lunes * 0.9, lum_d * 0.94 + lunes, lum_d * 0.98 + lunes)
        lunes = _satellites_autour(x, y, [(0.56, 0.42, 0.052)])   # Triton
        return _ret(lum_d * 0.36 + lunes * 0.9, lum_d * 0.64 + lunes * 0.95, lum_d * 1.05 + lunes)

    if nom in ("Sirius", "Arcturus", "Véga", "Capella", "Aldébaran", "Albiréo", "Polaris"):
        # Étoile brillante (+ compagnon bleu pour Albiréo) avec aigrette douce
        r_e = np.hypot(x, y)
        etoile = 1.05 * np.exp(-(r_e ** 2) / (2.0 * 0.055 ** 2)) + 0.25 * np.exp(-(r_e ** 2) / (2.0 * 0.14 ** 2))
        if nom == "Albiréo":
            comp = 0.65 * np.exp(-(((x - 0.18) ** 2 + (y + 0.14) ** 2) / (2.0 * 0.042 ** 2)))
            return _ret(etoile * 1.15 + comp * 0.45, etoile * 0.85 + comp * 0.72, etoile * 0.42 + comp * 1.15)
        if nom in ("Arcturus", "Aldébaran"):
            return _ret(etoile * 1.15, etoile * 0.82, etoile * 0.52)
        return _ret(etoile * 0.88, etoile * 0.94, etoile * 1.08)

    from .catalogue_ciel import trouver_objet
    objet = trouver_objet(cible or "")
    if objet is not None:
        # Objet du ciel profond : tache diffuse faible (galaxie elliptique, nébuleuse ronde), sous le seuil
        # de détection d'un disque planétaire. Les étoiles du champ viennent du catalogue local.
        allong = 0.35 if objet.type == "galaxie" else 0.9
        r_e = np.hypot(x / 0.5, y / (0.5 * allong))
        lum = 0.06 * np.exp(-r_e ** 2 * 2.5)
        return _ret(lum * 0.9, lum, lum * 1.15)

    # Jupiter par défaut (disque aplati, bandes, tache rouge et lunes galiléennes faibles)
    yy = y / 0.935
    r2 = x * x + yy * yy
    disque = r2 < 1
    mu = np.sqrt(np.clip(1 - r2, 0, 1))
    bandes = 0.75 + 0.18 * np.sin(yy * 9.0) + 0.08 * np.sin(yy * 23.0 + 0.7)
    turbulence = cv2.GaussianBlur(rng.normal(0, 1, (taille, taille)).astype(np.float32), (0, 0), 2.0)
    bandes = bandes + 0.05 * turbulence * (np.abs(np.sin(yy * 9.0)) > 0.6)
    tache = np.exp(-(((x - 0.35) / 0.12) ** 2 + ((yy + 0.38) / 0.07) ** 2))
    luminance = np.where(disque, (bandes - 0.25 * tache) * (0.35 + 0.65 * mu), 0.0).astype(np.float32)
    lunes = _satellites_autour(x, y, [(-1.05, -0.22, 0.03), (1.08, 0.25, 0.028)]) if taille >= 220 else 0.0
    if not couleur:
        return (luminance + lunes).astype(np.float32)

    teinte_chaude = np.clip(0.5 - 0.5 * np.sin(yy * 9.0), 0.0, 1.0)
    r = luminance * (1.06 + 0.10 * teinte_chaude + 0.32 * tache) + lunes
    g = luminance * (0.94 - 0.04 * teinte_chaude - 0.08 * tache) + lunes
    b = luminance * (0.76 - 0.18 * teinte_chaude - 0.28 * tache) + lunes * 0.9
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def generer_catalogue_local(ra_centre_deg: float, dec_centre_deg: float, rayon_deg: float = 2.0,
                            nb_etoiles: int = 180, graine: int = 42):
    """Génère un catalogue synthétique reproductible [(ra_deg, dec_deg, flux), ...] autour d'une cible."""
    rng = np.random.default_rng(graine)
    cos_d = max(0.1, math.cos(math.radians(dec_centre_deg)))
    catalogue = []
    for _ in range(nb_etoiles):
        ang = rng.uniform(0, 2 * math.pi)
        dist = math.sqrt(rng.uniform(0, 1)) * rayon_deg
        dra = dist * math.cos(ang) / cos_d
        ddec = dist * math.sin(ang)
        flux = float(np.exp(rng.uniform(math.log(0.15), math.log(4.5))))
        catalogue.append(((ra_centre_deg + dra) % 360.0, max(-89.9, min(89.9, dec_centre_deg + ddec)), flux))
    return catalogue


def fenetre_capteur(largeur_capteur: int, hauteur_capteur: int, largeur: int, hauteur: int,
                    cx: float = None, cy: float = None) -> tuple[int, int, int, int]:
    """Fenêtre (x0, y0, largeur, hauteur) centrée sur (cx, cy), gardée dans le capteur. Largeur multiple
    de 8, hauteur et origine paires, comme le veut le SDK ZWO (et pour garder la phase de la matrice
    de Bayer)."""
    w = max(8, min(largeur_capteur, int(largeur)) // 8 * 8)
    h = max(2, min(hauteur_capteur, int(hauteur)) // 2 * 2)
    cx = largeur_capteur / 2.0 if cx is None else float(cx)
    cy = hauteur_capteur / 2.0 if cy is None else float(cy)
    x0 = int(round(cx - w / 2.0)) // 2 * 2
    y0 = int(round(cy - h / 2.0)) // 2 * 2
    x0 = max(0, min(largeur_capteur - w, x0))
    y0 = max(0, min(hauteur_capteur - h, y0))
    return x0 - x0 % 2, y0 - y0 % 2, w, h


class CameraSimulee(Camera):
    """Simulateur complet : toutes planètes, flou optique, seeing, ADC, champ d'étoiles et dérive monture."""

    def __init__(self, focuser, meilleur: float = 21350, flou_par_pas: float = 1 / 160,
                 seeing: float = 0.8, graine: int = 0, couleur: bool = False,
                 monture=None, cible_ra_deg: float = None, cible_dec_deg: float = None,
                 echelle_arcsec_px: float = 0.8, angle_cam_deg: float = 0.0,
                 dispersion_adc: float = 0.0, catalogue_etoiles=None,
                 filtre_offset: float = 0.0, largeur: int = 640, hauteur: int = 480,
                 cible: str = "Jupiter"):
        self.focuser = focuser
        self.meilleur = meilleur
        self.flou_par_pas = flou_par_pas
        self.seeing = seeing
        self.rng = np.random.default_rng(graine)
        self.est_couleur = bool(couleur)
        self.largeur = self.largeur_max = int(largeur)
        self.hauteur = self.hauteur_max = int(hauteur)
        self.roi = None               # (x0, y0, largeur, hauteur) dans le capteur, ou None
        self.monture = monture
        if monture is not None and cible_ra_deg is None:
            cible_ra_deg, cible_dec_deg = monture.position()
        self.cible_ra_deg = cible_ra_deg
        self.cible_dec_deg = cible_dec_deg
        self.echelle_arcsec_px = float(echelle_arcsec_px)
        self.angle_cam_deg = float(angle_cam_deg)
        self.dispersion_adc = float(dispersion_adc)
        self.catalogue_etoiles = list(catalogue_etoiles) if catalogue_etoiles is not None else []
        self.filtre_offset = float(filtre_offset)
        self.filtre_transmission = 1.0
        self.exposition_ms = 8.0
        self.gain = 300
        self.cible_nom = cible
        self._cache_pos_monture = (0.0, None)
        t_mod = 680 if (self.cible_nom or "").split()[0] == "Lune" else 220
        self.modele = planete_modele(taille=t_mod, rng=self.rng, couleur=self.est_couleur, cible=self.cible_nom)
        # Mouvement propre de la cible par rapport aux étoiles (" de coordonnée par seconde, AD et Déc).
        self.mouvement_propre = (0.0, 0.0)
        self._t_mouvement = time.monotonic()

    def definir_mouvement_propre(self, v_ra_arcsec_s: float, v_dec_arcsec_s: float) -> None:
        ra, dec = self._position_cible()
        self.cible_ra_deg, self.cible_dec_deg = ra, dec
        self.mouvement_propre = (float(v_ra_arcsec_s), float(v_dec_arcsec_s))
        self._t_mouvement = time.monotonic()

    def _position_cible(self):
        if self.cible_ra_deg is None:
            return None, None
        dt = time.monotonic() - self._t_mouvement
        return ((self.cible_ra_deg + self.mouvement_propre[0] * dt / 3600.0) % 360.0,
                self.cible_dec_deg + self.mouvement_propre[1] * dt / 3600.0)

    def changer_cible(self, nom: str, ra_deg: float = None, dec_deg: float = None,
                      catalogue_etoiles=None) -> None:
        self.cible_nom = nom
        t_mod = 680 if (nom or "").split()[0] == "Lune" else 220
        self.modele = planete_modele(taille=t_mod, rng=self.rng, couleur=self.est_couleur, cible=nom)
        if ra_deg is not None or dec_deg is not None:
            self.mouvement_propre = (0.0, 0.0)
            self._t_mouvement = time.monotonic()
        if ra_deg is not None:
            self.cible_ra_deg = ra_deg
        if dec_deg is not None:
            self.cible_dec_deg = dec_deg
        if catalogue_etoiles is not None:
            self.catalogue_etoiles = list(catalogue_etoiles)

    def _optique(self) -> float:
        lire = getattr(self.focuser, "position_optique", None)
        return lire() if lire else float(self.focuser.position())

    def _lire_pos_monture(self):
        if self.monture is None:
            return None
        pos_fn = getattr(self.monture, "position_optique", None)
        if pos_fn:
            return pos_fn()
        maintenant = time.monotonic()
        t_prec, pos_prec = self._cache_pos_monture
        if pos_prec is not None and maintenant - t_prec < 0.10:
            return pos_prec
        pos = self.monture.position()
        self._cache_pos_monture = (time.monotonic(), pos)
        return pos

    def _projection_ciel(self, ra_obj: float, dec_obj: float, pos_monture=None):
        if self.monture is None or self.cible_ra_deg is None:
            return 0.0, 0.0
        if pos_monture is None:
            pos_monture = self._lire_pos_monture()
        if pos_monture is None:
            return 0.0, 0.0
        ra_m, dec_m = pos_monture
        d_est, d_nord = decalage_tangentiel_arcsec(ra_m, dec_m, ra_obj, dec_obj)
        dx_a = d_est / self.echelle_arcsec_px
        dy_a = -d_nord / self.echelle_arcsec_px
        angle = self.angle_cam_deg
        cote = getattr(self.monture, "cote_pilier", None)
        if cote is not None and cote() == "est":
            angle += 180.0     # après un retournement au méridien, le champ a tourné d'un demi-tour
        rad = math.radians(angle)
        c, s = math.cos(rad), math.sin(rad)
        return dx_a * c - dy_a * s, dx_a * s + dy_a * c

    def image(self) -> np.ndarray:
        if self.roi is None:
            return self._rendu()
        x0, y0, w, h = self.roi
        self.largeur, self.hauteur = self.largeur_max, self.hauteur_max
        try:
            pleine = self._rendu()
        finally:
            self.largeur, self.hauteur = w, h
        return np.ascontiguousarray(pleine[y0:y0 + h, x0:x0 + w])

    def _rendu(self) -> np.ndarray:
        meilleur_eff = self.meilleur + self.filtre_offset
        defocus = abs(self._optique() - meilleur_eff) * self.flou_par_pas
        sigma_seeing = self.seeing * self.rng.lognormal(0, 0.35)
        sigma = float(np.hypot(0.6 + defocus, sigma_seeing))
        tx, ty = self.rng.normal(0, 1.5 * self.seeing, 2)

        if self.est_couleur:
            scene = np.zeros((self.hauteur, self.largeur, 3), np.float32)
        else:
            scene = np.zeros((self.hauteur, self.largeur), np.float32)

        pos_m = self._lire_pos_monture()
        # Planète / astre cible (atténuée en mode chercheur grand champ > 2"/px)
        dx_c, dy_c = self._projection_ciel(*self._position_cible(), pos_monture=pos_m) if self.monture else (0.0, 0.0)
        mod = self.modele
        if self.echelle_arcsec_px > 2.2:
            k_ech = max(0.18, 0.8 / self.echelle_arcsec_px)
            nh = max(16, int(round(mod.shape[0] * k_ech)))
            nw = max(16, int(round(mod.shape[1] * k_ech)))
            mod = cv2.resize(mod, (nw, nh), interpolation=cv2.INTER_AREA)

        mh, mw = mod.shape[:2]
        cx_p = self.largeur / 2.0 + dx_c + tx
        cy_p = self.hauteur / 2.0 + dy_c + ty
        x0 = cx_p - mw / 2.0
        y0 = cy_p - mh / 2.0
        if -mw < x0 < self.largeur and -mh < y0 < self.hauteur:
            m = np.float32([[1, 0, x0], [0, 1, y0]])
            scene += cv2.warpAffine(mod, m, (self.largeur, self.hauteur), flags=cv2.INTER_LINEAR)

        # Étoiles du catalogue (gain élevé en poses longues pour les révéler avec les lunes faibles)
        mult_etoiles = 2.5 * max(1.0, (self.exposition_ms / 25.0) ** 0.55)
        if self.catalogue_etoiles and self.monture is not None:
            for ra_e, dec_e, flux in self.catalogue_etoiles:
                dx_e, dy_e = self._projection_ciel(ra_e, dec_e, pos_monture=pos_m)
                ex = self.largeur / 2.0 + dx_e + tx
                ey = self.hauteur / 2.0 + dy_e + ty
                if 2 <= ex < self.largeur - 2 and 2 <= ey < self.hauteur - 2:
                    ix, iy = int(round(ex)), int(round(ey))
                    amp = flux * mult_etoiles
                    if self.est_couleur:
                        scene[iy - 1:iy + 2, ix - 1:ix + 2, :] += amp
                    else:
                        scene[iy - 1:iy + 2, ix - 1:ix + 2] += amp

        img = cv2.GaussianBlur(scene, (0, 0), sigma)

        if self.est_couleur and abs(self.dispersion_adc) > 1e-3:
            d = self.dispersion_adc
            mr = np.float32([[1, 0, 0.7 * d], [0, 1, -d]])
            mb = np.float32([[1, 0, -0.7 * d], [0, 1, d]])
            img[..., 0] = cv2.warpAffine(img[..., 0], mr, (self.largeur, self.hauteur), flags=cv2.INTER_LINEAR)
            img[..., 2] = cv2.warpAffine(img[..., 2], mb, (self.largeur, self.hauteur), flags=cv2.INTER_LINEAR)

        # En poses longues (> 50 ms), compression logarithmique douce sur les objets brillants pour voir lunes + étoiles
        exp_eff = min(self.exposition_ms, 8.0 + 40.0 * math.log1p(max(0.0, self.exposition_ms - 8.0) / 40.0))
        facteur = (exp_eff / 8.0) * (self.gain / 300.0) * 180.0 * float(self.filtre_transmission)
        signal = img * facteur
        bruit_base = 2.5 if self.exposition_ms < 200 else 1.8
        bruit = self.rng.normal(0, bruit_base, img.shape) + self.rng.normal(0, 1, img.shape) * np.sqrt(np.clip(signal, 0, None)) * 0.25
        return np.clip(signal + bruit + 6, 0, 255).astype(np.uint8)

    def regler(self, exposition_ms=None, gain=None):
        if exposition_ms is not None:
            self.exposition_ms = float(exposition_ms)
        if gain is not None:
            self.gain = int(gain)

    def definir_roi(self, largeur: int = None, hauteur: int = None, cx: float = None, cy: float = None):
        """Fenêtre de capture (comme la caméra ZWO) ; sans largeur, capteur entier."""
        if largeur is None:
            self.roi = None
            self.largeur, self.hauteur = self.largeur_max, self.hauteur_max
            return None
        self.roi = fenetre_capteur(self.largeur_max, self.hauteur_max, largeur, hauteur, cx, cy)
        self.largeur, self.hauteur = self.roi[2], self.roi[3]
        return self.roi

    def deplacer_roi(self, dx: float, dy: float):
        if self.roi is None:
            return None
        x0, y0, w, h = self.roi
        self.roi = fenetre_capteur(self.largeur_max, self.hauteur_max, w, h, x0 + w / 2.0 + dx, y0 + h / 2.0 + dy)
        return self.roi

    def pose_longue(self, exposition_ms: float, stop=None) -> np.ndarray:
        """Comme une vraie caméra : une pose en 16 bits."""
        ancien = self.exposition_ms
        self.regler(exposition_ms=exposition_ms)
        try:
            return self.image().astype(np.uint16) * 257
        finally:
            self.regler(exposition_ms=ancien)

    def fermer(self):
        pass


# Motif de la matrice de Bayer renvoyé par le SDK ZWO (BayerPattern) → mot-clé FITS BAYERPAT.
MOTIFS_BAYER = {0: "RGGB", 1: "BGGR", 2: "GRBG", 3: "GBRG"}


def trouver_sdk_zwo(chemin: str = None):
    """Chemin du SDK des caméras ZWO : celui donné s'il existe, sinon la variable ZWO_ASI_LIB, sinon les
    emplacements habituels. Windows : ASICamera2.dll d'ASIStudio, du SDK ZWO, de SharpCap, FireCapture
    ou NINA. Linux : libASICamera2.so (SDK ZWO, paquet libasi d'INDI). macOS : libASICamera2.dylib."""
    import glob
    import os
    import platform
    if chemin and os.path.isfile(chemin):
        return chemin
    env = os.environ.get("ZWO_ASI_LIB")
    if env and os.path.isfile(env):
        return env
    motifs = []
    systeme = platform.system()
    if systeme == "Linux":
        arch = {"x86_64": "x64", "aarch64": "armv8", "armv7l": "armv7", "armv6l": "armv6"}.get(platform.machine(), "*")
        for dossier in ("/usr/lib", "/usr/local/lib", "/usr/lib/*-linux-gnu", "/opt/*/lib"):
            motifs += [f"{dossier}/libASICamera2.so", f"{dossier}/libASICamera2.so.*"]
        motifs += [os.path.expanduser(f"~/*ASI*SDK*/lib/{arch}/libASICamera2.so*"),
                   os.path.expanduser(f"~/*/*ASI*SDK*/lib/{arch}/libASICamera2.so*")]
    elif systeme == "Darwin":
        motifs += ["/usr/local/lib/libASICamera2.dylib", "/opt/homebrew/lib/libASICamera2.dylib",
                   "/Applications/ASIStudio.app/**/libASICamera2.dylib"]
    for racine in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                   os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) if systeme == "Windows" else ():
        motifs += [os.path.join(racine, "ASIStudio", "ASICamera2.dll"),
                   os.path.join(racine, "ZWO*", "**", "x64", "ASICamera2.dll"),
                   os.path.join(racine, "ZWO*", "**", "ASICamera2.dll"),
                   os.path.join(racine, "SharpCap*", "ASICamera2.dll"),
                   os.path.join(racine, "FireCapture*", "ASICamera2.dll"),
                   os.path.join(racine, "N.I.N.A*", "**", "ASICamera2.dll")]
    for m in motifs:
        trouves = sorted(glob.glob(m, recursive=True))
        if trouves:
            return trouves[0]
    return None


def _initialiser_sdk(zwoasi, sdk_dll: str) -> None:
    try:
        zwoasi.init(sdk_dll)
    except Exception as e:
        # Deuxième caméra : la bibliothèque est déjà chargée.
        if "already" not in str(e).lower():
            raise


class CameraZWO(Camera):
    """Caméra ZWO via zwoasi + ASICamera2.dll.

    Aperçu en mode vidéo (8 bits, RGB24 si la caméra est couleur). Les poses longues passent par
    `pose_longue()` : pose unique (snapshot) en 16 bits bruts, matrice de Bayer non dématricée comme
    dans NINA ; le motif est donné par `motif_bayer` et écrit dans le FITS (BAYERPAT) pour Siril ou
    PixInsight. Le binning s'applique à l'aperçu comme aux poses, pour garder la même échelle."""

    def __init__(self, sdk_dll: str, index: int = 0, couleur: bool = False, binning: int = 1):
        try:
            import zwoasi
        except ImportError as e:
            raise RuntimeError("paquet zwoasi absent : pip install zwoasi") from e
        dll = trouver_sdk_zwo(sdk_dll)
        if dll is None:
            raise RuntimeError("SDK ZWO introuvable (ASICamera2.dll, libASICamera2.so) : installer ASIStudio "
                               "ou le SDK ZWO, ou indiquer son chemin")
        _initialiser_sdk(zwoasi, dll)
        if zwoasi.get_num_cameras() <= index:
            raise RuntimeError("aucune caméra ZWO détectée (branchée en USB ?)" if index == 0
                               else f"pas de caméra ZWO n°{index + 1}")
        self._asi = zwoasi
        self.index = index
        self._cam = zwoasi.Camera(index)
        infos = self._cam.get_camera_property()
        self.nom = infos.get("Name", "ZWO")
        self.largeur_max, self.hauteur_max = int(infos["MaxWidth"]), int(infos["MaxHeight"])
        self.capteur_couleur = bool(infos.get("IsColorCam", False))
        self.est_couleur = bool(couleur and self.capteur_couleur)
        self.motif_bayer = MOTIFS_BAYER.get(int(infos.get("BayerPattern", 0))) if self.capteur_couleur else None
        self.bins_possibles = [int(b) for b in infos.get("SupportedBins", [1, 2]) if int(b) > 0] or [1]
        self.taille_pixel_um = float(infos.get("PixelSize", 0.0)) or None
        self.refroidie = bool(infos.get("IsCoolerCam", False))
        self.binning = 1
        self.roi = None               # (x0, y0, largeur, hauteur) en pixels du capteur binné, ou None
        self.video_brute = False      # vidéo en brut de Bayer (capture SER) plutôt qu'en couleur calculée
        self._video = False
        self._expo_ms = 8.0
        self.gain = 300
        self.exposition_ms = 8.0
        # Bande passante USB au maximum : mesuré sur une ASI585MC en USB 2, 56 i/s à 40 %, 132 i/s à
        # 95-100 % en 640 × 480, sans image perdue. Le compteur d'images perdues est suivi en capture.
        try:
            bande = self._cam.get_controls().get("BandWidth", {})
            self._cam.set_control_value(zwoasi.ASI_BANDWIDTHOVERLOAD, int(bande.get("MaxValue", 80)))
        except Exception:
            pass
        self._appliquer_format(binning, 8)
        self.regler(8.0, 300)
        self._demarrer_video()

    # ---------- format, vidéo ----------

    def _appliquer_format(self, binning: int, bits: int) -> None:
        b = int(binning) if int(binning) in self.bins_possibles else 1
        if b != self.binning:
            self.roi = None
        # Le SDK veut une largeur multiple de 8 et une hauteur paire.
        if self.roi is not None:
            x0, y0, w, h = self.roi
        else:
            x0, y0 = 0, 0
            w = (self.largeur_max // b) // 8 * 8
            h = (self.hauteur_max // b) // 2 * 2
        if bits == 16:
            type_img = self._asi.ASI_IMG_RAW16
        else:
            couleur = self.est_couleur and not self.video_brute
            type_img = self._asi.ASI_IMG_RGB24 if couleur else self._asi.ASI_IMG_RAW8
        self._cam.set_roi(start_x=x0, start_y=y0, width=w, height=h, bins=b, image_type=type_img)
        self.binning, self.largeur, self.hauteur, self._bits = b, w, h, bits

    def definir_roi(self, largeur: int = None, hauteur: int = None, cx: float = None, cy: float = None):
        """Fenêtre de capture lue par la caméra elle-même : seule cette zone passe par l'USB, d'où
        une cadence bien plus haute en planétaire. (cx, cy) en pixels de l'image pleine binnée ; sans
        largeur, retour au capteur entier."""
        video = self._video
        self._arreter_video()
        if largeur is None:
            self.roi = None
        else:
            wb, hb = self.largeur_max // self.binning, self.hauteur_max // self.binning
            self.roi = fenetre_capteur(wb, hb, largeur, hauteur, cx, cy)
        self._appliquer_format(self.binning, 8)
        if video:
            self._demarrer_video()
        return self.roi

    def deplacer_roi(self, dx: float, dy: float):
        """Décale la fenêtre pendant la vidéo (suivi d'une planète qui dérive), sans couper le flux."""
        if self.roi is None:
            return None
        x0, y0, w, h = self.roi
        wb, hb = self.largeur_max // self.binning, self.hauteur_max // self.binning
        roi = fenetre_capteur(wb, hb, w, h, x0 + w / 2.0 + dx, y0 + h / 2.0 + dy)
        if roi[:2] != (x0, y0):
            try:
                self._cam.set_roi_start_position(roi[0], roi[1])
            except Exception:
                video = self._video
                self._arreter_video()
                self._cam.set_roi_start_position(roi[0], roi[1])
                if video:
                    self._demarrer_video()
            self.roi = roi
        return self.roi

    def _demarrer_video(self) -> None:
        if not self._video:
            self._cam.start_video_capture()
            self._video = True

    def _arreter_video(self) -> None:
        if self._video:
            try:
                self._cam.stop_video_capture()
            except Exception:
                pass
            self._video = False

    def definir_binning(self, binning: int) -> int:
        """Change le binning (1, 2…) ; renvoie celui réellement appliqué."""
        if int(binning) == self.binning:
            return self.binning
        video = self._video
        self._arreter_video()
        self._appliquer_format(binning, 8)
        if video:
            self._demarrer_video()
        return self.binning

    def _vers_tableau(self, brut, bits: int, couleur: bool) -> np.ndarray:
        if isinstance(brut, np.ndarray) and brut.ndim >= 2:
            return brut
        dtype = np.uint16 if bits == 16 else np.uint8
        arr = np.frombuffer(bytes(brut) if not isinstance(brut, np.ndarray) else brut.tobytes(), dtype=dtype)
        if couleur:
            return arr.reshape(self.hauteur, self.largeur, 3)
        return arr.reshape(self.hauteur, self.largeur)

    def image(self) -> np.ndarray:
        self._demarrer_video()
        timeout_ms = max(2000, int(2.0 * float(self._expo_ms) + 1000))
        brut = self._cam.capture_video_frame(timeout=timeout_ms)
        if self.video_brute:
            return self._vers_tableau(brut, 8, False)
        img = self._vers_tableau(brut, 8, self.est_couleur)
        if self.est_couleur:
            return cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2RGB)
        return img

    def pose_longue(self, exposition_ms: float, stop=None) -> np.ndarray:
        """Pose unique en 16 bits bruts (Bayer non dématricé sur une caméra couleur). `stop`
        (threading.Event) interrompt la pose. L'aperçu vidéo reprend ensuite au même réglage."""
        video = self._video
        self._arreter_video()
        self._appliquer_format(self.binning, 16)
        try:
            self._cam.set_control_value(self._asi.ASI_EXPOSURE, int(float(exposition_ms) * 1000))
            self._cam.start_exposure()
            t_fin = time.monotonic() + exposition_ms / 1000.0 + 30.0
            while True:
                etat = self._cam.get_exposure_status()
                if etat == self._asi.ASI_EXP_SUCCESS:
                    break
                if etat == self._asi.ASI_EXP_FAILED:
                    raise RuntimeError("pose refusée par la caméra (ASI_EXP_FAILED)")
                if stop is not None and stop.is_set():
                    self._cam.stop_exposure()
                    raise InterruptedError("pose interrompue")
                if time.monotonic() > t_fin:
                    self._cam.stop_exposure()
                    raise TimeoutError("la caméra n'a pas rendu la pose")
                time.sleep(0.05 if exposition_ms < 2000 else 0.2)
            brut = self._cam.get_data_after_exposure()
            return self._vers_tableau(brut, 16, False).copy()
        finally:
            self._appliquer_format(self.binning, 8)
            self._cam.set_control_value(self._asi.ASI_EXPOSURE, int(self._expo_ms * 1000))
            if video:
                self._demarrer_video()

    def definir_video_brute(self, brute: bool) -> None:
        """Vidéo en brut de Bayer (un octet par pixel) pour les captures SER d'une caméra couleur."""
        brute = bool(brute) and self.capteur_couleur
        if brute == self.video_brute:
            return
        video = self._video
        self._arreter_video()
        self.video_brute = brute
        self._appliquer_format(self.binning, 8)
        if video:
            self._demarrer_video()

    def refroidissement(self) -> dict:
        """Température du capteur, puissance du refroidissement (%), marche et consigne."""
        def lire(ctrl, defaut=0):
            try:
                return self._cam.get_control_value(ctrl)[0]
            except Exception:
                return defaut
        e = {"temperature": lire(self._asi.ASI_TEMPERATURE) / 10.0, "puissance": 0.0, "actif": False,
             "consigne": None}
        if self.refroidie:
            e["puissance"] = float(lire(self._asi.ASI_COOLER_POWER_PERC))
            e["actif"] = bool(lire(self._asi.ASI_COOLER_ON))
            e["consigne"] = float(lire(self._asi.ASI_TARGET_TEMP))
        return e

    def regler_refroidissement(self, actif: bool, consigne_c: float = None, anti_buee: bool = None) -> None:
        if not self.refroidie:
            raise RuntimeError("cette caméra n'est pas refroidie")
        if consigne_c is not None:
            self._cam.set_control_value(self._asi.ASI_TARGET_TEMP, int(round(consigne_c)))
        self._cam.set_control_value(self._asi.ASI_COOLER_ON, 1 if actif else 0)
        if anti_buee is not None:
            # Chauffage anti-buée de la fenêtre (ASI Pro) : contrôle sans constante dans zwoasi, cherché par nom.
            ctrl = self._cam.get_controls().get("AntiDewHeater")
            if ctrl is not None:
                self._cam.set_control_value(ctrl["ControlType"], 1 if anti_buee else 0)

    def images_perdues(self) -> int:
        """Images de la vidéo perdues par la caméra (USB saturé) depuis le début de la vidéo."""
        try:
            return int(self._cam.get_dropped_frames())
        except Exception:
            return 0

    def reconnecter(self) -> None:
        """Après une erreur USB : referme la caméra et la rouvre avec les mêmes réglages."""
        try:
            self._cam.stop_exposure()
        except Exception:
            pass
        self._arreter_video()
        try:
            self._cam.close()
        except Exception:
            pass
        if self._asi.get_num_cameras() <= self.index:
            raise RuntimeError("caméra ZWO débranchée")
        self._cam = self._asi.Camera(self.index)
        self._appliquer_format(self.binning, 8)
        self.regler(self._expo_ms, self.gain)
        self._demarrer_video()

    def temperature_c(self):
        try:
            return self._cam.get_control_value(self._asi.ASI_TEMPERATURE)[0] / 10.0
        except Exception:
            return None

    def regler(self, exposition_ms=None, gain=None):
        if exposition_ms is not None:
            ancien = float(self._expo_ms)
            nouv = float(exposition_ms)
            self._expo_ms = self.exposition_ms = nouv
            if abs(nouv - ancien) > 250.0 and self._video:
                self._arreter_video()
                self._cam.set_control_value(self._asi.ASI_EXPOSURE, int(nouv * 1000))
                self._demarrer_video()
            else:
                self._cam.set_control_value(self._asi.ASI_EXPOSURE, int(nouv * 1000))
        if gain is not None:
            self.gain = int(gain)
            self._cam.set_control_value(self._asi.ASI_GAIN, int(gain))

    def fermer(self):
        self._arreter_video()
        self._cam.close()
