"""Suivi en ciel profond : mesure sur plusieurs étoiles, guidage prédictif et guidage par les poses.

Trois façons de tenir les étoiles pendant des poses de plusieurs minutes sur une EQ5 :

- **loi apprise seule** : la loi de suivi (vis, dérive) apprise sur une étoile brillante est envoyée en
  continu par :Tc#, sans aucune mesure pendant la nuit ;
- **guidage par les poses** (une seule caméra, pas de caméra de guidage) : après chaque pose longue, le
  décalage des étoiles par rapport à la première pose recale la loi (filtre de Kalman) et recentre le
  champ. Les poses servent à la fois d'images et de mesures ;
- **guidage prédictif** (caméra de guidage ou diviseur optique) : poses courtes de guidage, corrections
  de type PHD2 (hystérésis en AD, Déc qui résiste aux changements de sens), et en plus la loi apprise
  envoyée en continu, recalée par les mêmes mesures.

Les mesures de position viennent de plusieurs étoiles : on apparie les étoiles détectées à celles de
la référence et on prend la médiane des décalages, insensible à une étoile perdue ou saturée.
"""

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from graviton_planetaire.astrometrie import detecter_etoiles
from graviton_planetaire.nettete import vers_luma


class SuiviEtoiles:
    """Position d'un champ d'étoiles par rapport à une image de référence.

    Utilisable partout où l'autoguideur attend `detecter_xy()` : renvoie une position (x, y) en
    pixels, celle du barycentre des étoiles de référence déplacé du décalage médian mesuré."""

    def __init__(self, reference: np.ndarray, max_etoiles: int = 30, rayon_appariement_px: float = 12.0,
                 seuil_sigma: float = 5.0):
        self.max_etoiles = int(max_etoiles)
        self.rayon = float(rayon_appariement_px)
        self.seuil = float(seuil_sigma)
        self.reinitialiser(reference)

    def reinitialiser(self, reference: np.ndarray) -> None:
        et = detecter_etoiles(reference, self.seuil, self.max_etoiles)
        if len(et) < 3:
            raise ValueError("moins de 3 étoiles détectées dans l'image de référence")
        self.ref = np.array([(x, y) for x, y, _ in et], dtype=np.float64)
        self.centre = self.ref.mean(axis=0)
        self.decalage = np.zeros(2)
        self.nb_apparies = len(self.ref)
        self.dispersion_px = 0.0
        self._ref_img = self._carte_etoiles(reference)

    @staticmethod
    def _carte_etoiles(img: np.ndarray) -> np.ndarray:
        """Étoiles seules, fond retiré et bruit écrêté : la corrélation de phase sur l'image brute est
        dominée par le fond et le bruit et ne retrouve pas le décalage."""
        lum = vers_luma(img).astype(np.float32)
        fond = float(np.median(lum))
        bruit = max(float(np.median(np.abs(lum - fond))) * 1.4826, 1e-3)
        return cv2.GaussianBlur(np.clip(lum - fond - 3.0 * bruit, 0.0, None), (0, 0), 2.0)

    def mesurer(self, img: np.ndarray) -> tuple[float, float, int]:
        """Décalage (dx, dy) du champ par rapport à la référence et nombre d'étoiles appariées."""
        et = detecter_etoiles(img, self.seuil, 3 * self.max_etoiles)
        pts = np.array([(x, y) for x, y, _ in et], dtype=np.float64) if et else np.zeros((0, 2))
        decal = self._apparier(pts, self.decalage)
        if decal is None:
            # Grand saut (dither, coup de vent) : estimation grossière par corrélation de phase, puis appariement.
            decal0 = self._correlation(img)
            decal = self._apparier(pts, decal0)
        if decal is None:
            return float(self.decalage[0]), float(self.decalage[1]), 0
        self.decalage = decal
        return float(decal[0]), float(decal[1]), self.nb_apparies

    def __call__(self, img: np.ndarray = None):
        if img is None:
            raise ValueError("SuiviEtoiles a besoin d'une image")
        dx, dy, _ = self.mesurer(img)
        return float(self.centre[0] + dx), float(self.centre[1] + dy)

    def _apparier(self, pts: np.ndarray, decal0: np.ndarray):
        if len(pts) < 3:
            return None
        predit = self.ref + decal0
        d = np.linalg.norm(predit[:, None, :] - pts[None, :, :], axis=2)
        j = np.argmin(d, axis=1)
        ok = d[np.arange(len(self.ref)), j] < self.rayon
        if int(ok.sum()) < 3:
            return None
        ecarts = pts[j[ok]] - self.ref[ok]
        med = np.median(ecarts, axis=0)
        # Une seconde passe autour de la médiane écarte les mauvais appariements.
        bons = np.linalg.norm(ecarts - med, axis=1) < max(1.5, 3.0 * np.median(np.linalg.norm(ecarts - med, axis=1)))
        if int(bons.sum()) < 3:
            return None
        med = np.median(ecarts[bons], axis=0)
        self.nb_apparies = int(bons.sum())
        self.dispersion_px = float(np.median(np.linalg.norm(ecarts[bons] - med, axis=1)))
        return med

    def _correlation(self, img: np.ndarray) -> np.ndarray:
        cur = self._carte_etoiles(img)
        if cur.shape != self._ref_img.shape:
            return self.decalage
        han = cv2.createHanningWindow(cur.shape[::-1], cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(self._ref_img, cur, han)
        return np.array([dx, dy])


@dataclass
class ReglagesGuidage:
    agressivite_ra: float = 0.7        # fraction de l'erreur corrigée à chaque pas
    hysteresis_ra: float = 0.1         # part de la correction précédente gardée (lissage)
    agressivite_dec: float = 0.7
    mouvement_min_arcsec: float = 0.15  # en dessous, on ne corrige pas (bruit de seeing)
    impulsion_max_ms: int = 1500
    dec_resiste: bool = True           # la Déc ne change de sens qu'après plusieurs erreurs du même côté
    dec_pas_changement: int = 3
    pose_guidage_s: float = 2.0

    @classmethod
    def classique(cls):
        """Meilleur réglage trouvé en simulation sans loi apprise (poses de guidage de 2 s)."""
        return cls(agressivite_ra=0.5, agressivite_dec=0.5, mouvement_min_arcsec=0.3, pose_guidage_s=2.0)

    @classmethod
    def avec_loi(cls):
        """Avec la loi en anticipation, le guidage n'a plus qu'à rattraper le reste : poses plus longues
        et corrections plus douces, pour ne pas poursuivre le seeing."""
        return cls(agressivite_ra=0.3, agressivite_dec=0.3, mouvement_min_arcsec=0.4, pose_guidage_s=4.0)


class GuidageEtoiles:
    """Guidage sur étoiles, avec la loi de suivi apprise en anticipation (si l'autoguideur en a une).

    À chaque mesure : erreur en secondes d'arc par axe, correction de type PHD2, impulsions envoyées à
    la monture, et la même mesure nourrit le filtre de Kalman de la loi (`observer_suivi`)."""

    def __init__(self, autoguideur, monture, suivi: SuiviEtoiles, reglages: ReglagesGuidage = None):
        if autoguideur.matrice_inv is None:
            raise RuntimeError("autoguideur non calibré")
        self.ag = autoguideur
        self.monture = monture
        self.suivi = suivi
        self.r = reglages or (ReglagesGuidage.avec_loi() if autoguideur.loi_suivi else ReglagesGuidage.classique())
        self._precedent_ra = 0.0
        self._sens_dec = 0
        self._compte_dec = 0
        self.historique = []
        if self.ag.loi_suivi:
            self.ag.demarrer_adaptation()

    def pas(self, img: np.ndarray, t_abs: float = None) -> dict:
        t_abs = time.monotonic() if t_abs is None else t_abs
        dx, dy, n = self.suivi.mesurer(img)
        if n < 3:
            return {"ok": False, "etoiles": n}
        err_ra, err_dec = self.ag.erreur_arcsec(dx, dy)
        if self.ag.loi_suivi:
            self.ag.observer_suivi(err_ra, err_dec, t_abs)
            self.monture.definir_compensation(*self.ag.predire_compensation_a(t_abs))
        c_ra, c_dec = self.corrections(err_ra, err_dec)
        t_ra, t_dec = self._envoyer(c_ra, c_dec)
        d = {"ok": True, "t": t_abs, "etoiles": n, "err_ra": err_ra, "err_dec": err_dec,
             "impulsion_ra_ms": t_ra, "impulsion_dec_ms": t_dec}
        self.historique.append(d)
        return d

    def corrections(self, err_ra: float, err_dec: float) -> tuple[float, float]:
        """Corrections en secondes d'arc (à soustraire à l'erreur), par axe."""
        r = self.r
        c_ra = 0.0
        if abs(err_ra) >= r.mouvement_min_arcsec:
            c_ra = r.agressivite_ra * ((1.0 - r.hysteresis_ra) * err_ra + r.hysteresis_ra * self._precedent_ra)
        self._precedent_ra = err_ra
        c_dec = 0.0
        if abs(err_dec) >= r.mouvement_min_arcsec:
            sens = 1 if err_dec > 0 else -1
            if r.dec_resiste and self._sens_dec not in (0, sens):
                self._compte_dec = self._compte_dec + 1 if self._compte_dec >= 0 else 1
                if self._compte_dec >= r.dec_pas_changement:
                    self._sens_dec, self._compte_dec = sens, 0
                    c_dec = r.agressivite_dec * err_dec
            else:
                self._sens_dec, self._compte_dec = sens, 0
                c_dec = r.agressivite_dec * err_dec
        return c_ra, c_dec

    def _envoyer(self, c_ra: float, c_dec: float) -> tuple[int, int]:
        """Convertit des corrections en secondes d'arc d'axe en impulsions (vitesse de guidage 0,5×)."""
        v = 7.5205  # "/s à 0,5× sidéral
        t_ra = int(round(np.clip(-c_ra / v * 1000.0, -self.r.impulsion_max_ms, self.r.impulsion_max_ms)))
        t_dec = int(round(np.clip(-c_dec / v * 1000.0, -self.r.impulsion_max_ms, self.r.impulsion_max_ms)))
        if t_ra:
            self.monture.impulsion_guidage("w" if t_ra > 0 else "e", abs(t_ra))
        if t_dec:
            self.monture.impulsion_guidage("n" if t_dec > 0 else "s", abs(t_dec))
        self.ag.enregistrer_impulsions(t_ra * v / 1000.0, t_dec * v / 1000.0)
        return t_ra, t_dec


class GuidageParPoses:
    """Une seule caméra : la loi apprise suit pendant la pose, et chaque pose longue recale la loi.

    Après chaque pose : décalage des étoiles par rapport à la première pose (moyenne de la position
    pendant la pose), mise à jour du filtre de Kalman, nouveau taux :Tc#, et recentrage du champ si
    le décalage dépasse `recentrer_au_dela_arcsec`."""

    def __init__(self, autoguideur, monture, premiere_pose: np.ndarray, recentrer_au_dela_arcsec: float = 2.0):
        if autoguideur.matrice_inv is None:
            raise RuntimeError("autoguideur non calibré")
        self.ag = autoguideur
        self.monture = monture
        self.suivi = SuiviEtoiles(premiere_pose)
        self.seuil = float(recentrer_au_dela_arcsec)
        # Sans loi apprise, on se contente de recentrer le champ entre les poses.
        self.avec_loi = bool(autoguideur.loi_suivi)
        if self.avec_loi:
            self.ag.demarrer_adaptation()
        self.historique = []

    def apres_pose(self, img: np.ndarray, t_milieu: float) -> dict:
        dx, dy, n = self.suivi.mesurer(img)
        if n < 3:
            return {"ok": False, "etoiles": n}
        err_ra, err_dec = self.ag.erreur_arcsec(dx, dy)
        if self.avec_loi:
            self.ag.observer_suivi(err_ra, err_dec, t_milieu)
            self.monture.definir_compensation(*self.ag.predire_compensation_a(t_milieu))
        t_ra = t_dec = 0
        if math.hypot(err_ra, err_dec) > self.seuil:
            v = 7.5205
            t_ra, t_dec = int(round(err_ra / v * 1000.0)), int(round(err_dec / v * 1000.0))
            if t_ra:
                self.monture.impulsion_guidage("e" if t_ra > 0 else "w", abs(t_ra))
            if t_dec:
                self.monture.impulsion_guidage("s" if t_dec > 0 else "n", abs(t_dec))
            self.ag.enregistrer_impulsions(-err_ra, -err_dec)
        d = {"ok": True, "t": t_milieu, "etoiles": n, "err_ra": err_ra, "err_dec": err_dec,
             "recentrage": bool(t_ra or t_dec)}
        self.historique.append(d)
        return d


def qualite_etoiles(img: np.ndarray, max_etoiles: int = 25) -> dict:
    """FWHM et allongement médians des étoiles d'une pose (moments d'ordre 2), pour trier les poses."""
    lum = vers_luma(img).astype(np.float32)
    fond = float(np.median(lum))
    fwhm, allong = [], []
    for x, y, _ in detecter_etoiles(img, 5.0, max_etoiles):
        xi, yi = int(round(x)), int(round(y))
        r = 7
        p = lum[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1] - fond
        p = np.clip(p, 0, None)
        s = float(p.sum())
        if s <= 0 or p.shape[0] < 2 * r + 1 or p.shape[1] < 2 * r + 1:
            continue
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        mx, my = float((xx * p).sum() / s), float((yy * p).sum() / s)
        cxx = float(((xx - mx) ** 2 * p).sum() / s)
        cyy = float(((yy - my) ** 2 * p).sum() / s)
        cxy = float(((xx - mx) * (yy - my) * p).sum() / s)
        vp = np.sort(np.linalg.eigvalsh(np.array([[cxx, cxy], [cxy, cyy]])))
        if vp[0] <= 0:
            continue
        fwhm.append(2.3548 * math.sqrt(0.5 * (vp[0] + vp[1])))
        allong.append(math.sqrt(vp[1] / vp[0]))
    if not fwhm:
        return {"fwhm_px": float("nan"), "allongement": float("nan"), "etoiles": 0}
    return {"fwhm_px": float(np.median(fwhm)), "allongement": float(np.median(allong)), "etoiles": len(fwhm)}


class CentreChamp:
    """Position à suivre sur une image, quelle que soit la cible : centre du disque si une planète (ou la
    Lune) est dans le champ, sinon position du champ d'étoiles par rapport à la première image d'étoiles.
    Remplace la détection planétaire partout où l'autoguideur attend une position (x, y)."""

    def __init__(self, etoiles_seulement: bool = False):
        # En ciel profond, une étoile brillante défocalisée ou un noyau de galaxie ressemblent à un petit
        # disque : on ne regarde alors que le champ d'étoiles.
        self.etoiles_seulement = bool(etoiles_seulement)
        self.suivi = None

    def reinitialiser(self) -> None:
        self.suivi = None

    def __call__(self, img: np.ndarray):
        from graviton_planetaire.nettete import centroide_planete, zone_planete

        z = None if self.etoiles_seulement else zone_planete(img)
        if z is not None:
            c = centroide_planete(img, z)
            if c is not None:
                return c
        if self.suivi is None:
            try:
                self.suivi = SuiviEtoiles(img)
            except ValueError:
                return None
            return float(self.suivi.centre[0]), float(self.suivi.centre[1])
        dx, dy, n = self.suivi.mesurer(img)
        if n < 3:
            return None
        return float(self.suivi.centre[0] + dx), float(self.suivi.centre[1] + dy)


def hfr_etoiles(img: np.ndarray, max_etoiles: int = 30, rayon: int = 16) -> tuple[float, int]:
    """Rayon de demi-flux médian (HFR, px) des étoiles d'une pose et nombre d'étoiles mesurées.
    Le HFR reste mesurable loin du foyer, quand les étoiles deviennent des beignets : c'est la grandeur
    utilisée par l'autofocus en ciel profond."""
    lum = vers_luma(img).astype(np.float32)
    fond = float(np.median(lum))
    H, W = lum.shape
    yy, xx = np.mgrid[-rayon:rayon + 1, -rayon:rayon + 1]
    dist = np.hypot(xx, yy)
    valeurs = []
    for x, y, _ in detecter_etoiles(img, 5.0, max_etoiles):
        xi, yi = int(round(x)), int(round(y))
        if xi < rayon or yi < rayon or xi >= W - rayon or yi >= H - rayon:
            continue
        p = np.clip(lum[yi - rayon:yi + rayon + 1, xi - rayon:xi + rayon + 1] - fond, 0, None)
        p = np.where(dist <= rayon, p, 0.0)
        s = float(p.sum())
        if s <= 0:
            continue
        # HFR = somme(flux × distance) / somme(flux), centrée sur le barycentre local
        mx, my = float((xx * p).sum() / s), float((yy * p).sum() / s)
        valeurs.append(float((np.hypot(xx - mx, yy - my) * p).sum() / s))
    if not valeurs:
        return float("nan"), 0
    return float(np.median(valeurs)), len(valeurs)
