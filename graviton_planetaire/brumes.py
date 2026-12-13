"""Brumes et altitude des nuages par l'angle de vue, sur une nuit de rotation.

Sur une seule image en bande méthane (889 nm), un point brillant peut être un nuage haut (peu de
méthane au-dessus) ou une brume (qui diffuse la lumière avant toute absorption) : on ne peut pas
trancher. Les deux réagissent pourtant à l'inverse quand le point s'approche du bord du disque :

- la lumière renvoyée par un nuage traverse le méthane à l'aller et au retour : elle s'éteint vers le
  bord, comme μ0·exp(−β·m), où m = (1/μ + 1/μ0)/2 est le trajet moyen et β le méthane au-dessus du nuage ;
- une brume fine diffuse d'autant plus que le trajet est long : elle s'éclaircit vers le bord, en H·m.

μ est le cosinus de l'angle d'émission (vers nous), μ0 celui de l'angle d'incidence (depuis le Soleil).
À phase nulle, μ0 = μ et m = 1/μ. Jupiter est vue jusqu'à ~11° de phase : on en tient compte.

En une nuit, la rotation fait passer chaque nuage du bord au centre puis à l'autre bord. En suivant
chaque point de la carte dans toutes les images, on ajuste I = a·μ0·exp(−β·m) + H·m et on sépare la
profondeur du nuage (β) de la brume (H). Le continuum (sans méthane) donne l'albédo A et l'exposant de
Minnaert k de chaque point : I = A·μ0^k·μ^(k−1).
"""

import math
import warnings
from dataclasses import dataclass

import numpy as np

from graviton_planetaire.cartographie import PLANETES, _grille, estimer_angle_pole, projeter_cylindrique


def _soustraire_fond_bord(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Estimation rapide du fond de ciel sur la bordure extérieure de l'image (avant détection du disque)."""
    h, w = img.shape[:2]
    b = max(4, min(h, w) // 20)
    bords = np.concatenate([img[:b, :].ravel(), img[-b:, :].ravel(), img[b:-b, :b].ravel(), img[b:-b, -b:].ravel()])
    fond = float(np.median(bords))
    if abs(fond) <= 1e-6:
        return img, 0.0
    return (img - fond).astype(np.float32), fond


def soustraire_fond_ciel(img: np.ndarray, cx: float, cy: float, rayon: float) -> tuple[np.ndarray, float]:
    """Mesure le fond de ciel / offset caméra dans une couronne hors disque (1,22 R à 1,55 R) et le soustrait.

    Sans ce retrait, un piédestal positif sur une image méthane faible (offset ZWO, voile lunaire) est
    interprété à tort comme une brume uniforme H·m. On ne tronque pas à zéro pour ne pas biaiser le bruit."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(xx - float(cx), yy - float(cy))
    anneau = (r >= 1.22 * rayon) & (r <= 1.55 * rayon)
    if int(anneau.sum()) < 40:
        anneau = r >= 1.15 * rayon
    if int(anneau.sum()) < 20:
        return img, 0.0
    fond = float(np.median(img[anneau]))
    if abs(fond) <= 1e-6:
        return img, 0.0
    return (img - fond).astype(np.float32), fond


@dataclass
class EchantillonsNuit:
    intensite: np.ndarray      # (n_images, n_lat, n_lon) ; NaN où le point n'est pas vu
    mu: np.ndarray             # (n_images, n_lat, n_lon) cosinus de l'angle d'émission
    lon_deg: np.ndarray
    lat_deg: np.ndarray
    mu0: np.ndarray = None     # cosinus de l'angle d'incidence (None : égal à mu, phase nulle)

    def eclairement(self) -> np.ndarray:
        return self.mu if self.mu0 is None else self.mu0


def echantillons_nuit(images: list, minutes: list, planete: str = "Jupiter", n_lon: int = 180, n_lat: int = 90,
                      geometries: list = None, angle_pole_deg=None, mu_min: float = 0.3,
                      phase_deg: float = 0.0, derive_deg_jour=None,
                      lat_centre_deg: float = 0.0, lat_soleil_deg: float = None) -> EchantillonsNuit:
    """Projette chaque image de la nuit sur la même grille (longitude dans le système de rotation),
    sans corriger le limbe : on garde l'intensité brute et les angles de vue et d'éclairement.

    `angle_pole_deg` : un angle pour toute la nuit, ou un par image (l'orientation change entre deux
    séries Hubble). `phase_deg` (signé) décale le Soleil en longitude par rapport à l'observateur ;
    son signe dépend du côté éclairé et peut être choisi par choisir_phase.

    `derive_deg_jour` (un nombre par latitude de la grille, ou une fonction de la latitude) : dérive des
    nuages par rapport au système de rotation. Jupiter ne tourne pas d'un bloc (l'équateur fait un tour
    ~5 min plus vite) : sur plusieurs heures, sans cette correction, un même point de la carte ne
    désigne plus le même nuage. Les échantillons sont ramenés à la position des nuages à t = 0."""
    periode_h, aplat, _ = PLANETES.get(planete, PLANETES["Jupiter"])
    if angle_pole_deg is None:
        angles = [float(np.median([estimer_angle_pole(im) for im in images[:5]]))] * len(images)
    elif np.ndim(angle_pole_deg) == 0:
        angles = [float(angle_pole_deg)] * len(images)
    else:
        angles = [float(a) for a in angle_pole_deg]
    lon, lat = _grille(n_lon, n_lat)
    phi = np.radians(lat)[:, None]
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    de = math.radians(float(lat_centre_deg))
    ds = de if lat_soleil_deg is None else math.radians(float(lat_soleil_deg))
    c_de, s_de = math.cos(de), math.sin(de)
    c_ds, s_ds = math.cos(ds), math.sin(ds)
    alpha = np.radians(float(phase_deg))
    if derive_deg_jour is None:
        derive = np.zeros(n_lat)
    elif callable(derive_deg_jour):
        derive = np.asarray([derive_deg_jour(x) for x in lat], dtype=np.float64)
    else:
        derive = np.nan_to_num(np.asarray(derive_deg_jour, dtype=np.float64))
    I, M, M0 = [], [], []
    for k, (img, t) in enumerate(zip(images, minutes)):
        mc = 360.0 * (float(t) / 60.0) / periode_h
        geo = geometries[k] if geometries is not None else None
        p = projeter_cylindrique(img, mc, aplat, n_lon, n_lat, angles[k], geometrie=geo,
                                 corriger_limbe=False, lat_centre_deg=lat_centre_deg)
        lum = p.carte if p.carte.ndim == 2 else p.carte.mean(axis=2)
        decal = derive * (float(t) / 1440.0)            # degrés parcourus par les nuages depuis t = 0
        if np.any(decal != 0.0):
            # Le nuage à la longitude L à t = 0 est en L + décalage à l'instant t.
            lum = np.stack([np.interp(lon + d, lon, row, period=360.0) for d, row in zip(decal, lum)])
        lam = np.radians(lon[None, :] + decal[:, None] - mc)
        mu = np.clip(s_phi * s_de + c_phi * c_de * np.cos(lam), 0.0, 1.0)
        mu = np.where(mu > 0.12, mu, 0.0)
        mu0 = np.clip(s_phi * s_ds + c_phi * c_ds * np.cos(lam - alpha), 0.0, 1.0)
        vu = (mu >= mu_min) & (mu0 >= mu_min)
        # Rayons cosmiques et pixels chauds : une seule valeur aberrante suffit à fausser le facteur
        # global de toute la planète. On écarte ce qui dépasse 10 fois la médiane de l'image.
        med = float(np.nanmedian(np.where(vu, lum, np.nan))) if vu.any() else 0.0
        if med > 0:
            vu = vu & (lum < 10.0 * med)
        I.append(np.where(vu, lum, np.nan))
        M.append(np.where(vu, mu, np.nan))
        M0.append(np.where(vu, mu0, np.nan))
    avec_m0 = abs(alpha) > 1e-9 or abs(ds - de) > 1e-9
    return EchantillonsNuit(np.asarray(I, np.float32), np.asarray(M, np.float32), lon, lat,
                            np.asarray(M0, np.float32) if avec_m0 else None)


def ajuster_minnaert(e: EchantillonsNuit, n_min: int = 4, ecart_mu_min: float = 0.25) -> dict:
    """Loi de Minnaert I = A·μ0^k·μ^(k−1) en chaque point (continuum) : albédo A et exposant k
    (q = 2k − 1 est l'exposant équivalent à phase nulle, I = A·μ^q). Un point n'est ajusté que s'il a
    été vu sous des angles assez différents."""
    I, mu, mu0 = e.intensite, e.mu, e.eclairement()
    ok = np.isfinite(I) & np.isfinite(mu) & np.isfinite(mu0) & (I > 0)
    # log I + log μ = log A + k·log(μ0·μ)
    x = np.where(ok, np.log(np.where(ok, mu * mu0, 1.0)), 0.0)
    y = np.where(ok, np.log(np.where(ok, I * mu, 1.0)), 0.0)
    n = ok.sum(axis=0).astype(np.float64)
    sx, sy = x.sum(axis=0), y.sum(axis=0)
    sxx, sxy = (x * x).sum(axis=0), (x * y).sum(axis=0)
    den = n * sxx - sx * sx
    etendue = _etendue_mu(ok, mu)
    valide = (n >= n_min) & (np.nan_to_num(etendue) >= ecart_mu_min) & (np.abs(den) > 1e-9)
    k = np.where(valide, (n * sxy - sx * sy) / np.where(valide, den, 1.0), np.nan)
    logA = np.where(valide, (sy - np.nan_to_num(k) * sx) / np.maximum(n, 1), np.nan)
    return {"albedo": np.exp(logA), "k": k, "q": 2.0 * k - 1.0, "n": n, "etendue_mu": etendue, "valide": valide}


def inverser_brumes(e: EchantillonsNuit, betas: np.ndarray = None, n_min: int = 5, ecart_mu_min: float = 0.3,
                    poids: np.ndarray = None, albedo: np.ndarray = None) -> dict:
    """Ajuste I = a·μ0·exp(−β·m) + H·m en chaque point de la carte méthane (m : trajet moyen).

    Pour chaque β d'une grille, (a, H) ≥ 0 sont obtenus par moindres carrés ; on garde le β qui
    explique le mieux les mesures. Renvoie les cartes β (méthane au-dessus du nuage : petit = nuage
    haut), H (brume), a (luminosité du nuage), le résidu et le nombre d'images par point.

    Avec `albedo` (carte du continuum, ajuster_minnaert), la luminosité du nuage est liée à l'albédo
    par un seul facteur pour toute la planète : a = s·A. Sinon a et β se compensent (un nuage plus
    clair et plus profond ressemble à un nuage plus sombre et plus haut) ; avec ce lien, il ne reste
    que β et H par point. s est le facteur qui explique le mieux l'ensemble de la planète."""
    if albedo is not None:
        s_glob = _facteur_albedo(e, betas, n_min, ecart_mu_min, poids, albedo)
        return _inverser_lie(e, betas, n_min, ecart_mu_min, poids, albedo, s_glob)
    if betas is None:
        betas = np.linspace(0.0, 3.0, 61)
    I, mu = e.intensite, e.mu
    ok = np.isfinite(I) & np.isfinite(mu)
    w = ok.astype(np.float64) if poids is None else np.where(ok, poids, 0.0)
    Iz = np.where(ok, I, 0.0).astype(np.float64)
    mu0z, trajet = _angles(e, ok)
    f2 = trajet
    S22 = (w * f2 * f2).sum(axis=0)
    b2 = (w * f2 * Iz).sum(axis=0)
    SII = (w * Iz * Iz).sum(axis=0)
    shape = I.shape[1:]
    meilleur = np.full(shape, np.inf)
    sortie = {k: np.full(shape, np.nan) for k in ("beta", "brume", "nuage")}
    for beta in betas:
        f1 = mu0z * np.exp(-beta * trajet)
        S11 = (w * f1 * f1).sum(axis=0)
        S12 = (w * f1 * f2).sum(axis=0)
        b1 = (w * f1 * Iz).sum(axis=0)
        det = S11 * S22 - S12 * S12
        inv = np.abs(det) > 1e-12
        a = np.where(inv, (b1 * S22 - b2 * S12) / np.where(inv, det, 1.0), 0.0)
        H = np.where(inv, (b2 * S11 - b1 * S12) / np.where(inv, det, 1.0), 0.0)
        # Contraintes physiques : intensités positives. Si l'une sort négative, on ajuste l'autre seule.
        neg_a, neg_h = a < 0, H < 0
        a = np.where(neg_h, b1 / np.maximum(S11, 1e-12), a)
        H = np.where(neg_h, 0.0, H)
        H = np.where(neg_a & ~neg_h, b2 / np.maximum(S22, 1e-12), H)
        a = np.where(neg_a & ~neg_h, 0.0, a)
        a, H = np.maximum(a, 0.0), np.maximum(H, 0.0)
        sse = SII - 2.0 * (a * b1 + H * b2) + a * a * S11 + 2.0 * a * H * S12 + H * H * S22
        mieux = sse < meilleur
        meilleur = np.where(mieux, sse, meilleur)
        sortie["beta"] = np.where(mieux, beta, sortie["beta"])
        sortie["brume"] = np.where(mieux, H, sortie["brume"])
        sortie["nuage"] = np.where(mieux, a, sortie["nuage"])
    n = ok.sum(axis=0)
    etendue = _etendue_mu(ok, mu)
    valide = (n >= n_min) & (np.nan_to_num(etendue) >= ecart_mu_min)
    for k in sortie:
        sortie[k] = np.where(valide, sortie[k], np.nan)
    sortie["residu_rms"] = np.where(valide, np.sqrt(np.maximum(meilleur, 0.0) / np.maximum(w.sum(axis=0), 1.0)), np.nan)
    sortie["n"] = n
    sortie["etendue_mu"] = etendue
    sortie["valide"] = valide
    return sortie


def choisir_phase(images_continuum: list, minutes: list, phase_abs_deg: float, **kw) -> float:
    """Signe de l'angle de phase (côté du disque éclairé) : celui qui explique le mieux le continuum
    par la loi de Minnaert. Renvoie l'angle signé."""
    meilleur = (np.inf, 0.0)
    for sgn in (1.0, -1.0):
        ph = sgn * abs(float(phase_abs_deg))
        e = echantillons_nuit(images_continuum, minutes, phase_deg=ph, **kw)
        m = ajuster_minnaert(e)
        ok = np.isfinite(e.intensite) & m["valide"][None]
        if not ok.any():
            continue
        pred = m["albedo"][None] * e.eclairement() ** m["k"][None] * e.mu ** (m["k"][None] - 1.0)
        r = np.log(np.where(ok, e.intensite, 1.0)) - np.log(np.where(ok, pred, 1.0))
        cout = float(np.mean(r[ok] ** 2))
        if cout < meilleur[0]:
            meilleur = (cout, ph)
    return meilleur[1]


def _angles(e: EchantillonsNuit, ok):
    """(μ0, trajet moyen m = (1/μ + 1/μ0)/2) aux points vus ; 1 ailleurs (sans effet, poids nul)."""
    muz = np.where(ok, e.mu, 1.0).astype(np.float64)
    mu0z = np.where(ok, e.eclairement(), 1.0).astype(np.float64)
    return mu0z, 0.5 * (1.0 / muz + 1.0 / np.maximum(mu0z, 1e-3))


def _facteur_albedo(e, betas, n_min, ecart_mu_min, poids, albedo) -> float:
    """Facteur s (luminosité des nuages en méthane / albédo du continuum) qui minimise l'écart total,
    cherché sur une grille logarithmique puis affiné."""
    def cout(s_):
        r = _inverser_lie(e, betas, n_min, ecart_mu_min, poids, albedo, s_)
        v = r["valide"]
        return float(np.nanmean(r["residu_rms"][v] ** 2)) if v.any() else np.inf

    grille = np.exp(np.linspace(np.log(0.003), np.log(5.0), 22))
    couts = [cout(x) for x in grille]
    i = int(np.argmin(couts))
    bas, haut = grille[max(0, i - 1)], grille[min(len(grille) - 1, i + 1)]
    fine = np.exp(np.linspace(np.log(bas), np.log(haut), 9))
    couts_f = [cout(x) for x in fine]
    return float(fine[int(np.argmin(couts_f))])


def _etendue_mu(ok, mu):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(np.where(ok, mu, np.nan), axis=0) - np.nanmin(np.where(ok, mu, np.nan), axis=0)


def _inverser_lie(e, betas, n_min, ecart_mu_min, poids, albedo, s_glob):
    """Ajustement avec a = s·A : pour chaque β, seule la brume H ≥ 0 reste à trouver.
    La luminosité du nuage au-dessus du méthane vaut s·A·μ0 ; le méthane l'atténue en exp(−β·m)."""
    if betas is None:
        betas = np.linspace(0.0, 3.0, 61)
    I, mu = e.intensite, e.mu
    ok = np.isfinite(I) & np.isfinite(mu)
    w = ok.astype(np.float64) if poids is None else np.where(ok, poids, 0.0)
    Iz = np.where(ok, I, 0.0).astype(np.float64)
    mu0z, trajet = _angles(e, ok)
    a = s_glob * np.where(np.isfinite(albedo), albedo, 0.0)
    f2 = trajet
    S22 = (w * f2 * f2).sum(axis=0)
    shape = I.shape[1:]
    meilleur = np.full(shape, np.inf)
    beta_m = np.full(shape, np.nan)
    brume_m = np.full(shape, np.nan)
    for beta in betas:
        reste = Iz - a[None] * mu0z * np.exp(-beta * trajet)
        H = np.maximum((w * f2 * reste).sum(axis=0) / np.maximum(S22, 1e-12), 0.0)
        sse = (w * (reste - H[None] * f2) ** 2).sum(axis=0)
        mieux = sse < meilleur
        meilleur = np.where(mieux, sse, meilleur)
        beta_m = np.where(mieux, beta, beta_m)
        brume_m = np.where(mieux, H, brume_m)
    n = ok.sum(axis=0)
    etendue = _etendue_mu(ok, mu)
    valide = (n >= n_min) & (np.nan_to_num(etendue) >= ecart_mu_min) & np.isfinite(albedo)
    return {"beta": np.where(valide, beta_m, np.nan), "brume": np.where(valide, brume_m, np.nan),
            "nuage": np.where(valide, a, np.nan), "facteur_albedo": s_glob,
            "residu_rms": np.where(valide, np.sqrt(np.maximum(meilleur, 0.0) / np.maximum(w.sum(axis=0), 1.0)), np.nan),
            "n": n, "etendue_mu": etendue, "valide": valide}


def corriger_miroir(images: list, minutes: list, planete: str = "Jupiter", angle_pole_deg=None) -> tuple[list, bool]:
    """Un renvoi coudé, ou un fichier FITS lu à l'envers, donne une image en miroir : la planète semble
    tourner dans l'autre sens et les cartes de la nuit ne se superposent plus. On garde l'orientation
    (telle quelle ou retournée gauche-droite) pour laquelle deux images éloignées dans la nuit donnent
    la même carte. Renvoie (images, retournées ou non)."""
    import cv2

    if len(images) < 2:
        return images, False
    periode_h, aplat, _ = PLANETES.get(planete, PLANETES["Jupiter"])
    # Une paire d'images à ~1 h d'écart : assez pour voir la rotation, assez peu pour que la même face
    # soit visible sur les deux.
    t = np.asarray(minutes, dtype=float)
    i = int(np.argmin(t))
    j = int(np.argmin(np.abs(t - (t[i] + 60.0))))
    if t[j] - t[i] < 15.0:
        return images, False

    def accord(a, b, ta, tb):
        ang = estimer_angle_pole(a) if angle_pole_deg is None else angle_pole_deg
        pa = projeter_cylindrique(a, 360.0 * (ta / 60.0) / periode_h, aplat, 360, 180, ang)
        pb = projeter_cylindrique(b, 360.0 * (tb / 60.0) / periode_h, aplat, 360, 180, ang)
        ok = (pa.poids > 0.5) & (pb.poids > 0.5)
        if int(ok.sum()) < 100:
            return -1.0
        la = pa.carte if pa.carte.ndim == 2 else pa.carte.mean(axis=2)
        lb = pb.carte if pb.carte.ndim == 2 else pb.carte.mean(axis=2)
        hp = lambda c: cv2.GaussianBlur(c, (0, 0), 1.0) - cv2.GaussianBlur(c, (0, 0), 6.0)
        return float(np.corrcoef(hp(la)[ok], hp(lb)[ok])[0, 1])

    tel = accord(images[i], images[j], float(minutes[i]), float(minutes[j]))
    ret = accord(np.ascontiguousarray(images[i][:, ::-1]), np.ascontiguousarray(images[j][:, ::-1]),
                 float(minutes[i]), float(minutes[j]))
    if ret > tel:
        return [np.ascontiguousarray(im[:, ::-1]) for im in images], True
    return images, False


def dessiner_brumes(res: dict, minnaert: dict, largeur_panneau: int = 480) -> np.ndarray:
    """Planche RGB 8 bits : altitude des nuages (β), brume (H) et albédo du continuum, côte à côte.
    Les points qui n'ont pas été vus sous des angles assez différents restent noirs."""
    import cv2

    v = res["valide"]

    def panneau(carte, palette, inverse=False, titre=""):
        vals = carte[v]
        if vals.size == 0:
            img = np.zeros((largeur_panneau // 2, largeur_panneau, 3), np.uint8)
        else:
            bas, haut = np.nanpercentile(vals, (2, 98))
            x = np.clip((np.nan_to_num(carte, nan=bas) - bas) / max(haut - bas, 1e-9), 0, 1)
            if inverse:
                x = 1.0 - x
            img = cv2.applyColorMap((x * 255).astype(np.uint8), palette)
            img[~v] = 0
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (largeur_panneau, largeur_panneau // 2), interpolation=cv2.INTER_NEAREST)
        bandeau = np.zeros((28, largeur_panneau, 3), np.uint8)
        cv2.putText(bandeau, titre, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        return np.vstack([bandeau, img])

    return np.hstack([
        panneau(res["beta"], cv2.COLORMAP_TURBO, inverse=True, titre="Altitude des nuages (rouge = haut)"),
        panneau(res["brume"], cv2.COLORMAP_MAGMA, titre="Brume"),
        panneau(minnaert["albedo"], cv2.COLORMAP_BONE, titre="Albedo du continuum"),
    ])


def exporter_dossier_brumes(dossier: str, res: dict, minnaert: dict, infos: dict,
                            planche_rgb: np.ndarray = None, planete: str = "Jupiter") -> str:
    """Sauvegarde toutes les matrices scientifiques (.npz + FITS 32 bits + CSV transparence + JSON + PNG)
    pour exploitation directe dans les figures de publication."""
    import csv
    import json
    import os
    import cv2
    from graviton_planetaire.capture import ecrire_fits

    os.makedirs(dossier, exist_ok=True)
    if planche_rgb is None:
        planche_rgb = dessiner_brumes(res, minnaert)
    cv2.imwrite(os.path.join(dossier, "planche_brumes.png"), cv2.cvtColor(planche_rgb, cv2.COLOR_RGB2BGR))

    np.savez(
        os.path.join(dossier, "brumes_resultats.npz"),
        beta=res["beta"],
        brume=res["brume"],
        nuage=res["nuage"],
        residu_rms=res["residu_rms"],
        valide=res["valide"],
        n=res["n"],
        etendue_mu=res["etendue_mu"],
        albedo=minnaert["albedo"],
        minnaert_k=minnaert["k"],
        minnaert_q=minnaert["q"],
        transparence_cont=np.asarray(infos.get("transparence_cont", []), dtype=np.float64),
        transparence_ch4=np.asarray(infos.get("transparence_ch4", []), dtype=np.float64),
    )

    entete_base = {
        "OBJECT": str(planete),
        "PHASEDEG": round(float(infos.get("phase_deg", 0.0)), 3),
        "SUBOBLAT": round(float(infos.get("lat_centre_deg", 0.0)), 3),
        "POLEANG": round(float(infos.get("angle_pole_deg", 0.0)), 3),
        "COUVPCT": round(100.0 * float(infos.get("couverture", 0.0)), 2),
        "SFACT": round(float(res.get("facteur_albedo", 0.0) or 0.0), 5),
    }
    for nom_f, arr in (
        ("beta.fits", res["beta"]),
        ("brume.fits", res["brume"]),
        ("albedo.fits", minnaert["albedo"]),
        ("minnaert_k.fits", minnaert["k"]),
    ):
        ecrire_fits(os.path.join(dossier, nom_f), np.nan_to_num(arr, nan=0.0).astype(np.float32), entete=entete_base)

    gc = infos.get("transparence_cont", [])
    gm = infos.get("transparence_ch4", [])
    with open(os.path.join(dossier, "transparence_nuit.csv"), "w", newline="", encoding="utf-8") as fc:
        w = csv.writer(fc)
        w.writerow(["index", "g_continuum", "g_ch4"])
        for i in range(max(len(gc), len(gm))):
            w.writerow([i, f"{gc[i]:.5f}" if i < len(gc) else "", f"{gm[i]:.5f}" if i < len(gm) else ""])

    meta = dict(infos)
    meta["planete"] = planete
    meta["facteur_albedo"] = float(res.get("facteur_albedo", 0.0) or 0.0)
    with open(os.path.join(dossier, "infos.json"), "w", encoding="utf-8") as fj:
        json.dump(meta, fj, indent=2, ensure_ascii=False)
    return dossier


def calibrer_transparence_minnaert(e: EchantillonsNuit, n_min: int = 4, ecart_mu_min: float = 0.25,
                                   n_iter: int = 6) -> tuple[EchantillonsNuit, dict, np.ndarray]:
    """Auto-calibre un facteur de transparence atmosphérique g_t par image (masse d'air, voile fin, buée)
    conjointement avec la loi de Minnaert du continuum, sous contrainte médiane(g_t) = 1."""
    n_img = e.intensite.shape[0]
    g = np.ones(n_img, dtype=np.float64)
    mu0 = e.eclairement()
    mn = None
    for _ in range(max(1, n_iter)):
        e_c = EchantillonsNuit((e.intensite / g[:, None, None]).astype(np.float32), e.mu, e.lon_deg, e.lat_deg, e.mu0)
        mn = ajuster_minnaert(e_c, n_min=n_min, ecart_mu_min=ecart_mu_min)
        if not mn["valide"].any():
            return e_c, mn, g
        pred = mn["albedo"][None] * (mu0 ** mn["k"][None]) * (e.mu ** (mn["k"][None] - 1.0))
        g_new = g.copy()
        for t in range(n_img):
            ok = (mn["valide"] & np.isfinite(e.intensite[t]) & (e.intensite[t] > 0)
                  & np.isfinite(pred[t]) & (pred[t] > 0) & (e.mu[t] >= 0.35))
            if int(ok.sum()) >= 25:
                g_new[t] = float(np.median(e.intensite[t][ok] / pred[t][ok]))
        g_new = np.clip(g_new, 0.2, 5.0)
        med = float(np.median(g_new))
        if med > 1e-9:
            g_new /= med
        diff = float(np.max(np.abs(g_new - g)))
        g = g_new
        if diff < 2e-3:
            break
    e_c = EchantillonsNuit((e.intensite / g[:, None, None]).astype(np.float32), e.mu, e.lon_deg, e.lat_deg, e.mu0)
    mn = ajuster_minnaert(e_c, n_min=n_min, ecart_mu_min=ecart_mu_min)
    return e_c, mn, g


def calibrer_transparence_brumes(e: EchantillonsNuit, albedo: np.ndarray, betas: np.ndarray = None,
                                 n_min: int = 4, ecart_mu_min: float = 0.25, poids: np.ndarray = None,
                                 n_iter: int = 4) -> tuple[EchantillonsNuit, dict, np.ndarray]:
    """Auto-calibre un facteur de transparence atmosphérique g_t par image méthane conjointement avec
    l'inversion (β, H), sous contrainte médiane(g_t) = 1. Protège H et β contre la variation de hauteur
    de la planète ou un voile nuageux au cours d'une nuit terrestre de 4 à 5 h."""
    n_img = e.intensite.shape[0]
    g = np.ones(n_img, dtype=np.float64)
    mu0 = e.eclairement()
    ok_all = np.isfinite(e.mu) & np.isfinite(mu0)
    mu0z, trajet = _angles(e, ok_all)
    s_cur = None
    res = None
    for it in range(max(1, n_iter)):
        e_c = EchantillonsNuit((e.intensite / g[:, None, None]).astype(np.float32), e.mu, e.lon_deg, e.lat_deg, e.mu0)
        if s_cur is None:
            res = inverser_brumes(e_c, betas=betas, n_min=n_min, ecart_mu_min=ecart_mu_min, poids=poids, albedo=albedo)
            s_cur = res.get("facteur_albedo")
        else:
            # Affinage local rapide autour de s_cur (5 points au lieu de 31) pour accélérer x5
            grille_s = s_cur * np.exp(np.linspace(-0.22, 0.22, 5))
            cands = [_inverser_lie(e_c, betas, n_min, ecart_mu_min, poids, albedo, float(sx)) for sx in grille_s]
            couts = [float(np.nanmean(r["residu_rms"][r["valide"]] ** 2)) if r["valide"].any() else np.inf for r in cands]
            res = cands[int(np.argmin(couts))]
            s_cur = res.get("facteur_albedo", s_cur)
        if not res["valide"].any():
            return e_c, res, g
        pred = res["nuage"][None] * mu0z * np.exp(-res["beta"][None] * trajet) + res["brume"][None] * trajet
        g_new = g.copy()
        for t in range(n_img):
            ok = (res["valide"] & np.isfinite(e.intensite[t]) & (e.intensite[t] > 0)
                  & np.isfinite(pred[t]) & (pred[t] > 0) & (e.mu[t] >= 0.35))
            if int(ok.sum()) >= 25:
                g_new[t] = float(np.median(e.intensite[t][ok] / pred[t][ok]))
        g_new = np.clip(g_new, 0.2, 5.0)
        med = float(np.median(g_new))
        if med > 1e-9:
            g_new /= med
        diff = float(np.max(np.abs(g_new - g)))
        g = g_new
        if diff < 3e-3:
            break
    e_c = EchantillonsNuit((e.intensite / g[:, None, None]).astype(np.float32), e.mu, e.lon_deg, e.lat_deg, e.mu0)
    if s_cur is not None:
        grille_s = s_cur * np.exp(np.linspace(-0.15, 0.15, 7))
        cands = [_inverser_lie(e_c, betas, n_min, ecart_mu_min, poids, albedo, float(sx)) for sx in grille_s]
        couts = [float(np.nanmean(r["residu_rms"][r["valide"]] ** 2)) if r["valide"].any() else np.inf for r in cands]
        res = cands[int(np.argmin(couts))]
    else:
        res = inverser_brumes(e_c, betas=betas, n_min=n_min, ecart_mu_min=ecart_mu_min, poids=poids, albedo=albedo)
    return e_c, res, g


def cartographier_brumes(continuum: list, minutes_continuum: list, methane: list, minutes_methane: list,
                         planete: str = "Jupiter", date=None, n_lon: int = 180, n_lat: int = 90,
                         derive_deg_jour=None, soustraire_fond: bool = True,
                         corriger_transparence: bool = True, lat_centre_deg: float = None,
                         lat_soleil_deg: float = None, phase_deg: float = None) -> tuple[dict, dict, dict]:
    """Chaîne complète pour une nuit : soustraction du fond de ciel, miroir, géométrie de chaque image,
    latitude sub-terrestre D_E, éclairement (phase), auto-calibration de transparence atmosphérique par
    image, puis ajustement point par point. Les images méthane reprennent le rayon et l'orientation du
    continuum (même planète, même échelle ; leur bord, très sombre, est mal défini). Renvoie (brumes, Minnaert, infos)."""
    from graviton_planetaire.cartographie import _ajuster_limbe
    from graviton_planetaire.ephemerides import geometrie_cible
    from graviton_planetaire.traitement import _geometrie_disque, _vers_luma_f32

    _, aplat, _ = PLANETES.get(planete, PLANETES["Jupiter"])
    cont = [_vers_luma_f32(np.asarray(im, np.float32)) for im in continuum]
    ch4 = [_vers_luma_f32(np.asarray(im, np.float32)) for im in methane]
    fonds_c, fonds_m = [0.0] * len(cont), [0.0] * len(ch4)
    if soustraire_fond:
        # Retrait initial du fond de ciel sur les bords AVANT détection du disque (protège _geometrie_disque en CH4)
        for idx, im in enumerate(cont):
            cont[idx], fonds_c[idx] = _soustraire_fond_bord(im)
        for idx, im in enumerate(ch4):
            ch4[idx], fonds_m[idx] = _soustraire_fond_bord(im)
    cont, miroir = corriger_miroir(cont, minutes_continuum, planete)
    if miroir:
        ch4 = [np.ascontiguousarray(im[:, ::-1]) for im in ch4]

    def geometrie(im, angle, rayon=None):
        cx, cy, rx, ry, _ = _geometrie_disque(im)
        cx, cy, re = _ajuster_limbe(im, cx, cy, max(rx, ry / max(1.0 - aplat, 1e-3)), aplat, angle)
        return (cx, cy, re if rayon is None else rayon)

    angle = float(np.median([estimer_angle_pole(im) for im in cont]))
    geo_c = [geometrie(im, angle) for im in cont]
    rayon = float(np.median([g[2] for g in geo_c]))
    geo_m = [geometrie(im, angle, rayon) for im in ch4]

    if soustraire_fond:
        # Affinage précis du fond sur la couronne hors disque (1,22 R .. 1,55 R)
        for idx, (im, (cx, cy, re)) in enumerate(zip(cont, geo_c)):
            cont[idx], dfc = soustraire_fond_ciel(im, cx, cy, re)
            fonds_c[idx] += dfc
        for idx, (im, (cx, cy, re)) in enumerate(zip(ch4, geo_m)):
            ch4[idx], dfm = soustraire_fond_ciel(im, cx, cy, re)
            fonds_m[idx] += dfm

    de_val = 0.0 if lat_centre_deg is None else float(lat_centre_deg)
    ds_val = lat_soleil_deg
    phase = 0.0 if phase_deg is None else float(phase_deg)
    if date is not None:
        try:
            gc = geometrie_cible(planete, date)
            if lat_centre_deg is None:
                de_val = float(gc.get("lat_centre_deg", 0.0))
            if lat_soleil_deg is None:
                ds_val = float(gc.get("lat_soleil_deg", de_val))
            if phase_deg is None:
                frac = gc["fraction_eclairee"]
                phase_abs = float(np.degrees(np.arccos(np.clip(2.0 * frac - 1.0, -1.0, 1.0))))
                phase = choisir_phase(cont, minutes_continuum, phase_abs, planete=planete, n_lon=n_lon, n_lat=n_lat,
                                      geometries=geo_c, angle_pole_deg=angle,
                                      lat_centre_deg=de_val, lat_soleil_deg=ds_val)
        except KeyError:
            pass
    kw = dict(planete=planete, n_lon=n_lon, n_lat=n_lat, angle_pole_deg=angle, phase_deg=phase,
              derive_deg_jour=derive_deg_jour, mu_min=0.25, lat_centre_deg=de_val, lat_soleil_deg=ds_val)
    eco = echantillons_nuit(cont, minutes_continuum, geometries=geo_c, **kw)
    ec = echantillons_nuit(ch4, minutes_methane, geometries=geo_m, **kw)
    if corriger_transparence:
        eco, mn, g_cont = calibrer_transparence_minnaert(eco, n_min=4, ecart_mu_min=0.25)
        ec, res, g_ch4 = calibrer_transparence_brumes(ec, albedo=mn["albedo"], n_min=4, ecart_mu_min=0.25)
    else:
        mn = ajuster_minnaert(eco, n_min=4, ecart_mu_min=0.25)
        res = inverser_brumes(ec, n_min=4, ecart_mu_min=0.25, albedo=mn["albedo"])
        g_cont = np.ones(len(cont), dtype=np.float64)
        g_ch4 = np.ones(len(ch4), dtype=np.float64)
    lat = ec.lat_deg[:, None] * np.ones((1, n_lon))
    infos = {
        "phase_deg": phase, "miroir": miroir, "angle_pole_deg": angle, "rayon_px": rayon,
        "lat_centre_deg": de_val,
        "lat_soleil_deg": de_val if ds_val is None else float(ds_val),
        "fond_cont_med": float(np.median(fonds_c)) if fonds_c else 0.0,
        "fond_ch4_med": float(np.median(fonds_m)) if fonds_m else 0.0,
        "transparence_cont": g_cont.tolist(),
        "transparence_ch4": g_ch4.tolist(),
        "couverture": float(np.mean(res["valide"][np.abs(lat) < 60])),
        "duree_h": (max(minutes_methane) - min(minutes_methane)) / 60.0,
    }
    return res, mn, infos
