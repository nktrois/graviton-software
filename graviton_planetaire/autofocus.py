"""Autofocus par contraste : balayage, mesure de netteté, ajustement, placement."""

from dataclasses import dataclass, field
import threading
import time

import numpy as np

from .nettete import inverser, nettete_serie


@dataclass
class Resultat:
    meilleur: int
    points: list = field(default_factory=list)      # [(position, netteté)]
    courbe: tuple = None                            # (a, b, c, p0, fond) : n = fond + exp(a(p-p0)² + b(p-p0) + c)
    au_bord: bool = False
    plat: bool = False                              # aucun pic visible : mise au point trop loin
    annule: bool = False


class Annule(Exception):
    pass


class CameraInversee:
    """Caméra dont les images sont rendues en négatif : autofocus sur une cible sombre sur fond clair.
    Tout le reste (pose, gain, nom…) passe à la vraie caméra."""

    def __init__(self, camera):
        self._camera = camera

    def image(self, *a, **k):
        return inverser(self._camera.image(*a, **k))

    def __getattr__(self, nom):
        return getattr(self._camera, nom)


# Approche finale par le bas, plus longue que le jeu du focuser : 257 ± 20 pas mesurés sur le
# Mak 150 (5 + 5 balayages alternés). 120 pas, l'ancienne valeur, ne rattrapait pas tout le jeu.
JEU_APPROCHE = 400


def est_plat(points, contraste=0.35):
    val = np.array([v for _, v in points], float)
    return val.max() <= 0 or (val.max() - np.median(val)) / val.max() < contraste


def ajuster(points):
    """Sommet de la courbe : on retire le niveau de fond, puis parabole
    sur le logarithme des points proches du pic."""
    pos = np.array([p for p, _ in points], float)
    brut = np.array([v for _, v in points], float)
    val = np.maximum(brut - 0.98 * brut.min(), 1e-9)
    i = int(np.argmax(val))
    au_bord = i == 0 or i == len(val) - 1
    garde = val >= 0.25 * val[i]
    if garde.sum() < 3:
        garde = np.zeros_like(val, bool)
        garde[max(0, i - 1):i + 2] = True
    p, v = pos[garde], np.log(val[garde])
    if len(p) < 3:
        return int(pos[i]), None, True
    p0 = p.mean()
    a, b, c = np.polyfit(p - p0, v, 2)
    if a >= 0:
        return int(pos[i]), None, au_bord
    sommet = p0 - b / (2 * a)
    sommet = float(np.clip(sommet, pos.min(), pos.max()))
    return int(round(sommet)), (a, b, c, p0, 0.98 * brut.min()), au_bord


def autofocus(focuser, camera, centre=None, amplitude=1500, pas=150, images=12,
              garder=0.5, jeu=JEU_APPROCHE, rappel=None, stop: threading.Event = None, guider_fn=None, *,
              refuser_placement_incertain=False, mesure_serie=None) -> Resultat:
    """Balaye [centre - amplitude, centre + amplitude] en montant toujours,
    puis se place au sommet de la courbe en arrivant par le bas (avec suivi actif optionnel)."""
    stop = stop or threading.Event()
    if centre is None:
        centre = focuser.position()
    positions = list(range(int(centre - amplitude), int(centre + amplitude) + 1, int(pas)))
    positions = [p for p in positions if 0 <= p <= focuser.position_max]

    def bouger(p):
        focuser.aller_a(p)
        while focuser.en_mouvement():
            if stop.is_set():
                focuser.arreter()
                raise Annule()
            stop.wait(0.02)

    points = []
    try:
        bouger(max(0, positions[0] - jeu))
        for k, p in enumerate(positions):
            bouger(p)
            camera.image()                       # une image jetée : elle a pu bouger pendant le mouvement
            serie = []
            for _ in range(images):
                if stop.is_set():
                    raise Annule()
                serie.append(camera.image())
            score = (mesure_serie or nettete_serie)(serie, garder)
            points.append((p, score))
            if guider_fn is not None:
                try:
                    guider_fn(serie[-1])
                except Exception:
                    pass
            if rappel:
                rappel(k + 1, len(positions), p, score, serie[-1])
        plat = est_plat(points)
        if plat:
            meilleur, courbe, au_bord = int(centre), None, False
        else:
            meilleur, courbe, au_bord = ajuster(points)
        if refuser_placement_incertain and (plat or courbe is None or au_bord
                                            or not positions[0] < meilleur < positions[-1]):
            return Resultat(focuser.position(), points, au_bord=au_bord or not plat, plat=plat)
        bouger(max(0, meilleur - jeu))
        bouger(meilleur)
    except Annule:
        return Resultat(focuser.position(), points, annule=True)
    return Resultat(meilleur, points, courbe, au_bord, est_plat(points))


def autofocus_complet(focuser, camera, amplitude=1500, pas=150, images=12, jeu=JEU_APPROCHE,
                      rappel=None, stop=None, essais=4, guider_fn=None, mesure_serie=None) -> Resultat:
    """Balayage large ; s'il ne voit pas de pic il élargit, si le pic est au bord il recentre ;
    puis balayage fin autour du sommet (garde la planète centrée via guider_fn si fourni)."""
    centre = focuser.position()
    r = None
    for _ in range(essais):
        r = autofocus(focuser, camera, centre, amplitude, pas, images, jeu=jeu,
                      rappel=rappel, stop=stop, guider_fn=guider_fn, mesure_serie=mesure_serie)
        if r.annule:
            return r
        if r.plat:
            amplitude, pas = amplitude * 2, pas * 2
        elif r.au_bord:
            centre = r.meilleur
        else:
            break
    if r.plat:
        return r
    # Si près du sommet, la courbe est presque plate par nature : c'est le balayage large qui prouve qu'il y a un sommet.
    fin = autofocus(focuser, camera, r.meilleur, amplitude / 4, max(10, pas / 4), images,
                    jeu=jeu, rappel=rappel, stop=stop, guider_fn=guider_fn, mesure_serie=mesure_serie)
    if fin.plat and not fin.annule:
        meilleur, courbe, au_bord = ajuster(fin.points)
        if courbe is None or au_bord:                # le balayage fin n'apprend rien : on garde le sommet du large
            meilleur, courbe = r.meilleur, r.courbe
        for p in (max(0, int(meilleur) - jeu), int(meilleur)):
            focuser.aller_a(p)
            while focuser.en_mouvement():
                if stop is not None and stop.is_set():
                    focuser.arreter()
                    return Resultat(focuser.position(), fin.points, annule=True)
                time.sleep(0.02)
        return Resultat(int(meilleur), fin.points, courbe)
    return fin


def ajuster_v(points):
    """Fond de la courbe en V du HFR : HFR² est une parabole de la position (hyperbole des étoiles
    défocalisées). Renvoie (meilleure position, (a, b, c) de HFR² = a p² + b p + c, au bord)."""
    pts = [(p, h) for p, h in points if np.isfinite(h)]
    if len(pts) < 3:
        return None, None, True
    pos = np.array([p for p, _ in pts], float)
    hfr = np.array([h for _, h in pts], float)
    i = int(np.argmin(hfr))
    au_bord = i == 0 or i == len(hfr) - 1
    a, b, c = np.polyfit(pos, hfr ** 2, 2)
    if a <= 0:
        return int(pos[i]), None, au_bord
    sommet = float(np.clip(-b / (2 * a), pos.min(), pos.max()))
    return int(round(sommet)), (a, b, c), au_bord


def autofocus_etoiles(focuser, camera, centre=None, amplitude=1500, pas=150, poses=2, jeu=JEU_APPROCHE,
                      rappel=None, stop: threading.Event = None, essais=3, fin=True) -> Resultat:
    """Autofocus du ciel profond : HFR médian des étoiles à chaque position, courbe en V, placement au
    fond en arrivant par le bas. Recentre le balayage si le minimum est au bord. `points` contient
    (position, -HFR) pour que les graphes « plus haut = mieux » restent valables."""
    from .ciel_profond import hfr_etoiles

    stop = stop or threading.Event()
    centre = focuser.position() if centre is None else centre

    def bouger(p):
        focuser.aller_a(int(p))
        while focuser.en_mouvement():
            if stop.is_set():
                focuser.arreter()
                raise Annule()
            stop.wait(0.02)

    tous = []
    try:
        for _ in range(essais):
            positions = [p for p in range(int(centre - amplitude), int(centre + amplitude) + 1, int(pas))
                         if 0 <= p <= focuser.position_max]
            mesures = []
            bouger(max(0, positions[0] - jeu))
            for k, p in enumerate(positions):
                bouger(p)
                camera.image()
                h = []
                for _ in range(poses):
                    if stop.is_set():
                        raise Annule()
                    im = camera.image()
                    v, n = hfr_etoiles(im)
                    if n >= 3:
                        h.append(v)
                hfr = float(np.median(h)) if h else float("nan")
                mesures.append((p, hfr))
                tous.append((p, -hfr if np.isfinite(hfr) else float("nan")))
                if rappel:
                    rappel(k + 1, len(positions), p, -hfr if np.isfinite(hfr) else float("nan"), im)
            meilleur, courbe, au_bord = ajuster_v(mesures)
            if meilleur is None:
                amplitude, pas = amplitude * 2, pas * 2
                continue
            if au_bord:
                centre = meilleur
                continue
            break
        if meilleur is None:
            bouger(centre)
            return Resultat(int(centre), [t for t in tous if np.isfinite(t[1])], plat=True)
        bouger(max(0, meilleur - jeu))
        bouger(meilleur)
    except Annule:
        return Resultat(focuser.position(), [t for t in tous if np.isfinite(t[1])], annule=True)
    if fin and pas > 20:
        # Second balayage serré autour du fond du V, comme en planétaire.
        r = autofocus_etoiles(focuser, camera, meilleur, amplitude / 4, max(10, pas / 4), poses, jeu,
                              rappel, stop, essais=1, fin=False)
        if not r.plat and not r.annule:
            return Resultat(r.meilleur, [t for t in tous if np.isfinite(t[1])] + r.points, None, r.au_bord, False)
    return Resultat(meilleur, [t for t in tous if np.isfinite(t[1])], None, au_bord, False)
