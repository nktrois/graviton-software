"""Test des moteurs : chaque axe tourne un peu dans un sens puis revient, sans GOTO.

On regarde le moteur tourner ; le logiciel vérifie de son côté que la monture (ou le focuser) a bien
compté le déplacement. Petite amplitude, vitesse de la raquette : rien ne peut taper.
"""

import threading
import time

V_SID_DEG_S = 15.041 / 3600.0


def _ecart_ra(a, b):
    return ((b - a + 180.0) % 360.0) - 180.0


def tester_axe(monture, axe: str, amplitude_deg: float = 2.0, vitesse_x: float = None,
               stop: threading.Event = None, rappel=None) -> dict:
    """axe « AD » ou « DEC ». Aller puis retour à la vitesse rapide de la raquette.
    Renvoie aller et retour mesurés (en degrés) et ok."""
    stop = stop or threading.Event()
    if vitesse_x is None:
        vitesse_x = max(getattr(monture, "VITESSES_MANUELLES", (16.0,)))
    duree = amplitude_deg / (vitesse_x * V_SID_DEG_S)
    i = 0 if axe == "AD" else 1
    mesures = []
    p0 = monture.position()
    # En DEC on part à l'opposé du pôle : depuis la position de départ (Déc 90°), monter « vers le nord »
    # ferait passer le tube de l'autre côté et la déclinaison lue redescendrait.
    sens0 = -1.0 if (i == 1 and p0[1] > 0.0) else 1.0
    for sens, nom in ((sens0, "aller"), (-sens0, "retour")):
        if stop.is_set():
            break
        if rappel:
            rappel(f"{axe} : {nom} ({amplitude_deg:g}° à {vitesse_x:g}×)")
        v = (sens * vitesse_x, 0.0) if axe == "AD" else (0.0, sens * vitesse_x)
        debut = monture.position()
        try:
            monture.vitesse_manuelle(*v)
            stop.wait(duree)
        finally:
            monture.vitesse_manuelle(0.0, 0.0)
        time.sleep(0.3)
        fin = monture.position()
        mesures.append(_ecart_ra(debut[0], fin[0]) if i == 0 else fin[1] - debut[1])
    p1 = monture.position()
    aller = mesures[0] if mesures else 0.0
    retour = mesures[1] if len(mesures) > 1 else 0.0
    reste = _ecart_ra(p0[0], p1[0]) if i == 0 else p1[1] - p0[1]
    # Vu du ciel : « ouest » (vitesse AD positive) fait baisser l'AD visée ; « nord » fait monter la Déc.
    ciel = -sens0 if i == 0 else sens0
    ok = (len(mesures) == 2 and aller * ciel >= 0.5 * amplitude_deg and retour * ciel < 0
          and abs(reste) <= 0.25 * amplitude_deg)
    return {"axe": axe, "aller": aller, "retour": retour, "reste": reste, "ok": ok, "annule": stop.is_set()}


def tester_focuser(focuser, pas: int = 200, stop: threading.Event = None, rappel=None,
                   delai_max_s: float = 30.0) -> dict:
    stop = stop or threading.Event()
    p0 = focuser.position()
    arrivees = []
    for cible in (p0 + pas, p0):
        if stop.is_set():
            break
        if rappel:
            rappel(f"Focuser : vers {cible}")
        focuser.aller_a(cible)
        fin = time.monotonic() + delai_max_s
        while focuser.en_mouvement() and time.monotonic() < fin and not stop.is_set():
            time.sleep(0.05)
        arrivees.append(focuser.position())
    ok = len(arrivees) == 2 and abs(arrivees[0] - (p0 + pas)) <= 2 and abs(arrivees[1] - p0) <= 2
    return {"axe": "Focuser", "aller": arrivees[0] - p0 if arrivees else 0,
            "retour": arrivees[1] - arrivees[0] if len(arrivees) > 1 else 0, "ok": ok, "annule": stop.is_set()}


def tester_moteurs(monture=None, focuser=None, amplitude_deg: float = 2.0, stop: threading.Event = None,
                   rappel=None) -> list:
    """AD, DEC puis focuser ; s'arrête au premier STOP. Le suivi est remis comme avant."""
    stop = stop or threading.Event()
    res = []
    if monture is not None:
        for axe in ("AD", "DEC"):
            if stop.is_set():
                break
            try:
                res.append(tester_axe(monture, axe, amplitude_deg, stop=stop, rappel=rappel))
            except Exception as e:
                res.append({"axe": axe, "ok": False, "erreur": str(e), "annule": stop.is_set()})
    if focuser is not None and not stop.is_set():
        try:
            res.append(tester_focuser(focuser, stop=stop, rappel=rappel))
        except Exception as e:
            res.append({"axe": "Focuser", "ok": False, "erreur": str(e), "annule": stop.is_set()})
    return res


def resume(resultats: list) -> str:
    lignes = []
    for r in resultats:
        if "erreur" in r:
            lignes.append(f"{r['axe']} : erreur ({r['erreur']})")
        elif r.get("annule"):
            lignes.append(f"{r['axe']} : arrêté")
        elif r["axe"] == "Focuser":
            lignes.append(f"Focuser : {r['aller']:+d} puis {r['retour']:+d} pas — {'OK' if r['ok'] else 'à vérifier'}")
        else:
            etat = "OK" if r["ok"] else "à vérifier (la monture n'a pas compté le déplacement attendu)"
            lignes.append(f"{r['axe']} : {r['aller']:+.2f}° puis {r['retour']:+.2f}° — {etat}")
    return "\n".join(lignes) or "Rien à tester : connecter la monture ou le focuser."
