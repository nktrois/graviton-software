"""Poses longues simulées sur une EQ5 : flou des étoiles pendant chaque pose selon la méthode de suivi.

L'erreur de la monture vient du scénario EQ5 de pec_simulation (harmoniques de la vis, points durs,
cycle moteur, dérive avec courbure). Les mesures sont bruitées par le seeing, moyenné sur la durée de
chaque pose de mesure. On mesure, pour chaque pose longue, l'écart-type de la position de l'étoile
pendant la pose (le flou ajouté par le suivi) et le décalage du champ d'une pose à l'autre.
"""

import dataclasses
import math

import numpy as np

from graviton_planetaire.ciel_profond import GuidageEtoiles, ReglagesGuidage
from graviton_planetaire.monture import Autoguideur
from graviton_planetaire.pec_simulation import ScenarioEQ5, mesurer_apprentissage

DT = 0.25


@dataclasses.dataclass
class Seance:
    pose_s: float = 180.0            # pose longue
    nb_poses: int = 20
    pause_s: float = 10.0            # lecture + téléchargement entre deux poses
    pose_guidage_s: float = 2.0      # caméra de guidage, si les réglages n'en donnent pas
    tours_appris: float = 1.0        # apprentissage de la loi sur une étoile brillante, avant la séance
    bruit_pose_longue: float = 0.05  # " : centroïde d'un champ d'étoiles sur une pose de plusieurs minutes


class _MontureVirtuelle:
    """Reçoit les ordres :Tc# et les impulsions de guidage ; la position est intégrée par simuler()."""

    def __init__(self):
        self.taux = (0.0, 0.0)
        self.impulsions = []

    def definir_compensation(self, ra, dec):
        self.taux = (float(ra), float(dec))

    def impulsion_guidage(self, direction, duree_ms):
        v = 7.5205 * duree_ms / 1000.0
        self.impulsions.append({"e": (-v, 0.0), "w": (v, 0.0), "n": (0.0, v), "s": (0.0, -v)}[direction])


class _SuiviParfait:
    """Mesure directe (déjà en secondes d'arc d'axe) : la simulation fournit l'erreur bruitée."""

    def __init__(self):
        self.valeur = (0.0, 0.0)

    def mesurer(self, _img):
        return self.valeur[0], self.valeur[1], 10


def _guideur_appris(sc: ScenarioEQ5, tours: float):
    t, er, ed = mesurer_apprentissage(sc, tours * sc.periode_s)
    g = Autoguideur()
    g.apprendre_depuis_mesures(0.0, t, er, ed, sc.periode_s, True, sc.cycles_elec, 1.0)
    g.matrice_inv = np.eye(2) * 1000.0 / 7.5205   # 1 px = 1" d'axe : les mesures arrivent en "
    return g, float(t[-1])


def simuler(methode: str, sc: ScenarioEQ5, seance: Seance, graine: int = 0, reglages: ReglagesGuidage = None) -> dict:
    """methode : 'sideral', 'loi', 'poses' (loi + recalage par les poses longues), 'guidage' (guidage
    classique sur étoile, sans loi) ou 'guidage+loi' (guidage avec la loi en anticipation)."""
    rng = np.random.default_rng(graine + 7)
    sc = dataclasses.replace(sc, graine=graine)
    loi = methode in ("loi", "poses", "guidage+loi")
    if loi:
        ag, t0 = _guideur_appris(sc, seance.tours_appris)
    else:
        ag, t0 = Autoguideur(), sc.periode_s * seance.tours_appris
        ag.matrice_inv = np.eye(2) * 1000.0 / 7.5205
    mont = _MontureVirtuelle()
    guide = None
    suivi = _SuiviParfait()
    if methode.startswith("guidage"):
        guide = GuidageEtoiles(ag, mont, suivi, reglages)
        if not loi:
            ag.loi_suivi = None
    elif loi:
        ag.demarrer_adaptation()

    duree = seance.nb_poses * (seance.pose_s + seance.pause_s)
    n = int(duree / DT)
    t = t0 + np.arange(n) * DT
    e_ra, e_dec = sc.erreur_vraie(t)
    b_ra, b_dec = sc.bruit(n, DT, rng), sc.bruit(n, DT, rng)
    pos = np.zeros((n, 2))
    comp = np.zeros(2)
    corr = np.zeros(2)
    prochaine_tc = t[0]
    pose_guide = guide.r.pose_guidage_s if guide is not None else seance.pose_guidage_s
    prochaine_guide = t[0] + pose_guide
    debut_guide = 0
    if loi:
        mont.definir_compensation(*ag.predire_compensation_a(t[0]))
    for i in range(n):
        if i:
            comp += np.array(mont.taux) * DT
        if loi and methode != "guidage+loi" and t[i] >= prochaine_tc:
            mont.definir_compensation(*ag.predire_compensation_a(t[i]))
            prochaine_tc = t[i] + 1.0
        for d in mont.impulsions:
            corr += np.array(d)
        mont.impulsions.clear()
        pos[i] = (e_ra[i] - e_ra[0], e_dec[i] - e_dec[0]) + comp + corr
        if guide is not None and t[i] >= prochaine_guide:
            # Pose de guidage : position moyenne pendant la pose, plus le seeing moyenné.
            sl = slice(debut_guide, i + 1)
            suivi.valeur = (float(np.mean(pos[sl, 0] + b_ra[sl])), float(np.mean(pos[sl, 1] + b_dec[sl])))
            guide.pas(None, t[i])
            prochaine_guide = t[i] + pose_guide
            debut_guide = i + 1
        if loi and methode == "guidage+loi" and t[i] >= prochaine_tc:
            mont.definir_compensation(*ag.predire_compensation_a(t[i]))
            prochaine_tc = t[i] + 1.0

    flous, decalages = [], []
    periode = seance.pose_s + seance.pause_s
    for k in range(seance.nb_poses):
        a = int((k * periode) / DT)
        b = int((k * periode + seance.pose_s) / DT)
        p = pos[a:b]
        flous.append(float(np.sqrt(np.mean(np.sum((p - p.mean(axis=0)) ** 2, axis=1)))))
        decalages.append(p.mean(axis=0))
        if methode == "poses":
            # Après la pose : mesure de la position moyenne, recalage de la loi et recentrage.
            moy = p.mean(axis=0) + rng.normal(0, seance.bruit_pose_longue, 2)
            t_milieu = float(t[(a + b) // 2])
            ag.observer_suivi(float(moy[0]), float(moy[1]), t_milieu)
            mont.definir_compensation(*ag.predire_compensation_a(t_milieu))
            if math.hypot(*moy) > 2.0 and b < n:
                corr -= moy
                ag.enregistrer_impulsions(-float(moy[0]), -float(moy[1]))
                pos[b:] -= moy   # le recentrage prend effet pendant la pause
    decalages = np.asarray(decalages)
    derive = float(np.max(np.linalg.norm(decalages - decalages[0], axis=1)))
    return {"flou_median": float(np.median(flous)), "flou_p90": float(np.percentile(flous, 90)),
            "flous": flous, "derive_champ_max": derive}


def comparer(sc: ScenarioEQ5 = None, seance: Seance = None, graines=(0, 1, 2)) -> dict:
    sc = sc or ScenarioEQ5()
    seance = seance or Seance()
    res = {}
    for m in ("sideral", "loi", "poses", "guidage", "guidage+loi"):
        rs = [simuler(m, sc, seance, g) for g in graines]
        res[m] = {k: float(np.mean([r[k] for r in rs])) for k in ("flou_median", "flou_p90", "derive_champ_max")}
    return res
