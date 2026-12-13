"""Banc numérique hors temps réel pour comparer des lois de suivi prédictif (ReseauPEC).

Tout est simulé : erreur périodique d'une EQ5 (harmoniques de la vis, cycle électrique du moteur),
dérive lente, bruit de centroïde dû au seeing. Ces chiffres servent à choisir et régler
l'algorithme ; ils ne remplacent pas une mesure sur la monture.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from graviton_planetaire.monture import PERIODE_VIS_EQ5_S, Autoguideur, ReseauPEC


@dataclass
class ScenarioEQ5:
    periode_s: float = PERIODE_VIS_EQ5_S
    # (ordre, amplitude ", phase rad) des harmoniques de la vis : ~20" crête à crête au total
    harmoniques: tuple = ((1, 7.0, 0.3), (2, 2.6, 1.9), (3, 1.3, 4.0), (4, 0.6, 2.2))
    cycles_elec: int = 50
    amp_elec: float = 0.35
    derive_ra: float = 0.012          # "/s, mise en station imparfaite
    courbure_ra: float = 2e-6         # "/s², réfraction qui change avec la hauteur
    derive_dec: float = -0.008
    seeing_blanc: float = 0.6         # " RMS de bruit de centroïde indépendant
    seeing_corr: float = 0.35         # " RMS de bruit corrélé (turbulence lente)
    tau_corr_s: float = 2.0
    graine: int = 0
    # Changement après l'apprentissage (charge déplacée, vis qui chauffe…) : facteur d'amplitude et décalage de phase
    facteur_apres: float = 1.0
    dephasage_apres: float = 0.0
    t_changement: float = math.inf
    phase_elec: float = 0.7
    # Points durs de la vis (dent abîmée, usure) : (phase rad, largeur rad, amplitude ")
    points_durs: tuple = ((2.1, 0.12, 2.4), (4.6, 0.25, -1.4))
    # Mouvement propre de la cible par rapport aux étoiles (" de coordonnée par s et par s²) :
    # Jupiter ~0,003 "/s, Mars jusqu'à ~0,02 "/s, Lune ~0,55 "/s en AD.
    v_cible_ra: float = 0.0
    v_cible_dec: float = 0.0
    a_cible_ra: float = 0.0
    a_cible_dec: float = 0.0
    extra: dict = field(default_factory=dict)

    def erreur_vraie(self, t) -> tuple[np.ndarray, np.ndarray]:
        """Erreur de suivi sans compensation (") sur l'AD et la Déc."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        w = 2.0 * math.pi / self.periode_s
        apres = t >= self.t_changement
        fac = np.where(apres, self.facteur_apres, 1.0)
        dph = np.where(apres, self.dephasage_apres, 0.0)
        ra = self.derive_ra * t + self.courbure_ra * t * t
        for k, a, ph in self.harmoniques:
            ra = ra + fac * a * np.sin(k * w * t + ph + dph)
        phase = np.mod(w * t + dph, 2.0 * math.pi)
        for centre, largeur, amp in self.points_durs:
            ecart = np.angle(np.exp(1j * (phase - centre)))
            ra = ra + fac * amp * np.exp(-0.5 * (ecart / largeur) ** 2)
        if self.cycles_elec and self.amp_elec:
            ra = ra + self.amp_elec * np.sin(self.cycles_elec * w * t + self.phase_elec)
        dec = self.derive_dec * t
        ra = ra - (self.v_cible_ra * t + 0.5 * self.a_cible_ra * t * t)
        dec = dec - (self.v_cible_dec * t + 0.5 * self.a_cible_dec * t * t)
        return ra, dec

    def bruit(self, n: int, dt: float, rng) -> np.ndarray:
        a = math.exp(-dt / max(self.tau_corr_s, 1e-3))
        corr = np.zeros(n)
        e = rng.normal(0.0, self.seeing_corr * math.sqrt(1.0 - a * a), n)
        for i in range(1, n):
            corr[i] = a * corr[i - 1] + e[i]
        return corr + rng.normal(0.0, self.seeing_blanc, n)


def mesurer_apprentissage(sc: ScenarioEQ5, duree_s: float, dt: float = 0.25, rng=None):
    """Série d'erreurs observées pendant l'apprentissage (sans compensation)."""
    rng = rng or np.random.default_rng(sc.graine)
    t = np.arange(0.0, duree_s, dt)
    ra, dec = sc.erreur_vraie(t)
    return t, ra + sc.bruit(len(t), dt, rng), dec + sc.bruit(len(t), dt, rng)


def ajuster_version_17_11(guideur: Autoguideur, t, eras, edecs, periode_vis_s: float = 600.0) -> None:
    """Reproduit la loi du 17/11 (fondamental seul + un MLP, période 600 s, vitesse instantanée)
    pour comparer les deux versions sur les mêmes données."""
    omega = 2.0 * math.pi / max(10.0, periode_vis_s)

    def ajuster(y):
        span = float(t[-1] - t[0])
        avec_harm = len(t) >= 24 and span >= 0.35 * periode_vis_s

        def design(tt):
            if avec_harm:
                return np.column_stack([np.ones_like(tt), tt, np.cos(omega * tt), np.sin(omega * tt)])
            return np.column_stack([np.ones_like(tt), tt])

        masque = np.ones(len(t), dtype=bool)
        for _ in range(2):
            A = design(t[masque])
            reg = np.diag([0.0, 0.0, 1e-3, 1e-3]) if avec_harm else np.zeros((2, 2))
            coeffs = np.linalg.solve(A.T @ A + reg, A.T @ y[masque])
            res = y - design(t) @ coeffs
            mad = max(0.15, float(np.median(np.abs(res))) * 1.4826)
            nouv = np.abs(res) <= 2.8 * mad
            if nouv.sum() >= max(4, len(t) // 2):
                masque = nouv
        y_base = design(t) @ coeffs
        nn = None
        if avec_harm and masque.sum() >= 30 and float(np.std(y - y_base)) > 0.08:
            nn = ReseauPEC(omega=omega)
            nn.entrainer(t[masque], (y - y_base)[masque], epochs=220, lr=0.04, part_validation=0.0)
            p_res, _ = nn.predire_avec_vitesse(t)
            A_m = design(t[masque])
            cj = np.linalg.solve(A_m.T @ A_m + np.diag([0.0, 0.0, 1e-3, 1e-3]), A_m.T @ (y - p_res)[masque])
            y_cand = design(t) @ cj + p_res
            if np.sum((y - y_cand)[masque] ** 2) < np.sum((y - y_base)[masque] ** 2) * 0.94:
                coeffs = cj
            else:
                nn = None
        return coeffs, nn

    c_ra, nn_ra = ajuster(np.asarray(eras, float))
    c_dec, nn_dec = ajuster(np.asarray(edecs, float))
    guideur._nn = {"ra": nn_ra, "dec": nn_dec}
    guideur._adapt = None
    guideur.loi_suivi = {
        "t0": 0.0, "periode_vis_s": periode_vis_s, "horizon_s": 0.0,
        "coeffs_ra": c_ra.tolist(), "coeffs_dec": c_dec.tolist(),
        "gain_nn_ra": 1.0, "gain_nn_dec": 1.0,
        "nn_ra": nn_ra.vers_dict() if nn_ra else None, "nn_dec": nn_dec.vers_dict() if nn_dec else None,
        "modele": "version du 17/11", "nb_points": len(t), "duree_s": float(t[-1]),
    }
    guideur._reconstruire_fns()


def evaluer_suivi(guideur: Autoguideur, sc: ScenarioEQ5, t_debut: float, duree_s: float,
                  dt: float = 0.25, maj_s: float = 1.0, adaptatif: bool = False, rng=None) -> dict:
    """Suivi en boucle ouverte : la monture applique le taux :Tc# prédit, remis à jour toutes les maj_s.
    Renvoie l'erreur résiduelle vraie (sans le bruit de mesure)."""
    rng = rng or np.random.default_rng(sc.graine + 1000)
    n = int(duree_s / dt)
    t = t_debut + np.arange(n) * dt
    e_ra, e_dec = sc.erreur_vraie(t)
    bruit_ra, bruit_dec = sc.bruit(n, dt, rng), sc.bruit(n, dt, rng)
    if adaptatif:
        guideur.demarrer_adaptation()
    comp_ra = comp_dec = 0.0
    taux = (0.0, 0.0)
    prochaine_maj = t[0]
    res_ra, res_dec = np.zeros(n), np.zeros(n)
    for i in range(n):
        if i:
            comp_ra += taux[0] * dt
            comp_dec += taux[1] * dt
        if t[i] >= prochaine_maj - 1e-9:
            taux = guideur.predire_compensation_a(t[i])
            prochaine_maj = t[i] + maj_s
        res_ra[i] = (e_ra[i] - e_ra[0]) + comp_ra
        res_dec[i] = (e_dec[i] - e_dec[0]) + comp_dec
        if adaptatif:
            guideur.observer_suivi(res_ra[i] + bruit_ra[i], res_dec[i] + bruit_dec[i], t[i])
    ra_c = res_ra - res_ra.mean()
    dec_c = res_dec - res_dec.mean()
    return {
        "rms_ra": float(np.sqrt(np.mean(ra_c ** 2))),
        "rms_dec": float(np.sqrt(np.mean(dec_c ** 2))),
        "crete_ra": float(np.max(ra_c) - np.min(ra_c)),
        "derive_finale_ra": float(res_ra[-1] - res_ra[0]),
    }


def comparer(sc: ScenarioEQ5, duree_apprentissage_s: float, duree_suivi_s: float) -> dict:
    """Compare sur les mêmes données : sans compensation, version du 17/11, nouvelle loi, nouvelle loi adaptative."""
    t, eras, edecs = mesurer_apprentissage(sc, duree_apprentissage_s)
    sortie = {}
    g0 = Autoguideur()
    g0.loi_suivi = None
    sortie["sans compensation"] = evaluer_suivi(g0, sc, float(t[-1]), duree_suivi_s)

    g1 = Autoguideur()
    ajuster_version_17_11(g1, t, eras, edecs)
    sortie["version du 17/11"] = evaluer_suivi(g1, sc, float(t[-1]), duree_suivi_s)

    g2 = Autoguideur()
    g2.apprendre_depuis_mesures(0.0, t, eras, edecs, sc.periode_s, True, sc.cycles_elec, 1.0)
    modele = g2.loi_suivi["modele"]
    etat = {k: (list(v) if isinstance(v, list) else v) for k, v in g2.loi_suivi.items() if k.startswith(("coeffs", "gain", "courbure", "t_courbure"))}
    sortie["nouvelle loi"] = evaluer_suivi(g2, sc, float(t[-1]), duree_suivi_s)

    for k, v in etat.items():
        g2.loi_suivi[k] = list(v) if isinstance(v, list) else v
    g2._reconstruire_fns()
    sortie["nouvelle loi + apprentissage continu"] = evaluer_suivi(g2, sc, float(t[-1]), duree_suivi_s, adaptatif=True)
    sortie["_modele"] = modele
    return sortie
