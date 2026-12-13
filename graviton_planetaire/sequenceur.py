"""Séquenceur automatisé : multi-filtres, capture SER, poses longues (ex. 120 s), refocus périodique et dithering."""

from dataclasses import dataclass, field
import datetime
import math
import os
import threading
import time

import cv2
import numpy as np

from .autofocus import autofocus_complet, autofocus_etoiles
from .capture import EnregistreurSER, ecrire_fits
from .ciel_profond import GuidageParPoses, hfr_etoiles
from .nettete import centroide_planete, evaluer_exposition, zone_planete
from .qualite_nuit import SuiviQualite
from .retournement import remettre_a_l_endroit
from .stacking import empiler_fits_disque, empiler_planetaire, empiler_poses_longues, empiler_ser


class ErreurCamera(RuntimeError):
    """La caméra n'a pas rendu d'image malgré les reprises."""


@dataclass
class EtapeSequence:
    nom: str = "Capture"
    filtre: str = "L"
    mode: str = "ser"                 # "ser" (planétaire rapide) ou "fits" (poses longues)
    nb_poses: int = 120               # nb frames SER ou nb poses FITS
    exposition_ms: float = 8.0        # en ms (ex. 120000 ms pour 120 s)
    gain: int = 300
    autofocus_debut: bool = True
    refocus_toutes: int = 0           # refait l'autofocus toutes les N poses (ex. toutes les 3 poses de 120s)
    dither_toutes: int = 0            # dither aléatoire toutes les N poses (poses longues)
    empiler_apres: bool = True
    garder_pct: float = 0.35
    suivi_roi: bool = False
    roi_taille: tuple[int, int] = None
    confirmer_filtre: bool = False
    refocus_si_hfr_pct: float = 0.0   # refait l'autofocus si le HFR des étoiles grossit de ce pourcentage


@dataclass
class ResultatSequence:
    fichiers: list[str] = field(default_factory=list)
    stacks: list = field(default_factory=list)
    annulee: bool = False
    arret: str = ""                   # raison d'un arrêt automatique (aube, cible basse, méridien)
    hfr: list = field(default_factory=list)
    autofocus: int = 0
    retournements: int = 0
    qualites: list = field(default_factory=list)    # QualitePose de chaque pose longue
    seeing: str = ""                                 # résumé du seeing des captures SER


class Sequenceur:
    """Orchestre filtre -> focus -> autoguidage/dithering -> capture SER ou FITS -> empilement."""

    def __init__(self, camera, focuser=None, monture=None, guideur=None,
                 gest_filtres=None, dossier_sortie: str = "captures"):
        self.camera = camera
        self.focuser = focuser
        self.monture = monture
        self.guideur = guideur
        self.gest_filtres = gest_filtres
        self.dossier_sortie = dossier_sortie
        # Mots-clés FITS ajoutés à chaque pose (focale, pixel, instrument…), remplis par la station.
        self.entete_commune = {}
        # Appelé après chaque pose longue : (chemin, image de mesure, numéro, total).
        self.apres_pose = None
        # Appelé avant chaque pose : renvoie la raison d'arrêter (aube, cible trop basse, méridien) ou None.
        self.condition_arret = None
        # Ciel profond : autofocus sur les étoiles (HFR) avec une pose courte, au lieu du contraste du disque.
        self.af_etoiles = False
        self.exposition_af_ms = 2000.0
        # Appelé avant chaque pose : None, True si la monture vient de se retourner au méridien,
        # ou la raison d'un échec (voir retournement.Retournement.appeler).
        self.retournement = None
        # Reprise sur erreur caméra (câble USB, pose qui ne revient pas) : essais, attente entre deux.
        # Au-delà de ce budget (Mo), les poses ne sont plus gardées en mémoire : l'empilement final les
        # relit depuis le disque. L'empilement en mémoire coûte environ quatre fois les images.
        self.budget_empilement_mo = 1500.0
        # Darks et flats (calibration.Calibration) appliqués aux poses avant mesure et empilement ; les
        # FITS écrits restent bruts, comme ceux de NINA, pour Siril ou PixInsight.
        self.calibration = None
        # Mise au point qui suit la température (mise_au_point_thermique.CompensateurThermique).
        self.compensation_thermique = None
        # Qualité de chaque pose (indication, la séquence continue), empilement en direct et seeing :
        # résultats passés à l'interface par `retour(type, valeur)` ("qualite", "pile", "seeing").
        self.suivi_qualite = SuiviQualite()
        self.empilement_direct = None
        self.seeing = None
        self.retour = None
        self.journal = None
        self.cible = ""
        self.essais_camera = 3
        self.attente_reprise_s = 2.0
        self.incident = None          # appelé avec un texte à chaque erreur caméra

    def _signaler(self, type_: str, valeur) -> None:
        if self.retour is not None:
            try:
                self.retour(type_, valeur)
            except Exception:
                pass

    def _apres_autofocus(self, r, et) -> None:
        if self.suivi_qualite is not None:
            self.suivi_qualite.reinitialiser()
        if r is None or getattr(r, "annule", False) or getattr(r, "plat", False):
            return
        if self.gest_filtres is not None and et is not None and et.filtre:
            lire_t = getattr(self.camera, "temperature_c", None)
            try:
                t_cap = lire_t() if callable(lire_t) else lire_t
            except Exception:
                t_cap = None
            off = self.gest_filtres.apprendre_autofocus(et.filtre, r.meilleur, temperature_c=t_cap)
            if off is not None and self.journal is not None:
                self.journal.decalage_appris(et.filtre, off, r.meilleur)
        if self.journal is not None:
            detail = f"filtre {et.filtre}" if (et is not None and et.filtre) else ""
            self.journal.fin_autofocus(r.meilleur, detail)
        if self.compensation_thermique is not None:
            self.compensation_thermique.apres_autofocus(r.meilleur, et.filtre if et else "")

    def _avec_reprise(self, fn, stop: threading.Event):
        """Appelle fn() ; sur erreur, attend, reconnecte la caméra si elle sait le faire, recommence."""
        derniere = None
        for _ in range(max(1, self.essais_camera)):
            try:
                return fn()
            except InterruptedError:
                raise
            except Exception as e:
                derniere = e
                if self.incident is not None:
                    try:
                        self.incident(f"caméra : {e}")
                    except Exception:
                        pass
                if stop.wait(self.attente_reprise_s):
                    raise InterruptedError("arrêt demandé")
                reco = getattr(self.camera, "reconnecter", None)
                if reco is not None:
                    try:
                        reco()
                    except Exception as e2:
                        derniere = e2
        raise ErreurCamera(str(derniere))

    def _cote_pilier(self):
        lire = getattr(self.monture, "cote_pilier", None)
        try:
            return lire() if lire else None
        except Exception:
            return None

    def _pose(self, et: "EtapeSequence", stop: threading.Event):
        """Pose longue : 16 bits bruts si la caméra sait le faire (ZWO), sinon image de l'aperçu.
        Renvoie (image à écrire, image de mesure, date de début UTC)."""
        debut = datetime.datetime.now(datetime.timezone.utc)
        pose = getattr(self.camera, "pose_longue", None)
        if pose is not None:
            brute = pose(et.exposition_ms, stop)
        else:
            brute = self.camera.image()
        return brute, image_de_mesure(brute, getattr(self.camera, "motif_bayer", None)), debut

    def _guider_pas(self, img: np.ndarray, ref_xy: tuple[float, float]):
        if self.monture is None or self.guideur is None or self.guideur.matrice_inv is None:
            return ref_xy
        z = zone_planete(img)
        if z is None:
            return ref_xy
        c = centroide_planete(img, z)
        if c is None:
            return ref_xy
        if ref_xy is None:
            return c
        dx, dy = c[0] - ref_xy[0], c[1] - ref_xy[1]
        self._sans_planter(self.guideur.corriger, self.monture, dx, dy)
        return ref_xy

    def _sans_planter(self, fn, *args):
        """Commande monture pendant la séquence : une erreur série passagère saute ce guidage-là au lieu
        d'arrêter la nuit."""
        try:
            return fn(*args)
        except (IOError, OSError, RuntimeError) as e:
            if self.incident is not None:
                try:
                    self.incident(f"monture : {e}")
                except Exception:
                    pass
            return None

    def _faire_autofocus(self, stop: threading.Event, reglage_af: dict, et: EtapeSequence = None):
        if self.focuser is None:
            return None
        filtre_nom = et.filtre if et else ""
        if self.journal is not None:
            self.journal.debut_autofocus("HFR étoiles" if self.af_etoiles else "contraste disque", filtre_nom)
        rappel_j = (lambda _k, _n, pos, score, _im: self.journal.point_autofocus(pos, score)) if self.journal is not None else None
        if self.af_etoiles:
            ancien = getattr(self.camera, "exposition_ms", None)
            self.camera.regler(exposition_ms=self.exposition_af_ms, gain=et.gain if et else None)
            try:
                r = autofocus_etoiles(self.focuser, self.camera, amplitude=reglage_af.get("amplitude", 1200),
                                      pas=reglage_af.get("pas", 150), poses=1, rappel=rappel_j, stop=stop)
                self._apres_autofocus(r, et)
                return r
            finally:
                if ancien is not None:
                    self.camera.regler(exposition_ms=ancien)
        restore = False
        if et is not None and et.exposition_ms > 450.0:
            self.camera.regler(exposition_ms=350.0, gain=et.gain)
            restore = True

        ref_af = [None]

        def garder_centre(im):
            ref_af[0] = self._guider_pas(im, ref_af[0])

        guider = garder_centre if (self.monture and self.guideur and self.guideur.matrice_inv is not None) else None
        try:
            r = autofocus_complet(self.focuser, self.camera, rappel=rappel_j, stop=stop, guider_fn=guider, **reglage_af)
            self._apres_autofocus(r, et)
            return r
        finally:
            if restore:
                self.camera.regler(exposition_ms=et.exposition_ms, gain=et.gain)

    def _fenetre_sur_planete(self, et: "EtapeSequence") -> bool:
        """Fenêtre de capture matérielle centrée sur la planète, si l'étape en demande une et que la
        caméra sait la lire (ZWO)."""
        if not et.roi_taille or not hasattr(self.camera, "definir_roi"):
            return False
        try:
            im = self.camera.image()
            z = zone_planete(im)
            c = centroide_planete(im, z) if z is not None else None
            cx, cy = c if c else (None, None)
            self.camera.definir_roi(et.roi_taille[0], et.roi_taille[1], cx, cy)
            return True
        except Exception as e:
            if self.incident is not None:
                self.incident(f"fenêtre de capture : {e}")
            return False

    def _capturer_ser(self, et, chemin, roi_mat, guidage, stop, reglage_af, res, rappel, idx, n_etapes):
        ref_xy = None
        perdues_avant = self.camera.images_perdues() if hasattr(self.camera, "images_perdues") else 0
        # Caméra couleur ZWO : SER en brut de Bayer, trois fois moins de données que la couleur calculée.
        motif = getattr(self.camera, "motif_bayer", None)
        brut = bool(motif) and hasattr(self.camera, "definir_video_brute") and getattr(self.camera, "est_couleur", False)
        if brut:
            self.camera.definir_video_brute(True)
        try:
            self._enregistrer_ser(et, chemin, roi_mat, guidage, stop, reglage_af, res, rappel, idx, n_etapes,
                                  motif if brut else None)
        finally:
            if brut:
                self.camera.definir_video_brute(False)
        if hasattr(self.camera, "images_perdues"):
            perdues = self.camera.images_perdues() - perdues_avant
            if perdues > 0 and self.incident is not None:
                self.incident(f"{perdues} images perdues par la caméra pendant le SER (USB saturé : réduire la fenêtre "
                              f"ou brancher sur un port USB 3)")

    def _enregistrer_ser(self, et, chemin, roi_mat, guidage, stop, reglage_af, res, rappel, idx, n_etapes, bayer):
        ref_xy = None
        with EnregistreurSER(
            chemin,
            self.camera.largeur,
            self.camera.hauteur,
            couleur=getattr(self.camera, "est_couleur", False),
            suivi_roi=et.suivi_roi and not roi_mat,
            roi_taille=None if roi_mat else et.roi_taille,
            bayer=bayer,
        ) as ser:
            for k in range(1, et.nb_poses + 1):
                if stop.is_set():
                    res.annulee = True
                    break
                if et.refocus_toutes and k > 1 and (k - 1) % et.refocus_toutes == 0 and self.focuser is not None:
                    self._faire_autofocus(stop, reglage_af, et)
                try:
                    im = self._avec_reprise(self.camera.image, stop)
                except InterruptedError:
                    res.annulee = True
                    break
                except ErreurCamera as e:
                    res.arret = f"caméra en panne ({e})"
                    break
                if k % 5 == 0:
                    # Une image sur cinq sert aux mesures ; le damier de Bayer est effacé pour elles seulement.
                    mes = image_de_mesure(im, bayer) if bayer else im
                    if self.seeing is not None:
                        v = self.seeing.mesurer_maintenant(mes)
                        if v is not None:
                            self._signaler("seeing", v)
                    if guidage:
                        ref_xy = self._guider_pas(mes, ref_xy)
                    elif roi_mat and et.suivi_roi:
                        # Sans guidage, c'est la fenêtre qui suit la planète qui dérive.
                        z = zone_planete(mes)
                        c = centroide_planete(mes, z) if z is not None else None
                        if c is not None:
                            dx, dy = c[0] - im.shape[1] / 2.0, c[1] - im.shape[0] / 2.0
                            if math.hypot(dx, dy) > 0.06 * min(im.shape[:2]):
                                self.camera.deplacer_roi(dx, dy)
                ser.ajouter(im)
                if rappel and (k == 1 or k == et.nb_poses or k % max(1, et.nb_poses // 10) == 0):
                    rappel(idx, n_etapes, k, et.nb_poses, f"[{et.nom}] SER {k}/{et.nb_poses}")

    def executer(self, etapes: list[EtapeSequence], rappel=None,
                 stop: threading.Event = None, reglage_af: dict = None) -> ResultatSequence:
        stop = stop or threading.Event()
        reglage_af = dict(reglage_af or dict(amplitude=1200, pas=150, images=8))
        os.makedirs(self.dossier_sortie, exist_ok=True)
        res = ResultatSequence()
        horodatage = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        for idx_etape, et in enumerate(etapes, start=1):
            if stop.is_set():
                res.annulee = True
                break
            if res.arret:
                break

            if rappel:
                rappel(idx_etape, len(etapes), 0, et.nb_poses, f"[{et.nom}] Filtre {et.filtre}…")

            if self.gest_filtres is not None and et.filtre in self.gest_filtres.roue.filtres():
                ancien_f = getattr(self.gest_filtres, "_dernier_nom", "") or ""
                delta_f = self.gest_filtres.changer(et.filtre, focuser=self.focuser, forcer_confirmation=et.confirmer_filtre)
                if self.journal is not None:
                    pos_foc = self.focuser.position() if self.focuser is not None else None
                    self.journal.changement_filtre(ancien_f, et.filtre, delta_f, pos_foc)

            self.camera.regler(exposition_ms=et.exposition_ms, gain=et.gain)

            est_dark = (et.filtre or "").strip().upper() == "DARK"
            if et.autofocus_debut and not est_dark and self.focuser is not None:
                if rappel:
                    rappel(idx_etape, len(etapes), 0, et.nb_poses, f"[{et.nom}] Autofocus…")
                self._faire_autofocus(stop, reglage_af, et)
                if stop.is_set():
                    res.annulee = True
                    break

            ref_xy = None
            filtre_slug = "".join(c if (c.isalnum() or c in "-_.") else "-" for c in (et.filtre or "filtre"))
            base_nom = f"{horodatage}_{idx_etape:02d}_{filtre_slug}"

            if et.mode == "ser":
                chemin = os.path.join(self.dossier_sortie, f"{base_nom}.ser")
                roi_mat = self._fenetre_sur_planete(et)
                guidage = self.monture is not None and self.guideur is not None and self.guideur.matrice_inv is not None
                try:
                    self._capturer_ser(et, chemin, roi_mat, guidage, stop, reglage_af, res, rappel,
                                       idx_etape, len(etapes))
                finally:
                    if roi_mat:
                        try:
                            self.camera.definir_roi(None)
                        except Exception:
                            pass
                res.fichiers.append(chemin)
                if self.seeing is not None:
                    res.seeing = self.seeing.resume()
                if self.journal is not None and not res.annulee:
                    off_f = self.gest_filtres.profils.get(et.filtre).offset_pas if (self.gest_filtres and et.filtre in self.gest_filtres.profils) else 0
                    self.journal.capture_sequence(
                        cible=self.cible or et.nom,
                        filtre=et.filtre,
                        mode="ser",
                        poses=et.nb_poses,
                        pose_ms=et.exposition_ms,
                        gain=et.gain,
                        focuser=self.focuser.position() if self.focuser is not None else None,
                        offset_pas=off_f,
                        seeing=res.seeing,
                        fichier=os.path.basename(chemin),
                    )
                if et.empiler_apres and not res.annulee:
                    if rappel:
                        rappel(idx_etape, len(etapes), et.nb_poses, et.nb_poses, f"[{et.nom}] Empilement Multi-AP…")
                    try:
                        st = empiler_ser(chemin, garder=et.garder_pct)
                        res.stacks.append((et.nom, st))
                    except ValueError:
                        pass
            else:
                # Mode poses longues FITS (ex. 120 s) avec autofocus périodique + dithering
                frames_mem = [] if et.empiler_apres else None
                chemins_pile = []
                sous_dossier = os.path.join(self.dossier_sortie, base_nom)
                os.makedirs(sous_dossier, exist_ok=True)
                # Ciel profond : chaque pose recentre le champ et, si une loi est apprise, la recale.
                par_poses = None
                hfr_ref, hfr_mauvais = None, 0
                cote_ref = None
                for k in range(1, et.nb_poses + 1):
                    if stop.is_set():
                        res.annulee = True
                        break
                    if self.condition_arret is not None:
                        raison = self.condition_arret()
                        if raison:
                            res.arret = raison
                            if rappel:
                                rappel(idx_etape, len(etapes), k - 1, et.nb_poses, f"[{et.nom}] Arrêt : {raison}")
                            break
                    if self.retournement is not None:
                        r = self.retournement()
                        if isinstance(r, str):
                            res.arret = r
                            if rappel:
                                rappel(idx_etape, len(etapes), k - 1, et.nb_poses, f"[{et.nom}] Arrêt : {r}")
                            break
                        if r:
                            res.retournements += 1
                            par_poses, ref_xy = None, None
                            if self.suivi_qualite is not None:
                                self.suivi_qualite.reinitialiser()
                            if rappel:
                                rappel(idx_etape, len(etapes), k - 1, et.nb_poses, f"[{et.nom}] Retournement au méridien fait")
                            # Sur un Maksutov, le miroir bascule au retournement : la mise au point bouge.
                            if self.af_etoiles and self.focuser is not None:
                                self._faire_autofocus(stop, reglage_af, et)
                                res.autofocus += 1
                                hfr_ref, hfr_mauvais = None, 0
                    if et.refocus_toutes and k > 1 and (k - 1) % et.refocus_toutes == 0 and self.focuser is not None:
                        if rappel:
                            rappel(idx_etape, len(etapes), k - 1, et.nb_poses, f"[{et.nom}] Refocus auto (pose {k})…")
                        self._faire_autofocus(stop, reglage_af, et)
                        res.autofocus += 1
                        hfr_ref = None
                    if self.compensation_thermique is not None and self.focuser is not None:
                        decale = self.compensation_thermique.avant_pose()
                        if decale and rappel:
                            rappel(idx_etape, len(etapes), k - 1, et.nb_poses,
                                   f"[{et.nom}] Mise au point suivie : {decale:+d} pas (température)")
                    try:
                        brute, im, debut = self._avec_reprise(lambda: self._pose(et, stop), stop)
                    except InterruptedError:
                        res.annulee = True
                        break
                    except ErreurCamera as e:
                        res.arret = f"caméra en panne ({e})"
                        if rappel:
                            rappel(idx_etape, len(etapes), k - 1, et.nb_poses, f"[{et.nom}] Arrêt : {res.arret}")
                        break
                    if self.calibration is not None and not self.calibration.vide:
                        im = image_de_mesure(self.calibration.appliquer(brute, {"EXPTIME": et.exposition_ms / 1000.0}),
                                             getattr(self.camera, "motif_bayer", None))
                    t_milieu = time.monotonic() - 0.5 * et.exposition_ms / 1000.0
                    # En ciel profond, une nébuleuse ou un noyau de galaxie ressemblent à un disque : on reste
                    # sur les étoiles.
                    champ_etoiles = self.af_etoiles or zone_planete(im) is None
                    if champ_etoiles and self.guideur is not None \
                            and self.guideur.matrice_inv is not None and self.monture is not None:
                        if par_poses is None:
                            try:
                                par_poses = GuidageParPoses(self.guideur, self.monture, im)
                            except (ValueError, RuntimeError):
                                par_poses = None
                        else:
                            self._sans_planter(par_poses.apres_pose, im, t_milieu)
                    else:
                        ref_xy = self._guider_pas(im, ref_xy)
                    chemin_f = os.path.join(sous_dossier, f"{base_nom}_{k:04d}.fits")
                    meta = dict(self.entete_commune)
                    meta.update({
                        "OBJECT": et.nom,
                        "FILTER": et.filtre,
                        "EXPTIME": et.exposition_ms / 1000.0,
                        "GAIN": et.gain,
                        "FOCPOS": self.focuser.position() if self.focuser else 0,
                        "DATE-OBS": debut.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
                    })
                    motif = getattr(self.camera, "motif_bayer", None)
                    if motif and brute.ndim == 2 and brute.dtype == np.uint16:
                        meta["BAYERPAT"] = motif
                    b = int(getattr(self.camera, "binning", 1) or 1)
                    meta["XBINNING"] = meta["YBINNING"] = b
                    lire_t = getattr(self.camera, "temperature_c", None)
                    t_capteur = lire_t() if lire_t else None
                    if t_capteur is not None:
                        meta["CCD-TEMP"] = round(float(t_capteur), 1)
                    lire_r = getattr(self.camera, "refroidissement", None)
                    if lire_r is not None and getattr(self.camera, "refroidie", False):
                        etat_r = lire_r()
                        if etat_r["actif"] and etat_r["consigne"] is not None:
                            meta["SET-TEMP"] = float(etat_r["consigne"])
                    if self.monture is not None:
                        ra_m, dec_m = self.monture.position()
                        meta["RA"], meta["DEC"] = ra_m, dec_m
                    cote = self._cote_pilier()
                    if cote:
                        meta["PIERSIDE"] = "EAST" if cote == "est" else "WEST"
                        cote_ref = cote_ref or cote
                    qualite = None
                    if champ_etoiles and self.suivi_qualite is not None:
                        qualite = self.suivi_qualite.evaluer(im)
                        meta["QUALITE"] = qualite.note
                        res.qualites.append(qualite)
                        self._signaler("qualite", (k, et.nb_poses, qualite))
                    hfr, n_et = hfr_etoiles(im) if champ_etoiles else (float("nan"), 0)
                    if n_et >= 3:
                        meta["HFR"] = round(hfr, 3)
                        meta["STARS"] = n_et
                        res.hfr.append(hfr)
                    ecrire_fits(chemin_f, brute, meta)
                    res.fichiers.append(chemin_f)
                    chemins_pile.append(chemin_f)
                    # Les poses d'après le retournement sont à l'envers : on les remet dans le sens des
                    # premières pour l'empilement (le FITS brut garde PIERSIDE pour Siril).
                    if frames_mem is not None:
                        if cote and cote_ref and cote != cote_ref:
                            frames_mem.append(remettre_a_l_endroit(im, "est"))
                        else:
                            frames_mem.append(im)
                    if self.empilement_direct is not None and (qualite is None or qualite.a_empiler):
                        a_l_endroit = remettre_a_l_endroit(im, "est") if (cote and cote_ref and cote != cote_ref) else im
                        self.empilement_direct.ajouter(a_l_endroit)
                        self._signaler("pile", (self.empilement_direct.image(), self.empilement_direct.n))
                    if frames_mem is not None:
                        if 4 * sum(f.nbytes for f in frames_mem) > self.budget_empilement_mo * 1e6:
                            frames_mem = None
                            if self.incident is not None:
                                self.incident("trop de poses pour la mémoire : empilement final depuis le disque")
                    # Mise au point qui dérive (température) : HFR plus gros deux poses de suite.
                    if et.refocus_si_hfr_pct > 0 and n_et >= 3 and self.focuser is not None and k < et.nb_poses:
                        if hfr_ref is None:
                            hfr_ref = hfr
                        elif hfr > hfr_ref * (1.0 + et.refocus_si_hfr_pct / 100.0):
                            hfr_mauvais += 1
                            if hfr_mauvais >= 2:
                                if rappel:
                                    rappel(idx_etape, len(etapes), k, et.nb_poses,
                                           f"[{et.nom}] HFR {hfr:.2f} px contre {hfr_ref:.2f} : autofocus")
                                self._faire_autofocus(stop, reglage_af, et)
                                res.autofocus += 1
                                hfr_ref, hfr_mauvais = None, 0
                                par_poses = None
                        else:
                            hfr_mauvais = 0
                    if self.apres_pose is not None:
                        try:
                            self.apres_pose(chemin_f, im, k, et.nb_poses)
                        except Exception:
                            pass
                    if et.dither_toutes and k < et.nb_poses and k % et.dither_toutes == 0 and self.guideur and self.monture:
                        if self.guideur.matrice_inv is not None:
                            self._sans_planter(self.guideur.dither, self.monture)
                            ref_xy = None   # réinitialise la référence sur la position ditherée
                            par_poses = None
                    if rappel:
                        rappel(idx_etape, len(etapes), k, et.nb_poses, f"[{et.nom}] Pose {k}/{et.nb_poses}")
                if et.empiler_apres and chemins_pile and not res.annulee:
                    if rappel:
                        rappel(idx_etape, len(etapes), et.nb_poses, et.nb_poses, f"[{et.nom}] Empilement Sigma-Clip…")
                    if frames_mem:
                        st = empiler_poses_longues(frames_mem)
                    else:
                        st = empiler_fits_disque(chemins_pile, calibration=self.calibration)
                    res.stacks.append((et.nom, st))
                if self.journal is not None and chemins_pile and not res.annulee:
                    off_f = self.gest_filtres.profils.get(et.filtre).offset_pas if (self.gest_filtres and et.filtre in self.gest_filtres.profils) else 0
                    self.journal.capture_sequence(
                        cible=self.cible or et.nom,
                        filtre=et.filtre,
                        mode="fits",
                        poses=len(chemins_pile),
                        pose_ms=et.exposition_ms,
                        gain=et.gain,
                        focuser=self.focuser.position() if self.focuser is not None else None,
                        offset_pas=off_f,
                        fichier=os.path.basename(sous_dossier),
                    )
        return res


def capturer_calibration(camera, type_: str, nb: int, exposition_ms: float, gain: int, dossier: str,
                         stop: threading.Event = None, rappel=None, entete: dict = None) -> list[str]:
    """Série de darks, flats ou darks de flat en 16 bits bruts, écrite dans `dossier`."""
    stop = stop or threading.Event()
    os.makedirs(dossier, exist_ok=True)
    noms = {"dark": "Dark Frame", "flat": "Flat Field", "dark_flat": "Dark Flat"}
    camera.regler(exposition_ms=exposition_ms, gain=gain)
    chemins = []
    for k in range(1, nb + 1):
        if stop.is_set():
            break
        pose = getattr(camera, "pose_longue", None)
        brute = pose(exposition_ms, stop) if pose is not None else camera.image()
        meta = dict(entete or {})
        meta.update({"IMAGETYP": noms.get(type_, type_), "EXPTIME": exposition_ms / 1000.0, "GAIN": gain,
                     "XBINNING": int(getattr(camera, "binning", 1) or 1),
                     "YBINNING": int(getattr(camera, "binning", 1) or 1)})
        motif = getattr(camera, "motif_bayer", None)
        if motif and brute.ndim == 2:
            meta["BAYERPAT"] = motif
        lire_t = getattr(camera, "temperature_c", None)
        t = lire_t() if lire_t else None
        if t is not None:
            meta["CCD-TEMP"] = round(float(t), 1)
        chemin = os.path.join(dossier, f"{type_}_{k:03d}.fits")
        ecrire_fits(chemin, brute, meta)
        chemins.append(chemin)
        if rappel:
            rappel(k, nb, f"{noms.get(type_, type_)} {k}/{nb}")
    return chemins


def image_de_mesure(img: np.ndarray, motif_bayer: str = None) -> np.ndarray:
    """Image sur laquelle on mesure (étoiles, guidage, empilement). Une pose brute de capteur couleur
    garde le damier de la matrice de Bayer : une moyenne 2 × 2 l'efface sans changer l'échelle en pixels."""
    if motif_bayer and img.ndim == 2:
        return cv2.blur(img.astype(np.float32), (2, 2))
    return img


_BASE_CIBLE = {
    "Lune":    ("ser", 4.0,   180, 200),
    "Vénus":   ("ser", 2.0,   150, 250),
    "Jupiter": ("ser", 8.0,   280, 180),
    "Mars":    ("ser", 6.0,   290, 250),
    "Mercure": ("ser", 8.0,   300, 150),
    "Saturne": ("ser", 18.0,  340, 150),
    "Uranus":  ("fits", 10000.0, 420, 8),
    "Neptune": ("fits", 20000.0, 450, 8),
}

_FACTEUR_FILTRE = {
    "UV/IR-Cut":  (1.0,  0,   "Couleur RVB naturelle (flux maximal)"),
    "Libre":      (1.0,  0,   "Position libre / luminance neutre"),
    "L":          (1.0,  0,   "Luminance large bande"),
    "R":          (1.6,  20,  "Rouge — contraste bandes / moins sensible à la turbulence"),
    "G":          (1.4,  15,  "Vert — résolution équilibrée"),
    "B":          (2.2,  35,  "Bleu — plus sombre et sensible à la turbulence"),
    "IR685":      (2.5,  50,  "Baader IR-Pass 685 nm — fige fortement la turbulence"),
    "CH4 889 nm": (40.0, 150, "ZWO Méthane 889 nm — filtre très dense (~5 % flux), gain élevé requis"),
    "CH4":        (40.0, 150, "ZWO Méthane 889 nm — filtre très dense (~5 % flux), gain élevé requis"),
    "DARK":       (1.0,  0,   "Obturateur noir opaque — calibration sans lumière"),
}


def conseiller_reglages(cible: str, filtre: str) -> dict:
    """Calcule un couple exposition / gain / mode réaliste selon la cible planétaire et le filtre."""
    nom_c = (cible or "Jupiter").split()[0]
    mode, exp0, g0, nb0 = _BASE_CIBLE.get(nom_c, ("ser", 10.0, 300, 150))
    mult_exp, delta_gain, note = _FACTEUR_FILTRE.get(filtre, (1.2, 20, f"Filtre {filtre}"))

    expo_ms = exp0 * mult_exp
    gain = min(520, g0 + delta_gain)
    if expo_ms >= 2000.0:
        mode = "fits"
        expo_ms = min(120000.0, expo_ms)
        nb_poses = max(4, min(20, int(round(120000.0 / max(expo_ms, 5000.0)))))
    elif filtre in ("CH4", "CH4 889 nm"):
        nb_poses = 60 if expo_ms >= 200.0 else 100
    else:
        nb_poses = nb0

    txt_dur = f"{expo_ms / 1000.0:.1f} s" if mode == "fits" else f"{expo_ms:.0f} ms"
    conseil = f"{nom_c} + {filtre} : {mode.upper()} {txt_dur} · gain {gain} · {nb_poses} poses ({note})"
    return {
        "mode": mode,
        "exposition_ms": float(expo_ms),
        "gain": int(gain),
        "nb_poses": int(nb_poses),
        "conseil": conseil,
    }


def _resoudre_alias_filtre(nom: str, profils: dict = None) -> str:
    clef = (nom or "").strip()
    low = clef.lower()
    if low in ("rgb", "rvb", "uvir", "uv/ir-cut"):
        return "UV/IR-Cut"
    if low in ("ch4", "ch4 889", "ch4 889 nm", "methane", "méthane"):
        if profils and "CH4 889 nm" in profils:
            return "CH4 889 nm"
        if profils and "CH4" in profils:
            return "CH4"
        return "CH4 889 nm"
    if low == "libre":
        return "Libre"
    if low == "dark":
        return "DARK"
    return clef


def construire_sequence_planetaire(
    cible: str,
    filtres=("UV/IR-Cut", "CH4 889 nm"),
    *,
    profils: dict = None,
    nb_poses: int = None,
    autofocus_debut: bool = True,
    roi_taille: tuple[int, int] = None,
    empiler_apres: bool = True,
    inclure_dark: bool = False,
) -> list[EtapeSequence]:
    """Construit une séquence planétaire multi-filtres (ex. RVB puis CH4 889 nm, et DARK final optionnel)."""
    base_nom = (cible or "Planete").split()[0]
    noms_resolus = [_resoudre_alias_filtre(f, profils) for f in filtres]
    if inclure_dark and "DARK" not in noms_resolus:
        noms_resolus.append("DARK")

    etapes = []
    for f in noms_resolus:
        est_dark = f.strip().upper() == "DARK"
        reg = conseiller_reglages(cible, f)
        p = profils.get(f) if profils else None
        if f in _FACTEUR_FILTRE or p is None or est_dark:
            expo_ms = reg["exposition_ms"]
            gain = reg["gain"]
        else:
            expo_ms = float(p.exposition_ms)
            gain = int(p.gain)
        poses = int(nb_poses) if nb_poses is not None else (5 if est_dark else reg["nb_poses"])
        mode = "fits" if est_dark else reg["mode"]
        etapes.append(EtapeSequence(
            nom=f"{base_nom}_{f}",
            filtre=f,
            mode=mode,
            nb_poses=poses,
            exposition_ms=expo_ms,
            gain=gain,
            autofocus_debut=False if est_dark else bool(autofocus_debut),
            empiler_apres=False if est_dark else bool(empiler_apres),
            suivi_roi=(mode == "ser"),
            roi_taille=roi_taille if mode == "ser" else None,
        ))
    return etapes


def tester_apercu_etape(camera, et: EtapeSequence, focuser=None, gest_filtres=None) -> tuple[np.ndarray, dict]:
    """Applique temporairement filtre + expo + gain de l'étape, capture 1 image et évalue l'exposition."""
    if gest_filtres is not None and et.filtre in gest_filtres.roue.filtres():
        gest_filtres.changer(et.filtre, focuser=focuser)
    camera.regler(exposition_ms=et.exposition_ms, gain=et.gain)
    img = camera.image()
    return img, evaluer_exposition(img)
