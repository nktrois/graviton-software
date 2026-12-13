"""Station complète Graviton — imagerie planétaire, suivi EQ5, astrométrie, ADC, filtres, capture, mosaïques & ondelettes."""

import datetime
import math
import os
from dataclasses import asdict
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import serial.tools.list_ports
from PySide6.QtCore import QEvent, Qt, QThread, Signal, QTimer, QRectF, QPointF, QUrl
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QFont, QPainterPath, QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QApplication, QDialog, QMainWindow, QWidget, QLabel, QPushButton, QComboBox, QSpinBox, QDoubleSpinBox,
    QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QProgressBar, QSizePolicy, QMessageBox, QInputDialog,
    QLineEdit, QStackedWidget, QCheckBox, QSlider, QTableWidget, QTableWidgetItem, QHeaderView,
    QFileDialog, QScrollArea, QRadioButton, QButtonGroup, QTextBrowser, QListWidget, QListWidgetItem,
)

from .adc import MesureADC, mesurer_dispersion
from .astrometrie import (
    calculer_echantillonnage_et_fov,
    centrer_cible,
    recentrer_planete_direct,
    rechercher_et_centrer_spirale,
    capturer_pour_resolution,
    detecter_etoiles,
    resoudre_champ,
    trouver_astap,
)
from .autofocus import autofocus_complet, autofocus_etoiles
from .benchmark import BenchmarkConfig, executer_benchmark_jupiter
from .alpaca import ClientAlpaca, decouvrir
from .appareils_alpaca import CameraAlpaca, FocuserAlpaca, MontureAlpaca, RoueAlpaca
from .camera import CameraSimulee, CameraZWO, generer_catalogue_local, trouver_sdk_zwo
from .catalogue_ciel import (charger_site, coordonnees_date, gene_lunaire, lune, cibles_ce_soir, est_ciel_profond, temps_sideral_local_deg, verifier_pointage, hauteur_azimut, lire_coordonnees, passage_meridien,
                             sauver_site)
from .ciel_profond import CentreChamp, hfr_etoiles, qualite_etoiles
from .essai_moteurs import resume as resume_essai_moteurs, tester_moteurs
from .calibration import Calibration, exposition_flat, maitre_dark, maitre_flat
from .mise_au_point_thermique import CompensateurThermique, ModeleThermique
from .qualite_nuit import EmpilementDirect, Seeing
from . import __version__, langue, reglages_ui
from .refroidissement import RampeRefroidissement
from .plugins import DOSSIER_UTILISATEUR, Contexte, charger_plugins
from .retournement import Retournement
from .journal_nuit import JournalNuit
from .mise_en_station import SuiviReglage, mesurer_axe
from .station_ui import (DialogueAPropos, DialogueAvantMoteurs, DialogueProfils, EcranDemarrage, Mascotte, sauver_profils, Histogramme, REGLAGES_MODE, RESSOURCES, Raquette, Voyant, charger_profils,
                         etirer_auto)
from .capture import EnregistreurSER, lire_ser, ecrire_fits, lire_fits, extraire_horodatage_fichier
from .ephemerides import CATALOGUE, coordonnees_cible, toutes_cibles, vitesse_apparente
from .identification import identifier_planete
from .focuser import FocuserMoonlite, FocuserSimule
from .interrogateur import InterrogateurMateriel
from .monture import (Autoguideur, CHEMIN_PEC_DEFAUT, CYCLES_ELEC_NEMA17, PERIODE_VIS_EQ5_S,
                      Monture, MontureLX200, MontureSimulee)
from .mosaique import executer_mosaique, planifier_grille_mosaique
from .nettete import centroide_planete, inverser, nettete, tenengrad_serie, zone_planete
from .roue_filtres import (
    CHEMIN_FILTRES_DEFAUT,
    POSITIONS_ROUE_GRAVITON,
    GestFiltres,
    ProfilFiltre,
    RoueFiltresManuelle,
    RoueFiltresSerie,
    RoueFiltresSimulee,
    charger_profils_filtres,
)
from .sequenceur import (
    EtapeSequence,
    Sequenceur,
    capturer_calibration,
    conseiller_reglages,
    construire_sequence_planetaire,
    tester_apercu_etape,
)
from .stacking import empiler_planetaire, empiler_poses_longues, empiler_ser
from .brumes import cartographier_brumes, dessiner_brumes, exporter_dossier_brumes
from .cartographie import (PLANETES, dessiner_planisphere, dessiner_profil_vents, mosaique_nuit,
                           projeter_cylindrique, vents_nuit)
from .traitement import (
    ajuster_niveaux,
    aligner_rvb,
    deconvoluer_richardson_lucy,
    fusionner_multibandes,
    ondelettes,
)

STYLE = """
* { font-family: 'Segoe UI', system-ui, sans-serif; font-size: 9.5pt; color: #e6e8eb; }
QMainWindow, QWidget { background: #0d1016; }
QLabel { background: transparent; }
QScrollArea { border: none; background: transparent; }
QStackedWidget { border: 1px solid #242934; border-radius: 6px; background: #11151d; }
QPushButton#onglet { background: #161a24; border: 1px solid #242934; padding: 6px 2px; color: #8b919c; font-size: 8.5pt; }
QPushButton#onglet:checked { background: #1e2432; color: #ffb347; border-color: #ffb347; font-weight: 600; }
QGroupBox { border: 1px solid #262b36; border-radius: 6px; margin-top: 12px; padding: 10px 8px 8px; background: #151922; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #8b919c; font-weight: 600; }
QPushButton { background: #1e232e; border: 1px solid #2f3644; border-radius: 5px; padding: 5px 8px; }
QPushButton:hover { border-color: #ffb347; }
QPushButton:pressed { background: #2b3242; }
QPushButton#principal { background: #ffb347; color: #161616; font-weight: 600; border: none; }
QPushButton#actif_vert { background: #1f5133; color: #86efac; font-weight: 600; border: 1px solid #22c55e; }
QPushButton#danger { color: #ff7a6b; border-color: #5b2e2e; }
QPushButton:disabled { color: #5a606b; border-color: #21252f; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #0d1016; border: 1px solid #2f3644; border-radius: 5px; padding: 3px 6px; }
QProgressBar { background: #0d1016; border: 1px solid #2f3644; border-radius: 5px; text-align: center; height: 14px; }
QProgressBar::chunk { background: #ffb347; border-radius: 4px; }
QTableWidget { background: #0d1016; border: 1px solid #262b36; gridline-color: #202530; }
QHeaderView::section { background: #1a1f2b; color: #8b919c; padding: 4px; border: 1px solid #262b36; }
QLabel#position { font-size: 20pt; font-weight: 600; }
QLabel#discret { color: #8b919c; font-size: 8.5pt; }
QLabel#marque { color: #3CCB78; font-size: 13pt; font-weight: 700; letter-spacing: 3px; padding-right: 10px; }
QLabel#titrepage { color: #ffb347; font-size: 11pt; font-weight: 600; padding: 2px 2px 6px; }
QPushButton#mode { padding: 5px 14px; color: #8b919c; }
QPushButton#mode:checked { background: #2a2230; color: #ffb347; border-color: #ffb347; font-weight: 600; }
QListWidget#navigation { background: #11151d; border: 1px solid #242934; border-radius: 6px; padding: 6px 4px; outline: none; }
QListWidget#navigation::item { padding: 9px 10px; border-radius: 5px; color: #b4b9c2; margin: 1px 0; }
QListWidget#navigation::item:hover { background: #1a1f2b; }
QListWidget#navigation::item:selected { background: #2a2230; color: #ffb347; border-left: 3px solid #ffb347; }
QStatusBar { background: #0a0c11; border-top: 1px solid #1d222c; color: #8b919c; }
QScrollBar:vertical { background: transparent; width: 8px; }
QScrollBar::handle:vertical { background: #2a303c; border-radius: 4px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
"""


class Graphe(QWidget):
    """Petit graphe : une série de points, une courbe optionnelle, une ligne verticale optionnelle."""

    def __init__(self, titre, parent=None):
        super().__init__(parent)
        self.titre = titre
        self.points = []
        self.courbe = []
        self.repere = None
        self.setMinimumHeight(140)

    def definir(self, points, courbe=(), repere=None):
        self.points, self.courbe, self.repere = list(points), list(courbe), repere
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect().adjusted(40, 22, -12, -20)
        p.fillRect(self.rect(), QColor("#151922"))
        p.setPen(QColor("#8b919c"))
        p.drawText(10, 15, langue.tr(self.titre))
        p.setPen(QPen(QColor("#262b36"), 1))
        p.drawRect(r)
        tous = self.points + self.courbe
        if len(tous) < 2:
            return
        xs = [a for a, _ in tous]
        ys = [b for _, b in tous]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        if x1 == x0:
            x1 += 1
        if y1 == y0:
            y1 += 1
        y1 += (y1 - y0) * 0.08

        def ecran(x, y):
            return QPointF(r.left() + (x - x0) / (x1 - x0) * r.width(), r.bottom() - (y - y0) / (y1 - y0) * r.height())

        p.setPen(QColor("#5a606b"))
        p.setFont(QFont("Segoe UI", 8))
        p.drawText(r.left(), r.bottom() + 14, f"{x0:g}")
        p.drawText(r.right() - 40, r.bottom() + 14, f"{x1:g}")
        if self.repere is not None:
            p.setPen(QPen(QColor("#ffb347"), 1, Qt.DashLine))
            a = ecran(self.repere, y0)
            p.drawLine(QPointF(a.x(), r.top()), QPointF(a.x(), r.bottom()))
        if self.courbe:
            chemin = QPainterPath(ecran(*self.courbe[0]))
            for c in self.courbe[1:]:
                chemin.lineTo(ecran(*c))
            p.setPen(QPen(QColor("#ffb347"), 1.6))
            p.drawPath(chemin)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#e6e8eb"))
        for pt in self.points:
            p.drawEllipse(ecran(*pt), 2.4, 2.4)


class GrapheGuidage(QWidget):
    """Graphe de suivi EQ5 : erreur AD (bleu) et DEC (rouge-orange) centrée sur 0 + verdict qualité."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.samples = deque(maxlen=90)   # (err_ra_arcsec, err_dec_arcsec)
        self.actif = False
        self.setMinimumHeight(140)

    def ajouter(self, err_ra: float, err_dec: float):
        self.samples.append((float(err_ra), float(err_dec)))
        self.update()

    def vider(self):
        self.samples.clear()
        self.update()

    def rms(self) -> tuple[float, float, float]:
        if not self.samples:
            return 0.0, 0.0, 0.0
        arr = np.asarray(self.samples, dtype=float)
        ra_rms = float(np.sqrt(np.mean(arr[:, 0] ** 2)))
        dec_rms = float(np.sqrt(np.mean(arr[:, 1] ** 2)))
        tot = float(math.hypot(ra_rms, dec_rms))
        return tot, ra_rms, dec_rms

    def verdict(self) -> tuple[str, QColor]:
        if not self.samples:
            return ("En attente" if self.actif else "Inactif"), QColor("#8b919c")
        tot, _, _ = self.rms()
        if tot <= 1.2:
            return f"BON ({tot:.2f}\")", QColor("#22c55e")
        if tot <= 2.5:
            return f"MOYEN ({tot:.2f}\")", QColor("#ffb347")
        return f"DÉRIVE ({tot:.2f}\")", QColor("#ef4444")

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect().adjusted(34, 22, -10, -18)
        p.fillRect(self.rect(), QColor("#151922"))

        verdict_txt, v_coul = self.verdict()
        p.setPen(QColor("#8b919c"))
        p.drawText(8, 15, langue.tr("Suivi EQ5 (AD/DEC)"))
        p.setPen(v_coul)
        p.setFont(QFont("Segoe UI", 8.5, QFont.Bold))
        p.drawText(r.right() - 88, 15, verdict_txt)
        p.setFont(QFont("Segoe UI", 8))

        p.setPen(QPen(QColor("#262b36"), 1))
        p.drawRect(r)

        echelle = 3.0
        if self.samples:
            pic = max(max(abs(a), abs(b)) for a, b in self.samples)
            echelle = max(3.0, min(15.0, pic * 1.25))

        def yy(val):
            return r.center().y() - max(-1.0, min(1.0, val / echelle)) * (r.height() / 2.0 - 2.0)

        # Bande verte de tolérance ±1,5" + ligne centrale 0
        y_top_ok, y_bot_ok = yy(1.5), yy(-1.5)
        p.fillRect(QRectF(r.left() + 1, y_top_ok, r.width() - 2, y_bot_ok - y_top_ok), QColor(34, 197, 94, 22))
        p.setPen(QPen(QColor("#334155"), 1, Qt.DashLine))
        p.drawLine(QPointF(r.left(), r.center().y()), QPointF(r.right(), r.center().y()))

        p.setPen(QColor("#5a606b"))
        p.drawText(4, int(r.top() + 8), f"+{echelle:.0f}\"")
        p.drawText(6, int(r.bottom()), f"-{echelle:.0f}\"")
        p.drawText(r.left() + 4, r.bottom() + 13, langue.tr("AD (bleu) · DEC (rouge)"))

        if len(self.samples) < 2:
            return
        n = len(self.samples)
        path_ra = QPainterPath()
        path_dec = QPainterPath()
        for idx, (ra_e, dec_e) in enumerate(self.samples):
            x = r.left() + (idx / max(1, n - 1)) * r.width()
            if idx == 0:
                path_ra.moveTo(x, yy(ra_e))
                path_dec.moveTo(x, yy(dec_e))
            else:
                path_ra.lineTo(x, yy(ra_e))
                path_dec.lineTo(x, yy(dec_e))
        p.setPen(QPen(QColor("#4da6ff"), 1.6))
        p.drawPath(path_ra)
        p.setPen(QPen(QColor("#ff6b6b"), 1.6))
        p.drawPath(path_dec)


class CibleADC(QWidget):
    """Indicateur visuel vectoriel de dispersion atmosphérique Rouge/Bleu."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mesure = MesureADC(0.0, 0.0, 0.0, 0.0, "Mono")
        self.setFixedHeight(110)

    def definir(self, m: MesureADC):
        self.mesure = m
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        cx, cy = 58, self.height() // 2
        rayon = 42
        p.fillRect(self.rect(), QColor("#0d1016"))
        p.setPen(QPen(QColor("#2a303d"), 1))
        p.drawEllipse(QPointF(cx, cy), rayon, rayon)
        p.drawEllipse(QPointF(cx, cy), rayon * 0.45, rayon * 0.45)
        p.drawLine(cx - rayon, cy, cx + rayon, cy)
        p.drawLine(cx, cy - rayon, cx, cy + rayon)

        m = self.mesure
        coul = QColor("#22c55e") if m.qualite == "Optimal" else (QColor("#ffb347") if m.qualite == "À ajuster" else QColor("#ef4444"))
        if m.qualite in ("Mono", "Aucune cible"):
            coul = QColor("#64748b")
        echelle = rayon / 3.0
        px = max(-rayon, min(rayon, m.dx_rb * echelle))
        py = max(-rayon, min(rayon, m.dy_rb * echelle))
        p.setPen(QPen(coul, 2.2))
        p.drawLine(QPointF(cx, cy), QPointF(cx + px, cy + py))
        p.setBrush(coul)
        p.drawEllipse(QPointF(cx + px, cy + py), 4, 4)

        p.setPen(QColor("#e6e8eb"))
        p.drawText(118, 28, f"État : {m.qualite}")
        p.setPen(QColor("#8b919c"))
        p.drawText(118, 48, f"Écart R-B : {m.dispersion_px:.2f} px")
        p.drawText(118, 66, f"ΔX {m.dx_rb:+.2f}  ΔY {m.dy_rb:+.2f}")
        p.drawText(118, 84, f"Angle : {m.angle_deg:.0f}°")


# Un QThread détruit pendant qu'il tourne fait quitter tout le programme sans message. Chaque fil de travail se
# garde donc lui-même ici, du démarrage jusqu'à sa vraie fin, même si la fenêtre a oublié sa référence.
_FILS_VIVANTS = set()


def _garder_vivant(fil: QThread) -> None:
    _FILS_VIVANTS.add(fil)                       # dès la création : start() peut suivre de près l'oubli
    fil.finished.connect(lambda: _FILS_VIVANTS.discard(fil))


class Flux(QThread):
    """Lit la caméra principale (et la caméra de suivi optionnelle), calcule netteté et ADC."""
    image_prete = Signal(object, object, float, object)
    image_guide = Signal(object)

    def __init__(self, camera, camera_guide=None):
        super().__init__()
        _garder_vivant(self)
        self.camera = camera
        self.camera_guide = camera_guide
        self.actif = True
        self.pause = threading.Event()
        self.adc_actif = False
        self.inverser = False            # cible sombre sur fond clair : on voit et on mesure le négatif
        self._tick_guide = 0

    def run(self):
        while self.actif:
            if not self.pause.is_set():
                try:
                    img = self.camera.image()
                    if self.inverser:
                        img = inverser(img)  # affichage et netteté seulement : les captures lisent la caméra
                    zone = zone_planete(img)
                    score = nettete(img, zone) if zone else 0.0
                    m_adc = mesurer_dispersion(img, zone) if self.adc_actif else None
                    self.image_prete.emit(img, zone, score, m_adc)
                except Exception:
                    time.sleep(0.15)
            # La 2e caméra de suivi continue de lire même pendant la pause / poses longues !
            self._tick_guide += 1
            if self.camera_guide is not None and self._tick_guide % 6 == 0:
                try:
                    self.image_guide.emit(self.camera_guide.image())
                except Exception:
                    pass
            time.sleep(0.03)


# Maîtres darks et flats, à côté des captures (Documents\Graviton\captures\maitres pour l'exe).
DOSSIER_MAITRES = os.path.join("captures", "maitres")


class TacheTravail(QThread):
    """Thread générique pour tâche longue (autofocus, résolution astrométrique, séquence, empilement)."""
    progression = Signal(object)
    fini = Signal(object)

    def __init__(self, fn):
        super().__init__()
        _garder_vivant(self)
        self.fn = fn
        self.stop = threading.Event()

    def run(self):
        try:
            r = self.fn(self.stop, self.progression.emit)
        except Exception as e:
            r = e
        self.fini.emit(r)


# Version publique : cache ce qui n'a pas encore été validé sur le vrai matériel (voir _masquer_hors_edition_publique).
EDITION_PUBLIQUE = os.environ.get("GRAVITON_EDITION_COMPLETE") != "1"
PAGES_HORS_EDITION_PUBLIQUE = ("Science", "Filtres", "Dispersion (ADC)")


class Fenetre(QMainWindow):
    # Résultat de :XV# lu dans le fil de l'interrogateur, rapporté au fil Qt (int ou exception).
    _resultat_vitesse_max = Signal(object)

    @property
    def guidage_ref(self):
        return self.__dict__.get("_guidage_ref")

    @guidage_ref.setter
    def guidage_ref(self, valeur):
        self.__dict__["_guidage_ref"] = valeur
        guideur = self.__dict__.get("guideur")
        if valeur is None and guideur is not None:
            guideur.reinitialiser_reference_adaptation()

    _signal_filtre_manuel = Signal(str, object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Graviton {__version__} — station d'astrophotographie")
        self.resize(1500, 900)

        self.focuser = None
        self.camera = None
        self.camera_suivi = None
        self.monture = None
        self.roue = None
        self.profils_filtres = charger_profils_filtres(CHEMIN_FILTRES_DEFAUT)
        self.gest_filtres = None
        self.catalogue = []
        self.guideur = Autoguideur()
        self.flux = None
        self.interrogateur = None
        self._etat_materiel: dict = {}
        self._focuser_muet_connexion = False
        self.tache = None
        self.historique = deque(maxlen=300)
        self.t0 = time.monotonic()

        self.guidage_ref = None
        self.guidage_ref_cam2 = None
        self.dernier_guide_t = 0.0
        self.dernier_ser = None
        self.image_empilee = None
        self.image_traitee = None
        self.voir_resultat = False
        self.etapes_seq: list[EtapeSequence] = []
        self.bandes_mb = {"rgb": None, "ir": None, "ch4": None}
        self._maj_expo_lock = False

        self._signal_filtre_manuel.connect(self._demander_filtre_manuel)

        centre = QWidget()
        self.setCentralWidget(centre)
        principal = QVBoxLayout(centre)
        principal.setContentsMargins(8, 6, 8, 4)
        principal.setSpacing(6)

        # Bandeau : nom, mode d'imagerie, profil optique, cible et connexion.
        self.profils = charger_profils()
        bandeau = QHBoxLayout()
        self.mascotte = Mascotte(self._humeur_de_fond)
        bandeau.addWidget(self.mascotte)
        titre = QLabel("GRAVITON")
        titre.setObjectName("marque")
        bandeau.addWidget(titre)
        self.bt_mode_plan = QPushButton("Planétaire")
        self.bt_mode_cp = QPushButton("Ciel profond")
        self._grp_mode = QButtonGroup(self)
        for i, bt in enumerate((self.bt_mode_plan, self.bt_mode_cp)):
            bt.setCheckable(True)
            bt.setObjectName("mode")
            self._grp_mode.addButton(bt, i)
            bandeau.addWidget(bt)
        self.bt_mode_plan.setChecked(True)
        self._grp_mode.idClicked.connect(self._changer_mode)
        bandeau.addSpacing(12)
        bandeau.addWidget(QLabel("Profil"))
        self.cb_profil = QComboBox()
        self.cb_profil.addItems([p.nom for p in self.profils])
        self.bt_profils = QPushButton("Profils…")
        self.bt_profils.setToolTip("Ajouter ou modifier un profil (télescope + caméra) ; rempli depuis la caméra connectée")
        self.bt_profils.clicked.connect(lambda: self._gerer_profils())
        self.cb_profil.currentIndexChanged.connect(self._appliquer_profil)
        self.cb_profil.setMinimumWidth(260)
        bandeau.addWidget(self.cb_profil)
        bandeau.addWidget(self.bt_profils)
        self.l_profil = QLabel("")
        self.l_profil.setObjectName("discret")
        bandeau.addWidget(self.l_profil, 1)
        self.journal = None
        self._t_journal_img = 0.0
        self.chk_journal = QCheckBox("Journal labo")
        self.chk_journal.setObjectName("journal")
        self.chk_journal.setToolTip("Enregistre toute la nuit en direct (images, guidage, autofocus, moteurs, "
                                    "événements) dans captures/nuit_…, pour l'article")
        self.chk_journal.toggled.connect(self._basculer_journal)
        bandeau.addWidget(self.chk_journal)
        principal.addLayout(bandeau)

        corps = QHBoxLayout()
        corps.setSpacing(8)
        principal.addLayout(corps, 1)

        # Colonne gauche : navigation par étape de la nuit, façon NINA.
        self.navigation = QListWidget()
        self.navigation.setObjectName("navigation")
        self.navigation.setFixedWidth(178)

        # Centre : image, histogramme, outils d'affichage et graphes.
        gauche = QVBoxLayout()
        barre_vue = QHBoxLayout()
        self.l_cible_statut = QLabel("Hors ligne")
        self.l_cible_statut.setObjectName("discret")
        self.cb_etirement = QComboBox()
        self.cb_etirement.addItems(["Image brute", "Étirement auto (ciel profond)"])
        self.cb_etirement.setToolTip("L'étirement auto fait ressortir le fond de ciel, les étoiles et les nébuleuses")
        self.cb_zoom = QComboBox()
        self.cb_zoom.addItems(["Ajusté", "100 %", "200 %"])
        self.chk_etoiles = QCheckBox("Étoiles (FWHM)")
        self.chk_etoiles.setToolTip("Entoure les étoiles détectées et affiche leur finesse moyenne")
        self.bt_bascule_vue = QPushButton("Afficher image traitée")
        self.bt_bascule_vue.setCheckable(True)
        self.bt_bascule_vue.clicked.connect(self._basculer_vue)
        self.bt_bascule_vue.setEnabled(False)
        barre_vue.addWidget(self.l_cible_statut, 1)
        barre_vue.addWidget(self.cb_etirement)
        barre_vue.addWidget(self.cb_zoom)
        barre_vue.addWidget(self.chk_etoiles)
        barre_vue.addWidget(self.bt_bascule_vue)
        gauche.addLayout(barre_vue)

        self.vue = QLabel("Pas de caméra connectée")
        self.vue.setAlignment(Qt.AlignCenter)
        self.vue.setMinimumSize(480, 360)
        self.vue.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.vue.setStyleSheet("background: #05070a; border: 1px solid #242934; border-radius: 6px; color: #5a606b;")
        gauche.addWidget(self.vue, 1)
        self.histogramme = Histogramme()
        gauche.addWidget(self.histogramme)

        graphes = QHBoxLayout()
        self.g_direct = Graphe("Netteté en direct")
        self.g_af = Graphe("Courbe d'autofocus")
        self.g_guide = GrapheGuidage()
        for g_ in (self.g_direct, self.g_af, self.g_guide):
            g_.setMaximumHeight(150)
        graphes.addWidget(self.g_direct, 1)
        graphes.addWidget(self.g_af, 1)
        graphes.addWidget(self.g_guide, 1)
        gauche.addLayout(graphes)

        # Pages : chaque étape de la nuit.
        self.onglets = QStackedWidget()
        pages = [
            ("Équipement", "Connexion, caméra, focuser, mise au point", self._tab_materiel()),
            ("Mise en station", "Alignement polaire en trois résolutions astrométriques", self._tab_mise_en_station()),
            ("Ciel ce soir", "Planètes, galaxies, nébuleuses : hauteur, méridien, cadrage, GOTO", self._tab_cibles()),
            ("Cadrage & GOTO", "Cible, résolution astrométrique, mosaïque", self._tab_mosaique()),
            ("Suivi & guidage", "Calibration, loi de la vis, guidage", self._tab_suivi()),
            ("Filtres", "Roue, décalages de mise au point", self._tab_filtres()),
            ("Dispersion (ADC)", "Correcteur de dispersion atmosphérique", self._tab_adc()),
            ("Capture", "Vidéos planétaires et poses longues", self._tab_capture()),
            ("Séquences", "Nuit automatisée multi-filtres", self._tab_sequences()),
            ("Traitement", "Empilement, ondelettes, multibande, cartes", self._tab_traitement()),
            ("Science", "Modèles, télémétrie, équations", self._tab_science()),
            ("Plugins", "Extensions : Muon et celles que l'on ajoute", self._tab_plugins()),
        ]
        for idx, (titre_p, aide, widget) in enumerate(pages):
            item = QListWidgetItem(titre_p)
            item.setToolTip(aide)
            self.navigation.addItem(item)
            self.onglets.addWidget(self._enrouler(widget))
        self.navigation.setProperty("_traduire_elements", True)
        self.navigation.currentRowChanged.connect(self._changer_page)
        page_col = QWidget()
        page_col.setFixedWidth(540)
        vp = QVBoxLayout(page_col)
        vp.setContentsMargins(0, 0, 0, 0)
        self.l_titre_page = QLabel(pages[0][0])
        self.l_titre_page.setObjectName("titrepage")
        vp.addWidget(self.l_titre_page)
        vp.addWidget(self.onglets, 1)
        self.navigation.setCurrentRow(0)

        # Colonne droite : commandes toujours visibles (monture, focuser, caméra).
        self.raquette = Raquette(self)
        commandes = QWidget()
        commandes.setFixedWidth(232)
        vc = QVBoxLayout(commandes)
        vc.setContentsMargins(0, 0, 0, 0)
        vc.addWidget(self.raquette)
        vc.addWidget(self._panneau_rapide())
        vc.addStretch(1)

        colonne_nav = QVBoxLayout()
        colonne_nav.setContentsMargins(0, 0, 0, 0)
        colonne_nav.addWidget(self.navigation, 1)
        self.bt_apropos = QPushButton("À propos")
        self.bt_apropos.setFixedWidth(178)
        self.bt_apropos.setToolTip("Version, licence et comment citer Graviton")
        self.bt_apropos.clicked.connect(lambda: DialogueAPropos(self).exec())
        colonne_nav.addWidget(self.bt_apropos)
        corps.addLayout(colonne_nav)
        corps.addLayout(gauche, 1)
        corps.addWidget(page_col)
        corps.addWidget(commandes)

        # Barre d'état : voyants des appareils, guidage, résolution.
        self.voyants = {n: Voyant(n) for n in ("Caméra", "Monture", "Focuser", "Roue", "ASTAP")}
        for v in self.voyants.values():
            self.statusBar().addPermanentWidget(v)
        self.l_etat_guidage = QLabel("")
        self.statusBar().addPermanentWidget(self.l_etat_guidage)

        self.minuteur = QTimer(self)
        self.minuteur.timeout.connect(self._maj_etat)
        self.minuteur.start(250)
        self._synchroniser_listes_filtres()
        self._maj_statut_astap()
        self.voyants["ASTAP"].definir(bool(trouver_astap()))
        self._appliquer_profil(self.cb_profil.currentIndex())
        self._maj_fov_calcule()
        self._activer(False)
        if EDITION_PUBLIQUE:
            self._masquer_hors_edition_publique()
        elif os.path.isfile(CHEMIN_PEC_DEFAUT) and self.guideur.charger_loi(CHEMIN_PEC_DEFAUT):
            self.l_guide.setText(f"Profil vis EQ5 chargé auto ({self.guideur.loi_suivi['modele']}) · Recaler la phase (4 min)")

    def _masquer_hors_edition_publique(self):
        """Version publique : seul ce qui a marché sur le vrai matériel reste visible. Le code des autres outils
        (suivi prédictif, roue à filtres, ADC, Alpaca, journal labo, page Science, campagne d'article) reste là,
        mais il est caché tant qu'il n'a pas été validé. GRAVITON_EDITION_COMPLETE=1 montre tout."""
        for i in range(self.navigation.count()):
            it = self.navigation.item(i)
            if (it.data(langue.ROLE_FR) or it.text()) in PAGES_HORS_EDITION_PUBLIQUE:
                it.setHidden(True)
        self.chk_neuronal.setChecked(False)
        r = self.raquette
        for w in (r.cb_filtre, r.bt_filtre_suiv, self.voyants["Roue"]):
            w.setVisible(False)
        for lab in r.findChildren(QLabel):
            if lab.text() == "Filtre":
                lab.setVisible(False)
        for w in (self.chk_journal, self.chk_neuronal, self.cb_duree_derive, self.bt_apprendre_derive,
                  self.bt_sauver_pec, self.bt_charger_pec, self.bt_resync_pec, self.port_roue):
            w.setVisible(False)
        for lab in self.findChildren(QLabel):
            if lab.text() in ("Durée d'apprentissage", "Roue à filtres"):
                lab.setVisible(False)
        for gb in self.findChildren(QGroupBox):
            if gb.title().startswith(("ASCOM Alpaca", "Campagne Benchmark")):
                gb.setVisible(False)

    def _basculer_journal(self, oui: bool):
        if oui and self.journal is None:
            p = self.profils[self.cb_profil.currentIndex()]
            self.journal = JournalNuit(infos={
                "profil": asdict(p), "echelle_arcsec_px": p.echelle_arcsec_px, "champ_deg": p.champ_deg,
                "cible": self.cb_cible.currentText(), "mode_connexion": self.mode.currentText(),
                "camera": type(self.camera).__name__ if self.camera else None,
                "monture": type(self.monture).__name__ if self.monture else None,
                "focuser": type(self.focuser).__name__ if self.focuser else None,
            })
            if self.monture or self.focuser:
                self.journal.demarrer_moteurs(self.monture, self.focuser, passif=True)
            if self.interrogateur is not None:
                self.interrogateur.definir_journal(self.journal)
            self.statusBar().showMessage(f"Journal labo : {os.path.abspath(self.journal.dossier)}", 10000)
        elif not oui and self.journal is not None:
            if self.interrogateur is not None:
                self.interrogateur.definir_journal(None)
            self.journal.fermer()
            self.statusBar().showMessage(f"Journal fermé : {os.path.abspath(self.journal.dossier)}", 10000)
            self.journal = None

    def _filtre_actuel(self) -> str:
        g = getattr(self, "gest_filtres", None)
        return (getattr(g, "_dernier_nom", None) or "") if g else ""

    def _noter(self, type_: str, detail: str = ""):
        if self.journal is not None:
            self.journal.evenement(type_, detail)

    def _mode_ciel_profond(self) -> bool:
        return hasattr(self, "profils") and self.profils[self.cb_profil.currentIndex()].mode == "ciel_profond"

    def _changer_page(self, idx: int):
        if idx < 0:
            return
        self.onglets.setCurrentIndex(idx)
        it = self.navigation.item(idx)
        nom_fr = it.data(langue.ROLE_FR) or it.text()
        self.l_titre_page.setText(nom_fr)
        if nom_fr == "Science":
            self._maj_onglet_science()

    def _panneau_rapide(self) -> QGroupBox:
        """Commandes rapides : focuser (pas fins et grands pas), caméra (pose, gain), boucle d'aperçu."""
        b = QGroupBox("Focuser et caméra")
        g = QGridLayout(b)
        g.setSpacing(4)
        self.l_focus_rapide = QLabel("Focuser —")
        g.addWidget(self.l_focus_rapide, 0, 0, 1, 4)
        self.boutons_focus_rapide = []
        for col, (txt, pas) in enumerate((("−100", -100), ("−10", -10), ("+10", 10), ("+100", 100))):
            bt = QPushButton(txt)
            bt.clicked.connect(lambda _, d=pas: self._focus_relatif(d))
            g.addWidget(bt, 1, col)
            self.boutons_focus_rapide.append(bt)
        self.bt_af_rapide = QPushButton("Autofocus")
        self.bt_af_rapide.clicked.connect(self._autofocus)
        g.addWidget(self.bt_af_rapide, 2, 0, 1, 4)
        self.l_camera_rapide = QLabel("Caméra —")
        self.l_camera_rapide.setObjectName("discret")
        self.l_camera_rapide.setWordWrap(True)
        g.addWidget(self.l_camera_rapide, 3, 0, 1, 4)
        return b

    def _commander_monture(self, fn, *, cle_fusion=None, vider_file=False, rappel_ok=None, rappel_erreur=None):
        """Envoie une commande monture prioritaire via l'interrogateur sans bloquer le fil Qt."""
        if self.monture is None:
            return
        inter = getattr(self, "interrogateur", None)
        if inter is not None and inter.isRunning():
            inter.commander_monture(
                fn, cle_fusion=cle_fusion, vider_file=vider_file,
                rappel_ok=rappel_ok, rappel_erreur=rappel_erreur,
            )
            return
        try:
            res = fn(self.monture)
            if rappel_ok is not None:
                rappel_ok(res)
        except Exception as e:
            if rappel_erreur is not None:
                rappel_erreur(e)
            else:
                self.statusBar().showMessage(f"Monture : {e}", 5000)

    def _commander_focuser(self, fn, *, cle_fusion=None, vider_file=False, cible=None, rappel_ok=None, rappel_erreur=None):
        """Envoie une commande focuser prioritaire via l'interrogateur sans bloquer le fil Qt."""
        if self.focuser is None:
            return
        inter = getattr(self, "interrogateur", None)
        if inter is not None and inter.isRunning():
            inter.commander_focuser(
                fn, cle_fusion=cle_fusion, vider_file=vider_file, cible=cible,
                rappel_ok=rappel_ok, rappel_erreur=rappel_erreur,
            )
            return
        try:
            res = fn(self.focuser)
            if rappel_ok is not None:
                rappel_ok(res)
        except Exception as e:
            if rappel_erreur is not None:
                rappel_erreur(e)
            else:
                self.statusBar().showMessage(f"Focuser : {e}", 5000)

    def _position_focuser_cache(self) -> int | None:
        pos = self._etat_materiel.get("focuser_pos")
        if pos is not None:
            return int(pos)
        return None

    def _monture_en_mouvement_cache(self) -> bool:
        if self.interrogateur is not None and self.interrogateur.isRunning():
            return bool(self._etat_materiel.get("monture_en_mouvement", False))
        return bool(self.monture is not None and self.monture.en_mouvement())

    def _focus_relatif(self, pas: int):
        if self.focuser is None:
            return
        pos_cache = self._position_focuser_cache()
        if pos_cache is not None:
            cible = max(0, min(getattr(self.focuser, "position_max", 60000), pos_cache + int(pas)))
            self._etat_materiel["focuser_pos"] = cible
            self._commander_focuser(
                lambda foc, c=cible: foc.aller_a(c),
                cle_fusion="focus_aller",
                cible=cible,
                rappel_erreur=lambda e: QTimer.singleShot(
                    0, lambda err=e: self.statusBar().showMessage(f"Focuser : {err}", 5000)
                ),
            )
            return
        self._commander_focuser(
            lambda foc, dp=int(pas): foc.aller_a(int(foc.position()) + dp),
            cle_fusion="focus_aller",
            rappel_erreur=lambda e: QTimer.singleShot(
                0, lambda err=e: self.statusBar().showMessage(f"Focuser : {err}", 5000)
            ),
        )

    def _changer_mode(self, idx: int):
        """Planétaire ou ciel profond : profil de ce mode (le dernier utilisé, sinon celui du même télescope
        et de la même caméra), et les réglages que l'on avait laissés dans ce mode."""
        mode = "planetaire" if idx == 0 else "ciel_profond"
        actuel = self.profils[self.cb_profil.currentIndex()]
        if actuel.mode == mode:
            self._appliquer_profil(self.cb_profil.currentIndex())
            return
        memo = getattr(self, "_profil_par_mode", {}).get(mode)
        if memo is not None and memo < len(self.profils) and self.profils[memo].mode == mode:
            cible = memo
        else:
            candidats = [i for i, p in enumerate(self.profils) if p.mode == mode]
            if not candidats:
                self.statusBar().showMessage("Aucun profil pour ce mode : en créer un avec « Profils… »", 8000)
                (self.bt_mode_plan if actuel.mode == "planetaire" else self.bt_mode_cp).setChecked(True)
                return
            meme_materiel = [i for i in candidats if abs(self.profils[i].focale_mm - actuel.focale_mm) < 1
                             and abs(self.profils[i].pixel_um - actuel.pixel_um) < 0.01]
            cible = (meme_materiel or candidats)[0]
        self.cb_profil.setCurrentIndex(cible)

    def _appliquer_profil(self, idx: int):
        if idx < 0 or idx >= len(self.profils):
            return
        p = self.profils[idx]
        self.l_profil.setText(langue.tr_resume(p.resume()))
        if getattr(self, "journal", None) is not None:
            self._noter("profil", p.nom)
        (self.bt_mode_plan if p.mode == "planetaire" else self.bt_mode_cp).setChecked(True)
        self._profil_par_mode = getattr(self, "_profil_par_mode", {})
        self._profil_par_mode[p.mode] = idx
        self._evenement_plugins("profil", p.nom)
        ancien = getattr(self, "_mode_actuel", None)
        if ancien != p.mode:
            if ancien is not None:
                self._reglages_par_mode = getattr(self, "_reglages_par_mode", {})
                self._reglages_par_mode[ancien] = self._lire_reglages_mode()
            self._mode_actuel = p.mode
            self._poser_reglages_mode(p.mode)
            self._evenement_plugins("mode", p.mode)
        # L'astrométrie et le calcul du champ suivent le profil (pixel effectif = pixel × binning).
        if hasattr(self, "sp_focale"):
            self.sp_focale.setValue(int(round(p.focale_mm)))
            self.sp_pixel.setValue(p.pixel_um * p.binning)
        cam = getattr(self, "camera", None)
        if cam is not None and hasattr(cam, "definir_binning"):
            try:
                if cam.definir_binning(p.binning) != p.binning:
                    self.statusBar().showMessage(f"La caméra ne propose pas le binning {p.binning}", 8000)
            except Exception as e:
                self.statusBar().showMessage(f"Binning : {e}", 8000)
            px = getattr(cam, "taille_pixel_um", None)
            if px and abs(px - p.pixel_um) > 0.05 * p.pixel_um:
                self.statusBar().showMessage(f"Attention : la caméra annonce des pixels de {px:g} µm, le profil "
                                             f"« {p.nom} » en suppose {p.pixel_um:g} µm", 12000)
                if not getattr(self, "_profil_propose", False) and "Simul" not in type(cam).__name__:
                    self._profil_propose = True
                    if self._confirmer("Profil", f"La caméra connectée ({getattr(cam, 'nom', 'caméra')}, pixels de "
                                                 f"{px:g} µm) ne correspond pas au profil « {p.nom} ». "
                                                 f"Créer un profil pour elle ?"):
                        QTimer.singleShot(0, lambda: self._gerer_profils(depuis_camera=True))
                return
        if cam is not None and hasattr(cam, "echelle_arcsec_px") and "Simul" not in type(cam).__name__:
            cam.echelle_arcsec_px = p.echelle_arcsec_px
        r = REGLAGES_MODE[p.mode]
        self.statusBar().showMessage(f"{p.nom} — guidage : {r['guidage']} · empilement : {r['empilement']} · "
                                     f"mise au point : {r['mise_au_point']}", 8000)

    # ---------- Page : mise en station ----------

    def _tab_mise_en_station(self):
        w = QWidget()
        v = QVBoxLayout(w)
        aide = QLabel("Pointer une zone du ciel à 30–60° de hauteur, loin du méridien côté où l'AD peut tourner. "
                      "Graviton fait trois résolutions astrométriques en tournant l'axe AD, en déduit l'axe réel "
                      "de la monture et l'écart au pôle. Pas besoin de voir la Polaire.")
        aide.setWordWrap(True)
        aide.setObjectName("discret")
        v.addWidget(aide)
        b = QGroupBox("Mesure")
        g = QGridLayout(b)
        self.sp_mes_angle = QSpinBox(); self.sp_mes_angle.setRange(10, 60); self.sp_mes_angle.setValue(30)
        self.sp_mes_angle.setSuffix("° entre deux mesures")
        self.cb_mes_sens = QComboBox(); self.cb_mes_sens.addItems(["Vers l'ouest", "Vers l'est"])
        self.chk_mes_refraction = QCheckBox("Tenir compte de la réfraction (pôle visible)")
        self.chk_mes_refraction.setChecked(True)
        self.bt_mes = QPushButton("Mesurer l'erreur (3 points)")
        self.bt_mes.setObjectName("principal")
        self.bt_mes.clicked.connect(self._lancer_mise_en_station)
        self.bt_mes_suivi = QPushButton("Suivre le réglage en direct")
        self.bt_mes_suivi.setCheckable(True)
        self.bt_mes_suivi.setEnabled(False)
        self.bt_mes_suivi.toggled.connect(self._suivre_reglage)
        g.addWidget(QLabel("Rotation AD"), 0, 0); g.addWidget(self.sp_mes_angle, 0, 1); g.addWidget(self.cb_mes_sens, 0, 2)
        g.addWidget(self.chk_mes_refraction, 1, 0, 1, 3)
        g.addWidget(self.bt_mes, 2, 0, 1, 3)
        g.addWidget(self.bt_mes_suivi, 3, 0, 1, 3)
        v.addWidget(b)
        res = QGroupBox("Erreur de mise en station")
        gr = QGridLayout(res)
        self.l_mes_haut = QLabel("—"); self.l_mes_haut.setObjectName("position")
        self.l_mes_az = QLabel("—"); self.l_mes_az.setObjectName("position")
        self.l_mes_tot = QLabel("")
        self.l_mes_consigne = QLabel("")
        self.l_mes_consigne.setWordWrap(True)
        gr.addWidget(QLabel("Hauteur"), 0, 0); gr.addWidget(self.l_mes_haut, 0, 1)
        gr.addWidget(QLabel("Azimut"), 1, 0); gr.addWidget(self.l_mes_az, 1, 1)
        gr.addWidget(self.l_mes_tot, 2, 0, 1, 2)
        gr.addWidget(self.l_mes_consigne, 3, 0, 1, 2)
        v.addWidget(res)
        self.l_mes_etat = QLabel("")
        self.l_mes_etat.setObjectName("discret")
        self.l_mes_etat.setWordWrap(True)
        v.addWidget(self.l_mes_etat)
        v.addStretch(1)
        self._suivi_reglage = None
        return w

    def _resolution_ici(self, stop):
        """Une image résolue à la position actuelle : (ra, dec, instant UTC) en coordonnées de la date."""
        ra_m, dec_m = self.monture.position()
        cam = self.camera
        if isinstance(cam, CameraSimulee):
            # Simulation : champ d'étoiles autour de la position pointée, et grand champ pour résoudre.
            self.catalogue = generer_catalogue_local(ra_m, dec_m, rayon_deg=1.5, nb_etoiles=900, graine=7)
            cam.catalogue_etoiles = list(self.catalogue)
            ancien_ech, ancien_exp = cam.echelle_arcsec_px, cam.exposition_ms
            cam.echelle_arcsec_px = 3.0
            cam.regler(exposition_ms=140.0)
            try:
                t = datetime.datetime.now(datetime.timezone.utc)
                img = cam.image()
                r = resoudre_champ(img, ra_m, dec_m, self.catalogue, 3.0, fov_deg=1.5)
            finally:
                cam.echelle_arcsec_px = ancien_ech
                cam.regler(exposition_ms=ancien_exp)
        else:
            ech, fov = calculer_echantillonnage_et_fov(cam.largeur, cam.hauteur, self.sp_focale.value(),
                                                       self.sp_pixel.value())
            t = datetime.datetime.now(datetime.timezone.utc)
            img = capturer_pour_resolution(cam, 3) if fov < 0.8 else cam.image()
            r = resoudre_champ(img, ra_m, dec_m, None, ech, fov_deg=fov,
                               executable_astap=self.ed_astap.text().strip() or None)
        if not r.reussi:
            raise RuntimeError(f"résolution impossible : {r.erreur}")
        return r.ra_deg, r.dec_deg, t

    def _lancer_mise_en_station(self):
        if not self._moteurs_prets():
            return
        if not self.monture or not self.camera:
            return
        if self.tache:
            self.tache.stop.set()
            return
        self.bt_mes_suivi.setChecked(False)
        lat, lon = self.sp_lat.value(), self.sp_lon.value()
        pas = self.sp_mes_angle.value() * (1 if self.cb_mes_sens.currentIndex() == 0 else -1)
        ra0, dec0 = self.monture.position()
        if not isinstance(self.monture, MontureSimulee):
            for k in (1, 2):
                verdict, raison = verifier_pointage((ra0 + k * pas) % 360.0, dec0, lat, lon)
                if verdict == "refus":
                    QMessageBox.warning(self, "Mise en station", f"La rotation de {k * abs(pas)}° mènerait : {raison}. "
                                        "Change de sens ou de zone.")
                    return
        refraction = self.chk_mes_refraction.isChecked()
        self.flux.pause.set()

        def job(stop, emit):
            points = []
            for k in range(3):
                if stop.is_set():
                    return None
                if k > 0:
                    # GOTO en AD seulement : la monture tourne autour de son axe.
                    self.monture.aller_a((ra0 + k * pas) % 360.0, dec0)
                    while self.monture.en_mouvement():
                        if stop.wait(0.2):
                            return None
                    stop.wait(2.0)
                points.append(self._resolution_ici(stop))
                emit(f"Point {k + 1}/3 : AD {points[-1][0] / 15:.4f} h, Déc {points[-1][1]:+.3f}°")
            return mesurer_axe(points, lat, lon, refraction), points[-1]

        self._noter("mise en station", "mesure en trois points")
        self.bt_mes.setText("Arrêter")
        self.l_mes_etat.setText("Mesure en cours…")
        self.tache = TacheTravail(job)
        self.tache.progression.connect(self.l_mes_etat.setText)
        self.tache.fini.connect(self._fin_mise_en_station)
        self.tache.start()

    def _afficher_erreur_station(self, e):
        self.l_mes_haut.setText(f"{e.hauteur_arcmin:+.1f}′")
        self.l_mes_az.setText(f"{e.azimut_arcmin:+.1f}′")
        couleur = "#22c55e" if e.totale_arcmin < 2 else ("#ffb347" if e.totale_arcmin < 10 else "#ff7a6b")
        self.l_mes_tot.setText(f"<span style='color:{couleur}; font-weight:600'>Erreur totale "
                               f"{e.totale_arcmin:.1f}′</span>")
        self.l_mes_consigne.setText(e.consignes())

    def _fin_mise_en_station(self, res):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        self.bt_mes.setText("Mesurer l'erreur (3 points)")
        if isinstance(res, Exception):
            self.l_mes_etat.setText(f"Erreur : {res}")
            return
        if res is None:
            self.l_mes_etat.setText("Mesure arrêtée.")
            return
        e, dernier = res
        self._afficher_erreur_station(e)
        self._suivi_reglage = SuiviReglage(e, dernier, self.sp_lat.value(), self.sp_lon.value(),
                                           self.chk_mes_refraction.isChecked())
        self.bt_mes_suivi.setEnabled(True)
        self.l_mes_etat.setText(f"Axe mesuré (cône de {e.rayon_deg:.1f}°). Tourne les vis de hauteur et d'azimut "
                                "en suivant le réglage en direct.")
        self._noter("mise en station", f"hauteur {e.hauteur_arcmin:+.1f}′ azimut {e.azimut_arcmin:+.1f}′")

    def _suivre_reglage(self, actif: bool):
        if not actif:
            if self.tache:
                self.tache.stop.set()
            return
        if self._suivi_reglage is None or self.tache or not self.camera:
            self.bt_mes_suivi.setChecked(False)
            return
        self.flux.pause.set()

        def job(stop, emit):
            while not stop.is_set():
                try:
                    ra, dec, t = self._resolution_ici(stop)
                    emit(self._suivi_reglage.mettre_a_jour(ra, dec, t))
                except RuntimeError as err:
                    emit(str(err))
                stop.wait(1.0)
            return None

        def progression(p):
            if isinstance(p, str):
                self.l_mes_etat.setText(p)
            else:
                self._afficher_erreur_station(p)
                self.l_mes_etat.setText("Réglage suivi en direct : tourne une vis à la fois, par petites touches.")

        def fin(_):
            self.tache = None
            if self.flux:
                self.flux.pause.clear()
            self.bt_mes_suivi.setChecked(False)

        self.tache = TacheTravail(job)
        self.tache.progression.connect(progression)
        self.tache.fini.connect(fin)
        self.tache.start()

    # ---------- Page : ciel ce soir ----------

    def _tab_cibles(self):
        w = QWidget()
        v = QVBoxLayout(w)
        site = QGroupBox("Site d'observation (reste sur ce PC)")
        gs = QGridLayout(site)
        lat, lon = charger_site()
        self.sp_lat = QDoubleSpinBox(); self.sp_lat.setRange(-90, 90); self.sp_lat.setDecimals(3); self.sp_lat.setValue(lat)
        self.sp_lon = QDoubleSpinBox(); self.sp_lon.setRange(-180, 180); self.sp_lon.setDecimals(3); self.sp_lon.setValue(lon)
        self.sp_lat.setSuffix("°"); self.sp_lon.setSuffix("° E")
        bt_site = QPushButton("Enregistrer")
        bt_site.clicked.connect(lambda: (sauver_site(self.sp_lat.value(), self.sp_lon.value()), self._maj_cibles()))
        gs.addWidget(QLabel("Latitude"), 0, 0); gs.addWidget(self.sp_lat, 0, 1)
        gs.addWidget(QLabel("Longitude"), 0, 2); gs.addWidget(self.sp_lon, 0, 3)
        gs.addWidget(bt_site, 0, 4)
        v.addWidget(site)

        filtres = QHBoxLayout()
        self.ed_recherche = QLineEdit()
        self.ed_recherche.setPlaceholderText("M51, NGC 891, Saturne… ou 05h35m17 -05°23'")
        self.ed_recherche.textChanged.connect(lambda _: self._maj_cibles())
        self.ed_recherche.returnPressed.connect(self._choisir_cible_tableau)
        self.cb_type_cible = QComboBox()
        self.cb_type_cible.addItems(["Tout", "planète", "galaxie", "nébuleuse", "planétaire", "amas globulaire", "amas ouvert"])
        self.cb_type_cible.currentIndexChanged.connect(lambda _: self._maj_cibles())
        self.chk_visibles = QCheckBox("Au-dessus de 20°")
        self.chk_visibles.setChecked(True)
        self.chk_visibles.toggled.connect(lambda _: self._maj_cibles())
        filtres.addWidget(self.ed_recherche, 1)
        filtres.addWidget(self.cb_type_cible)
        filtres.addWidget(self.chk_visibles)
        v.addLayout(filtres)

        self.tb_cibles = QTableWidget(0, 7)
        self.tb_cibles.setHorizontalHeaderLabels(["Cible", "Type", "Mag", "Hauteur", "Méridien", "Cadrage", "Lune"])
        self.tb_cibles.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, 6):
            self.tb_cibles.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.tb_cibles.verticalHeader().setVisible(False)
        self.tb_cibles.setSelectionBehavior(QTableWidget.SelectRows)
        self.tb_cibles.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tb_cibles.setMinimumHeight(420)
        self.tb_cibles.cellDoubleClicked.connect(lambda *_: self._choisir_cible_tableau())
        v.addWidget(self.tb_cibles, 1)

        bts = QHBoxLayout()
        bt_choisir = QPushButton("Choisir")
        bt_choisir.clicked.connect(self._choisir_cible_tableau)
        self.bt_goto_tableau = QPushButton("GOTO puis résoudre et centrer")
        self.bt_goto_tableau.setObjectName("principal")
        self.bt_goto_tableau.clicked.connect(self._goto_tableau)
        bt_maj = QPushButton("Actualiser")
        bt_maj.clicked.connect(self._maj_cibles)
        bts.addWidget(bt_choisir); bts.addWidget(self.bt_goto_tableau, 1); bts.addWidget(bt_maj)
        v.addLayout(bts)
        nuit = QGroupBox("Nuit complète sur cette cible (ciel profond)")
        gn = QGridLayout(nuit)
        self.sp_nuit_pose = QDoubleSpinBox(); self.sp_nuit_pose.setRange(5, 600); self.sp_nuit_pose.setValue(120)
        self.sp_nuit_pose.setSuffix(" s")
        self.sp_nuit_nb = QSpinBox(); self.sp_nuit_nb.setRange(1, 999); self.sp_nuit_nb.setValue(60)
        self.sp_nuit_nb.setSuffix(" poses max")
        self.sp_nuit_dither = QSpinBox(); self.sp_nuit_dither.setRange(0, 20); self.sp_nuit_dither.setValue(3)
        self.sp_nuit_dither.setPrefix("dither toutes les "); self.sp_nuit_dither.setSuffix(" poses")
        self.sp_nuit_hfr = QSpinBox(); self.sp_nuit_hfr.setRange(0, 50); self.sp_nuit_hfr.setValue(15)
        self.sp_nuit_hfr.setPrefix("autofocus si HFR +"); self.sp_nuit_hfr.setSuffix(" %")
        self.chk_nuit_meridien = QCheckBox("Au méridien : retourner la monture si elle sait le faire, sinon s'arrêter")
        self.chk_nuit_meridien.setChecked(True)
        self.chk_nuit_meridien.setToolTip(
            "Une monture qui donne son côté du pilier (OnStep, :Gm#) est retournée 5 min après le méridien :\n"
            "GOTO de l'autre côté, calibration du guidage inversée, centrage, autofocus, puis la nuit continue.\n"
            "Sinon, arrêt 10 min après le méridien pour que le tube ne touche pas le trépied.")
        self.chk_nuit_parquer = QCheckBox("Parquer la monture à la fin (aube, cible trop basse)")
        self.chk_nuit_parquer.setChecked(True)
        self.modele_thermique = ModeleThermique.charger()
        self.chk_nuit_thermique = QCheckBox("Mise au point qui suit la température du capteur")
        self.chk_nuit_thermique.setChecked(True)
        self.chk_nuit_direct = QCheckBox("Empilement en direct (sans les poses nuageuses)")
        self.chk_nuit_direct.setChecked(True)
        self.chk_nuit_thermique.setToolTip("Appris à chaque autofocus réussi : " + self.modele_thermique.resume())
        self.bt_nuit = QPushButton("GOTO · autofocus · centrage · poses jusqu'à l'aube")
        self.bt_nuit.setObjectName("principal")
        self.bt_nuit.clicked.connect(self._lancer_nuit_cible)
        gn.addWidget(self.sp_nuit_pose, 0, 0); gn.addWidget(self.sp_nuit_nb, 0, 1)
        gn.addWidget(self.sp_nuit_dither, 1, 0); gn.addWidget(self.sp_nuit_hfr, 1, 1)
        gn.addWidget(self.chk_nuit_meridien, 2, 0, 1, 2)
        gn.addWidget(self.chk_nuit_parquer, 3, 0, 1, 2)
        gn.addWidget(self.chk_nuit_thermique, 4, 0, 1, 2)
        gn.addWidget(self.chk_nuit_direct, 5, 0, 1, 2)
        gn.addWidget(self.bt_nuit, 6, 0, 1, 2)
        self.liste_qualite = QListWidget()
        self.liste_qualite.setMaximumHeight(130)
        self.liste_qualite.setToolTip("Qualité de chaque pose : simple indication, la nuit continue. "
                                      "Les poses « nuages » ne vont pas dans l'empilement en direct.")
        gn.addWidget(QLabel("Qualité des poses"), 7, 0, 1, 2)
        gn.addWidget(self.liste_qualite, 8, 0, 1, 2)
        self._file_nuit_cibles = []
        self._file_active = False
        self.liste_file = QListWidget()
        self.liste_file.setMaximumHeight(100)
        self.liste_file.setToolTip("Les cibles s'enchaînent : quand l'une est finie, trop basse ou au méridien, "
                                   "Graviton passe à la suivante. L'aube arrête tout.")
        bt_ajout = QPushButton("Ajouter la cible choisie")
        bt_ajout.clicked.connect(self._ajouter_file)
        bt_retrait = QPushButton("Retirer")
        bt_retrait.clicked.connect(self._retirer_file)
        self.bt_lancer_file = QPushButton("Lancer la file")
        self.bt_lancer_file.setObjectName("principal")
        self.bt_lancer_file.clicked.connect(self._lancer_file)
        ligne_file = QHBoxLayout()
        ligne_file.addWidget(bt_ajout); ligne_file.addWidget(bt_retrait); ligne_file.addWidget(self.bt_lancer_file)
        gn.addWidget(QLabel("File de cibles de la nuit"), 9, 0, 1, 2)
        gn.addWidget(self.liste_file, 10, 0, 1, 2)
        gn.addLayout(ligne_file, 11, 0, 1, 2)
        self._file_nuit = []
        self._minuterie_nuit = QTimer(self)
        self._minuterie_nuit.timeout.connect(self._maj_suivi_nuit)
        self._minuterie_nuit.start(1000)
        v.addWidget(nuit)
        self._enchainement = []
        self.l_lune = QLabel("")
        self.l_lune.setObjectName("discret")
        v.addWidget(self.l_lune)
        self.l_cible_choisie = QLabel("Heures en temps universel. Double-clic : choisir la cible.")
        self.l_cible_choisie.setObjectName("discret")
        self.l_cible_choisie.setWordWrap(True)
        v.addWidget(self.l_cible_choisie)
        QTimer.singleShot(0, self._maj_cibles)
        return w

    def _lignes_cibles(self):
        lat, lon = self.sp_lat.value(), self.sp_lon.value()
        p = self.profils[self.cb_profil.currentIndex()] if hasattr(self, "cb_profil") else None
        champ = p.champ_deg if p else (0.18, 0.10)
        maintenant = datetime.datetime.now(datetime.timezone.utc)
        info_lune = lune(lat, lon, maintenant)
        self._info_lune = info_lune
        lignes = []
        for nom in ("Jupiter", "Saturne", "Mars", "Vénus", "Mercure", "Uranus", "Neptune", "Lune"):
            ra, dec = coordonnees_cible(nom, maintenant)
            h, _ = hauteur_azimut(ra, dec, lat, lon, maintenant)
            sep = "" if nom == "Lune" else f"{gene_lunaire(ra, dec, info_lune)[0]:.0f}°"
            lignes.append((nom, "planète", "", h, passage_meridien(ra, lon, maintenant), "", sep))
        for l in cibles_ce_soir(lat, lon, champ, maintenant):
            o = l["objet"]
            ra, dec = coordonnees_date(o.libelle, maintenant)
            sep, gene = gene_lunaire(ra, dec, info_lune)
            lignes.append((o.libelle, o.type, f"{o.mag:.1f}", l["hauteur"], l["meridien"], l["cadrage"],
                           f"{sep:.0f}°" + (f" · {gene}" if gene else "")))
        return lignes

    def _maj_cibles(self):
        if not hasattr(self, "tb_cibles"):
            return
        texte = self.ed_recherche.text().strip()
        coord = lire_coordonnees(texte)
        type_ = self.cb_type_cible.currentText()
        lignes = self._lignes_cibles()
        if coord is not None:
            lignes = [(texte, "coordonnées", "", float("nan"), None, "", "")]
        else:
            if texte:
                lignes = [l for l in lignes if texte.lower().replace(" ", "") in l[0].lower().replace(" ", "")]
            if type_ != "Tout":
                lignes = [l for l in lignes if l[1] == type_]
            if self.chk_visibles.isChecked() and not texte:
                lignes = [l for l in lignes if l[3] >= 20]
            lignes.sort(key=lambda l: -l[3])
        self.tb_cibles.setRowCount(len(lignes))
        il = getattr(self, "_info_lune", None)
        if il is not None:
            etat = "levée" if il["hauteur"] > 0 else "couchée"
            self.l_lune.setText(f"Lune : {100 * il['eclairee']:.0f} % éclairée, {etat} ({il['hauteur']:.0f}°)")
        for i, (nom, type_l, mag, h, mer, cadre, txt_lune) in enumerate(lignes):
            vals = [nom, type_l, mag, "" if h != h else f"{h:.0f}°", mer.strftime("%H:%M") if mer else "", cadre,
                    txt_lune]
            for j, val in enumerate(vals):
                it = QTableWidgetItem(langue.tr(val) if j in (1, 5) else val)
                it.setData(langue.ROLE_FR, val)        # le code relit le libellé français
                it.setToolTip(val)
                if j == 3 and h == h and h < 20:
                    it.setForeground(QColor("#5a606b"))
                if j == 5 and cadre == "mosaïque":
                    it.setForeground(QColor("#ff9f6b"))
                if j == 6 and "gênante" in txt_lune:
                    it.setForeground(QColor("#ff9f6b"))
                elif j == 6 and "proche" in txt_lune:
                    it.setForeground(QColor("#ffd166"))
                self.tb_cibles.setItem(i, j, it)

    def _choisir_cible_tableau(self) -> str:
        ligne = self.tb_cibles.currentRow()
        if ligne < 0 and self.tb_cibles.rowCount() > 0:
            ligne = 0
        if ligne < 0:
            return ""
        nom = (self.tb_cibles.item(ligne, 0).data(langue.ROLE_FR) or self.tb_cibles.item(ligne, 0).text())
        if self.cb_cible.findText(nom) < 0:
            self.cb_cible.addItem(nom)
        self.cb_cible.setCurrentText(nom)
        # Planète : profil planétaire ; objet du ciel profond : profil ciel profond.
        voulu = "planetaire" if (self.tb_cibles.item(ligne, 1).data(langue.ROLE_FR) or self.tb_cibles.item(ligne, 1).text()) == "planète" else "ciel_profond"
        if self.profils[self.cb_profil.currentIndex()].mode != voulu:
            self._changer_mode(0 if voulu == "planetaire" else 1)
        try:
            ra, dec = coordonnees_cible(nom)
            self.l_cible_choisie.setText(f"Cible : {nom} — AD {ra / 15:.4f} h, Déc {dec:+.3f}° (coordonnées de la date)")
        except KeyError:
            pass
        return nom

    def _condition_arret_nuit(self, nom: str, meridien: bool):
        """Raison d'arrêter avant la pose suivante : aube, cible trop basse, passage au méridien.
        Rien en simulation, où le vrai ciel du moment n'a pas de sens."""
        if isinstance(self.monture, MontureSimulee):
            return None
        lat, lon = self.sp_lat.value(), self.sp_lon.value()
        ra0, _ = coordonnees_cible(nom)
        ah0 = ((temps_sideral_local_deg(lon) - ra0 + 180.0) % 360.0) - 180.0

        def verifier():
            maintenant = datetime.datetime.now(datetime.timezone.utc)
            ra_s, dec_s = coordonnees_cible("Soleil", maintenant)
            if hauteur_azimut(ra_s, dec_s, lat, lon, maintenant)[0] > -12.0:
                return "aube (Soleil à moins de 12° sous l'horizon)"
            ra, dec = coordonnees_cible(nom, maintenant)
            if hauteur_azimut(ra, dec, lat, lon, maintenant)[0] < 20.0:
                return "cible sous 20° de hauteur"
            ah = ((temps_sideral_local_deg(lon, maintenant) - ra + 180.0) % 360.0) - 180.0
            # Partie à l'est du méridien : on s'arrête 10 min (2,5°) après le passage.
            if meridien and ah0 < 0 and ah > 2.5:
                return "passage au méridien (retournement manuel nécessaire sur l'EQ5)"
            return None
        return verifier

    def _lancer_nuit_cible(self, nom: str = None):
        """Enchaîne GOTO, centrage astrométrique, autofocus, puis les poses longues jusqu'à une condition
        d'arrêt. Chaque étape démarre à la fin de la précédente (fin de résolution, fin d'autofocus)."""
        if not self._moteurs_prets():
            return
        if not self.monture or not self.camera or self.tache:
            return
        if isinstance(nom, str) and nom:
            if self.cb_cible.findText(nom) < 0:
                self.cb_cible.addItem(nom)
            self.cb_cible.setCurrentText(nom)
        else:
            nom = self._choisir_cible_tableau()
        if not nom:
            return
        if self.profils[self.cb_profil.currentIndex()].mode != "ciel_profond":
            self._changer_mode(1)
        meridien = self.chk_nuit_meridien.isChecked()

        def poses():
            retour = None
            if meridien and not isinstance(self.monture, MontureSimulee):
                ra_n, dec_n = coordonnees_cible(nom)
                retour = Retournement(self.monture, ra_n, dec_n, self.sp_lon.value(), guideur=self.guideur,
                                      centrer=lambda: self._centrer_bloquant(ra_n, dec_n))
                if retour.disponible:
                    self._noter("nuit", f"retournement au méridien prévu (côté {retour.cote})")
                else:
                    self._noter("nuit", "la monture ne donne pas son côté : arrêt au méridien")
                    retour = None
            et = EtapeSequence(
                nom=nom.split(" · ")[0].replace(" ", ""), filtre=self.cb_filtre.currentText() or "L", mode="fits",
                nb_poses=self.sp_nuit_nb.value(), exposition_ms=self.sp_nuit_pose.value() * 1000.0,
                gain=self.gain.value(), autofocus_debut=False, dither_toutes=self.sp_nuit_dither.value(),
                refocus_si_hfr_pct=float(self.sp_nuit_hfr.value()), empiler_apres=True)
            self._demarrer_sequence([et], bouton=self.bt_nuit, label_arret="Arrêter la nuit",
                                    label_normal="GOTO · autofocus · centrage · poses jusqu'à l'aube",
                                    arret=self._condition_arret_nuit(nom, meridien and retour is None),
                                    retournement=retour)

        # Autofocus avant le centrage : en début de nuit, une mise au point loin du foyer ne laisserait
        # aucune étoile à la résolution astrométrique.
        self._enchainement = [self._resoudre_et_centrer, poses]
        self._noter("nuit", f"{nom} : GOTO, autofocus, centrage, poses")
        if not self._goto_cible():
            self._enchainement = []
            return
        essais = [0]

        def attendre():
            essais[0] += 1
            if self.monture and self.monture.en_mouvement() and essais[0] < 240:
                QTimer.singleShot(500, attendre)
            elif self.monture:
                self._autofocus()
        QTimer.singleShot(800, attendre)

    def _etape_suivante(self, reussi: bool, raison: str = ""):
        if not self._enchainement:
            return
        if not reussi:
            self._enchainement = []
            self._noter("nuit", f"interrompue : {raison}")
            self.statusBar().showMessage(f"Nuit interrompue : {raison}", 15000)
            return
        suite = self._enchainement.pop(0)
        QTimer.singleShot(500, suite)

    def _goto_tableau(self):
        if not self._moteurs_prets():
            return
        if not self._choisir_cible_tableau() or not self.monture:
            return
        if not self._goto_cible():
            return
        essais = [0]

        # Une fois la monture arrivée, l'astrométrie corrige l'erreur de pointage.
        def attendre():
            essais[0] += 1
            if self.monture and self.monture.en_mouvement() and essais[0] < 240:
                QTimer.singleShot(500, attendre)
            elif self.monture:
                self._resoudre_et_centrer()
        QTimer.singleShot(800, attendre)

    def _enrouler(self, w: QWidget) -> QScrollArea:
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sa.setWidget(w)
        return sa

    # ---------- Onglet 1 : Matériel & Mise au point ----------

    def _tab_materiel(self):
        cont = QWidget()
        v = QVBoxLayout(cont)

        b_co = QGroupBox("Connexion matériel")
        g = QGridLayout(b_co)
        self.mode = QComboBox()
        self.mode.addItems([
            "Simulation complète (Couleur + Planètes + Étoiles + EQ5)",
            "Simulation rapide (Mono)",
            "Graviton Focuser (USB) + Simulation caméra/monture",
            "Matériel réel complet (Focuser + Monture + ZWO)",
        ])
        ports = [p.device for p in serial.tools.list_ports.comports()] or ["aucun port"]
        self.port_foc = QComboBox()
        self.port_foc.addItems(ports)
        self.port_mnt = QComboBox()
        self.port_mnt.addItems(["Simulation EQ5"] + ports)
        self.port_roue = QComboBox()
        self.port_roue.addItems(["Simulation roue (5 pos.)", "Roue manuelle"] + ports)
        self.chk_couleur = QCheckBox("Caméra couleur (RGB / ADC)")
        self.chk_couleur.setChecked(True)
        self.cb_langue = QComboBox()
        self.cb_langue.addItems(["Français", "English"])
        self.cb_langue.currentIndexChanged.connect(self._changer_langue)
        self.cb_depart = QComboBox()
        self.cb_depart.addItems([
            "Position de départ : contrepoids en bas, tube vers le pôle",
            "Déjà pointée sur la cible choisie",
            "Ne rien changer (la monture garde sa position)",
        ])
        self.cb_depart.setToolTip("Où est la vraie monture au moment de la connexion. Le premier GOTO part de là ;\n"
                                  "la résolution astrométrique corrige ensuite l'écart.")
        self.dll = QLineEdit(trouver_sdk_zwo() or "ASICamera2.dll")
        self.dll.setToolTip("SDK des caméras ZWO, trouvé tout seul s'il est installé avec ASIStudio, SharpCap, FireCapture ou NINA")
        self.bouton_connexion = QPushButton("Connecter")
        self.bouton_connexion.setObjectName("principal")
        self.bouton_connexion.clicked.connect(self._connecter)
        g.addWidget(QLabel("Mode"), 0, 0); g.addWidget(self.mode, 0, 1)
        g.addWidget(QLabel("Port Focuser"), 1, 0); g.addWidget(self.port_foc, 1, 1)
        g.addWidget(QLabel("Port Monture"), 2, 0); g.addWidget(self.port_mnt, 2, 1)
        g.addWidget(QLabel("Roue à filtres"), 3, 0); g.addWidget(self.port_roue, 3, 1)
        g.addWidget(QLabel("Monture au départ"), 4, 0); g.addWidget(self.cb_depart, 4, 1)
        g.addWidget(QLabel("SDK ZWO"), 5, 0); g.addWidget(self.dll, 5, 1)
        g.addWidget(self.chk_couleur, 6, 0, 1, 2)
        g.addWidget(self.bouton_connexion, 7, 0, 1, 2)
        g.addWidget(QLabel("Langue / Language"), 8, 0); g.addWidget(self.cb_langue, 8, 1)
        v.addWidget(b_co)
        v.addWidget(self._groupe_alpaca())

        b_froid = QGroupBox("Refroidissement de la caméra (ASI Pro)")
        gf = QGridLayout(b_froid)
        self.sp_consigne = QSpinBox(); self.sp_consigne.setRange(-30, 20); self.sp_consigne.setValue(-10)
        self.sp_consigne.setSuffix(" °C")
        self.bt_refroidir = QPushButton("Refroidir")
        self.bt_refroidir.setToolTip("Descend par paliers de 2 °C par minute : la fenêtre du capteur ne s'embue pas")
        self.bt_refroidir.clicked.connect(self._refroidir)
        self.bt_rechauffer = QPushButton("Réchauffer puis arrêter")
        self.bt_rechauffer.setToolTip("Remonte doucement vers l'ambiante avant de couper : pas de choc thermique")
        self.bt_rechauffer.clicked.connect(self._rechauffer)
        self.chk_anti_buee = QCheckBox("Chauffage anti-buée")
        self.chk_anti_buee.setChecked(True)
        self.l_froid = QLabel("Caméra non refroidie ou non connectée.")
        self.l_froid.setWordWrap(True)
        gf.addWidget(QLabel("Consigne"), 0, 0); gf.addWidget(self.sp_consigne, 0, 1)
        gf.addWidget(self.bt_refroidir, 0, 2); gf.addWidget(self.bt_rechauffer, 0, 3)
        gf.addWidget(self.chk_anti_buee, 1, 0, 1, 2)
        gf.addWidget(self.l_froid, 2, 0, 1, 4)
        v.addWidget(b_froid)
        self.rampe = None
        self._minuterie_froid = QTimer(self)
        self._minuterie_froid.timeout.connect(self._tic_froid)
        self._minuterie_froid.start(5000)

        b_test = QGroupBox("Test des moteurs")
        gt = QGridLayout(b_test)
        l_test = QLabel("Chaque axe tourne un peu dans un sens puis revient (AD, puis DEC, puis focuser de 200 pas). "
                        "Pas de GOTO : rien ne peut taper. Regarde chaque moteur tourner ; "
                        "le STOP de la raquette arrête tout.")
        l_test.setWordWrap(True)
        l_test.setObjectName("discret")
        self.sp_test_amplitude = QDoubleSpinBox()
        self.sp_test_amplitude.setRange(0.5, 10.0)
        self.sp_test_amplitude.setValue(2.0)
        self.sp_test_amplitude.setSuffix(" ° par axe")
        self.bt_test_moteurs = QPushButton("Tester les moteurs")
        self.bt_test_moteurs.clicked.connect(self._tester_moteurs)
        self.l_test_moteurs = QLabel("")
        self.l_test_moteurs.setWordWrap(True)
        gt.addWidget(l_test, 0, 0, 1, 2)
        gt.addWidget(self.sp_test_amplitude, 1, 0)
        gt.addWidget(self.bt_test_moteurs, 1, 1)
        gt.addWidget(self.l_test_moteurs, 2, 0, 1, 2)
        v.addWidget(b_test)

        # Caméra en direct (synchronisée avec le mode Pose Longue)
        b_cam = QGroupBox("Réglages caméra en direct")
        gc = QGridLayout(b_cam)
        self.expo = QDoubleSpinBox()
        self.expo.setRange(0.05, 300000.0)
        self.expo.setValue(8.0)
        self.expo.setSuffix(" ms")
        self.gain = QSpinBox()
        self.gain.setRange(0, 600)
        self.gain.setValue(300)
        self.expo.valueChanged.connect(self._on_expo_ms_change)
        self.gain.valueChanged.connect(lambda val: self.camera and self.camera.regler(gain=val))
        self.l_nettete = QLabel("Netteté : —")
        gc.addWidget(QLabel("Exposition"), 0, 0); gc.addWidget(self.expo, 0, 1)
        gc.addWidget(QLabel("Gain"), 1, 0); gc.addWidget(self.gain, 1, 1)
        gc.addWidget(self.l_nettete, 2, 0, 1, 2)
        v.addWidget(b_cam)

        # Focuser
        b_foc = QGroupBox("Mise au point (Focuser)")
        vf = QVBoxLayout(b_foc)
        self.l_position = QLabel("—")
        self.l_position.setObjectName("position")
        self.l_etat = QLabel("")
        self.l_etat.setObjectName("discret")
        vf.addWidget(self.l_position)
        vf.addWidget(self.l_etat)
        rangee = QHBoxLayout()
        self.boutons_pas = []
        for texte, facteur in [("◀◀", -10), ("◀", -1), ("▶", 1), ("▶▶", 10)]:
            bt = QPushButton(texte)
            bt.clicked.connect(lambda _, f=facteur: self._pas(f))
            rangee.addWidget(bt)
            self.boutons_pas.append(bt)
        vf.addLayout(rangee)
        gf = QGridLayout()
        self.pas = QSpinBox()
        self.pas.setRange(1, 5000)
        self.pas.setValue(50)
        self.cible = QSpinBox()
        self.cible.setRange(0, 60000)
        self.bouton_aller = QPushButton("Aller")
        self.bouton_aller.clicked.connect(
            lambda: self._commander_focuser(
                lambda foc, c=self.cible.value(): foc.aller_a(c),
                cle_fusion="focus_aller",
                cible=self.cible.value(),
            )
        )
        self.bouton_stop = QPushButton("Stop")
        self.bouton_stop.setObjectName("danger")
        self.bouton_stop.clicked.connect(
            lambda: self._commander_focuser(lambda foc: foc.arreter(), vider_file=True)
        )
        gf.addWidget(QLabel("Pas"), 0, 0); gf.addWidget(self.pas, 0, 1)
        gf.addWidget(QLabel("Aller à"), 1, 0); gf.addWidget(self.cible, 1, 1); gf.addWidget(self.bouton_aller, 1, 2)
        gf.addWidget(self.bouton_stop, 2, 0, 1, 3)
        vf.addLayout(gf)
        v.addWidget(b_foc)

        # Autofocus
        b_af = QGroupBox("Autofocus planétaire automatique")
        gaf = QGridLayout(b_af)
        self.amplitude = QSpinBox(); self.amplitude.setRange(100, 15000); self.amplitude.setValue(1200)
        self.pas_af = QSpinBox(); self.pas_af.setRange(20, 2000); self.pas_af.setValue(150)
        self.images = QSpinBox(); self.images.setRange(3, 40); self.images.setValue(8)
        self.chk_suivi_af = QCheckBox("Maintenir la planète centrée pendant l'autofocus")
        self.chk_suivi_af.setChecked(True)
        self.chk_af_terrestre = QCheckBox("Cible terrestre de jour (netteté sur toute l'image)")
        self.chk_af_terrestre.setToolTip("Branches, clocher, antenne, paysage : l'autofocus mesure la netteté sur "
                                         "toute l'image (Tenengrad) au lieu de chercher une planète sur fond noir.")
        self.chk_af_sombre = QCheckBox("Afficher l'image en négatif")
        self.chk_af_sombre.setToolTip("Cible sombre sur fond clair : l'image est affichée en négatif. "
                                      "Les fichiers enregistrés restent bruts.")
        self.chk_af_sombre.toggled.connect(self._basculer_inversion)
        self.bouton_af = QPushButton("Lancer l'autofocus")
        self.bouton_af.setObjectName("principal")
        self.bouton_af.clicked.connect(self._autofocus)
        self.progres = QProgressBar()
        self.l_af = QLabel("")
        self.l_af.setObjectName("discret")
        self.l_af.setWordWrap(True)
        gaf.addWidget(QLabel("Amplitude ±"), 0, 0); gaf.addWidget(self.amplitude, 0, 1)
        gaf.addWidget(QLabel("Pas"), 1, 0); gaf.addWidget(self.pas_af, 1, 1)
        gaf.addWidget(QLabel("Images / pt"), 2, 0); gaf.addWidget(self.images, 2, 1)
        gaf.addWidget(self.chk_suivi_af, 3, 0, 1, 2)
        gaf.addWidget(self.chk_af_terrestre, 4, 0, 1, 2)
        gaf.addWidget(self.chk_af_sombre, 5, 0, 1, 2)
        gaf.addWidget(self.bouton_af, 6, 0, 1, 2)
        gaf.addWidget(self.progres, 7, 0, 1, 2)
        gaf.addWidget(self.l_af, 8, 0, 1, 2)
        v.addWidget(b_af)
        v.addStretch(1)
        return cont

    # ---------- Onglet 2 : Suivi EQ5, 2e caméra & Astrométrie ----------

    def _tab_suivi(self):
        cont = QWidget()
        v = QVBoxLayout(cont)

        # Autoguidage / Suivi EQ5
        b_gui = QGroupBox("Suivi / Autoguidage EQ5")
        gg = QGridLayout(b_gui)
        self.cb_mode_suivi = QComboBox()
        self.cb_mode_suivi.addItems([
            "Caméra principale (disque planétaire ou étoiles)",
            "Caméra de guidage / OAG (poses longues)",
            "Suivi prédictif 1 caméra (loi apprise + poses)",
        ])
        self.cb_mode_suivi.currentIndexChanged.connect(self._changer_source_suivi)
        self.l_info_cam_suivi = QLabel(
            "1 cam : guidage direct sur la planète OU apprentissage de la loi de dérive + harmonique vis EQ5.\n"
            "2e caméra chercheur : guidage continu étoile pendant pose longue + Plate Solve grand champ."
        )
        self.l_info_cam_suivi.setObjectName("discret")
        self.l_info_cam_suivi.setWordWrap(True)

        self.sp_agressivite = QSpinBox()
        self.sp_agressivite.setRange(20, 140)
        self.sp_agressivite.setValue(75)
        self.sp_agressivite.setSuffix(" %")
        self.sp_agressivite.valueChanged.connect(lambda val: setattr(self.guideur, "gain_p", val / 100.0))

        self.cb_duree_derive = QComboBox()
        self.cb_duree_derive.addItems(["10 s (test rapide)", "20 s (recommandé simu)", "30 s (linéaire robuste)",
                                       "60 s (avec harmonique EQ5)", "120 s (loi fine vis sans fin)",
                                       "10 min (1 tour de vis EQ5)", "20 min (2 tours, recommandé ciel)"])
        self.cb_duree_derive.setCurrentIndex(1)
        self.chk_neuronal = QCheckBox("Réseau neuronal PEC + Fourier (vis sans fin EQ5)")
        self.chk_neuronal.setChecked(True)

        self.bt_cal_guide = QPushButton("Calibrer axes")
        self.bt_cal_guide.clicked.connect(self._calibrer_guideur)
        self.bt_apprendre_derive = QPushButton("Apprendre loi de suivi")
        self.bt_apprendre_derive.clicked.connect(self._apprendre_derive)
        self.bt_suivi_actif = QPushButton("Activer le suivi")
        self.bt_suivi_actif.setCheckable(True)
        self.bt_suivi_actif.setObjectName("principal")
        self.bt_suivi_actif.toggled.connect(self._basculer_guidage)
        self.bt_reset_ref = QPushButton("Nouvelle réf.")
        self.bt_reset_ref.clicked.connect(self._reinit_ref_guidage)
        self.bt_sauver_pec = QPushButton("Sauver loi PEC")
        self.bt_sauver_pec.clicked.connect(self._sauver_loi_pec)
        self.bt_charger_pec = QPushButton("Charger loi PEC")
        self.bt_charger_pec.clicked.connect(self._charger_loi_pec)
        self.bt_resync_pec = QPushButton("Recaler la phase (4 min)")
        self.bt_resync_pec.clicked.connect(self._resync_phase_pec)
        self.l_guide = QLabel("Suivi inactif — clique « Activer le suivi » pour verrouiller la cible")
        self.l_guide.setObjectName("discret")
        self.l_guide.setWordWrap(True)

        gg.addWidget(QLabel("Source guidage"), 0, 0); gg.addWidget(self.cb_mode_suivi, 0, 1, 1, 2)
        gg.addWidget(self.l_info_cam_suivi, 1, 0, 1, 3)
        gg.addWidget(QLabel("Agressivité"), 2, 0); gg.addWidget(self.sp_agressivite, 2, 1); gg.addWidget(self.bt_reset_ref, 2, 2)
        gg.addWidget(QLabel("Durée d'apprentissage"), 3, 0); gg.addWidget(self.cb_duree_derive, 3, 1, 1, 2)
        gg.addWidget(self.chk_neuronal, 4, 0, 1, 3)
        gg.addWidget(self.bt_cal_guide, 5, 0); gg.addWidget(self.bt_apprendre_derive, 5, 1); gg.addWidget(self.bt_suivi_actif, 5, 2)
        gg.addWidget(self.bt_sauver_pec, 6, 0); gg.addWidget(self.bt_charger_pec, 6, 1); gg.addWidget(self.bt_resync_pec, 6, 2)
        gg.addWidget(self.l_guide, 7, 0, 1, 3)
        v.addWidget(b_gui)

        # Cible & Résolveur astrométrique (Plate Solver)
        b_ast = QGroupBox("Cible && résolveur astrométrique")
        ga = QGridLayout(b_ast)
        self.cb_cible = QComboBox()
        self.cb_cible.addItems(toutes_cibles())
        self.cb_cible.currentTextChanged.connect(lambda nom: self._evenement_plugins("cible", nom))
        self.cb_cible.currentTextChanged.connect(self._maj_coord_cible)
        self.l_coord_cible = QLabel("")
        self.l_coord_cible.setObjectName("discret")
        self.l_coord_monture = QLabel("Monture : —")
        self.l_coord_monture.setObjectName("discret")

        self.sp_focale = QSpinBox()
        self.sp_focale.setRange(50, 10000)
        self.sp_focale.setValue(1800)
        self.sp_focale.setSuffix(" mm")
        self.sp_pixel = QDoubleSpinBox()
        self.sp_pixel.setRange(1.0, 15.0)
        self.sp_pixel.setValue(2.9)
        self.sp_pixel.setSuffix(" µm")
        self.sp_focale.valueChanged.connect(self._maj_fov_calcule)
        self.sp_pixel.valueChanged.connect(self._maj_fov_calcule)
        self.l_fov = QLabel("")
        self.l_fov.setObjectName("discret")

        self.ed_astap = QLineEdit()
        self.ed_astap.setPlaceholderText("Chemin astap_cli.exe / astap.exe (auto si PATH)")
        self.bt_astap = QPushButton("Tester")
        self.bt_astap.clicked.connect(self._choisir_ou_tester_astap)
        self.l_astap = QLabel("")
        self.l_astap.setObjectName("discret")
        self.l_astap.setWordWrap(True)

        self.bt_goto_cible = QPushButton("Aller (GoTo)")
        self.bt_goto_cible.clicked.connect(self._goto_cible)
        self.bt_dec_test = QPushButton("Simuler décalage")
        self.bt_dec_test.clicked.connect(self._decaler_simu)
        self.bt_resoudre = QPushButton("Résoudre && Centrer (Plate Solve)")
        self.bt_resoudre.clicked.connect(self._resoudre_et_centrer)
        self.bt_spirale = QPushButton("Spirale + Centrer + Sync (sans démonter)")
        self.bt_spirale.setObjectName("principal")
        self.bt_spirale.clicked.connect(self._spirale_centrer)
        self.bt_recentrer_disque = QPushButton("Recentrer disque direct")
        self.bt_recentrer_disque.clicked.connect(self._recentrer_disque_seul)
        self.l_solve = QLabel("Prêt")
        self.l_solve.setObjectName("discret")
        self.l_solve.setWordWrap(True)

        ga.addWidget(QLabel("Cible"), 0, 0); ga.addWidget(self.cb_cible, 0, 1, 1, 2)
        ga.addWidget(self.l_coord_cible, 1, 0, 1, 3)
        ga.addWidget(self.l_coord_monture, 2, 0, 1, 3)
        ga.addWidget(QLabel("Focale"), 3, 0); ga.addWidget(self.sp_focale, 3, 1); ga.addWidget(self.sp_pixel, 3, 2)
        ga.addWidget(self.l_fov, 4, 0, 1, 3)
        ga.addWidget(QLabel("ASTAP"), 5, 0); ga.addWidget(self.ed_astap, 5, 1); ga.addWidget(self.bt_astap, 5, 2)
        ga.addWidget(self.l_astap, 6, 0, 1, 3)
        ga.addWidget(self.bt_goto_cible, 7, 0); ga.addWidget(self.bt_dec_test, 7, 1); ga.addWidget(self.bt_recentrer_disque, 7, 2)
        ga.addWidget(self.bt_spirale, 8, 0, 1, 3)
        ga.addWidget(self.bt_resoudre, 9, 0, 1, 3)
        ga.addWidget(self.l_solve, 10, 0, 1, 3)
        v.addWidget(b_ast)

        # Raquette EQ5
        b_raq = QGroupBox("Raquette manuelle EQ5")
        gr = QGridLayout(b_raq)
        self.cb_suivi = QComboBox()
        self.cb_suivi.addItems(["Sidéral", "Lunaire", "Arrêt"])
        self.cb_suivi.currentIndexChanged.connect(self._changer_suivi)
        self.cb_vitesse_m = QComboBox()
        self.vitesses_m = [1.0, 16.0, 64.0, 360.0]
        self.cb_vitesse_m.addItems(["1x", "16x", "64x", "360x"])
        self.cb_vitesse_m.setCurrentIndex(1)
        # Vitesse max de la monture (firmware 0.3.5+, :XV#) : réglable pour les essais, partagée avec la raquette.
        self.l_vmax_m = QLabel("Vitesse max")
        self.sp_vmax_m = QSpinBox()
        self.sp_vmax_m.setRange(1, 360)
        self.sp_vmax_m.setSingleStep(16)
        self.sp_vmax_m.setSuffix("×")
        self.sp_vmax_m.setKeyboardTracking(False)
        self.sp_vmax_m.setToolTip(
            "Vitesse max de la monture (GOTO, parc et vitesse « rapide »), en × sidéral.\n"
            "Réglage d'essai : la carte revient à sa valeur par défaut à chaque redémarrage.\n"
            "Au-delà de ce que le moteur supporte, il perd des pas (claque, siffle ou cale).")
        self.sp_vmax_m.valueChanged.connect(self._regler_vitesse_max)
        self.l_vmax_m.hide(); self.sp_vmax_m.hide()
        self.bt_n = QPushButton("N")
        self.bt_s = QPushButton("S")
        self.bt_e = QPushButton("E")
        self.bt_w = QPushButton("O")
        for bt, dr, dd in [(self.bt_n, 0, 1), (self.bt_s, 0, -1), (self.bt_e, -1, 0), (self.bt_w, 1, 0)]:
            bt.pressed.connect(lambda r=dr, d=dd: self._raquette(r, d))
            bt.released.connect(self._arreter_raquette)
        self.bt_stop_m = QPushButton("STOP")
        self.bt_stop_m.setObjectName("danger")
        self.bt_stop_m.clicked.connect(self._arreter_raquette)
        gr.addWidget(QLabel("Suivi"), 0, 0); gr.addWidget(self.cb_suivi, 0, 1)
        gr.addWidget(QLabel("Vitesse"), 0, 2); gr.addWidget(self.cb_vitesse_m, 0, 3)
        gr.addWidget(self.bt_n, 1, 1)
        gr.addWidget(self.bt_e, 2, 0); gr.addWidget(self.bt_stop_m, 2, 1); gr.addWidget(self.bt_w, 2, 2)
        gr.addWidget(self.bt_s, 3, 1)
        gr.addWidget(self.l_vmax_m, 4, 0); gr.addWidget(self.sp_vmax_m, 4, 1, 1, 3)
        v.addWidget(b_raq)
        v.addStretch(1)
        self._maj_coord_cible(self.cb_cible.currentText())
        return cont

    # ---------- Onglet 3 : Filtres personnalisables (CH4...) ----------

    def _tab_filtres(self):
        cont = QWidget()
        v = QVBoxLayout(cont)

        b_fil = QGroupBox("Filtres && compensation automatique de mise au point")
        gf = QGridLayout(b_fil)
        self.l_filtre_aide = QLabel(
            "Chaque filtre décale légèrement le point focal (verre + longueur d'onde).\n"
            "1) Fais l'autofocus sur ton filtre principal (ex. UV/IR-Cut) -> « Définir = 0 pas ».\n"
            "2) Passe au filtre suivant (IR685 / CH4), refais AF -> « Mémoriser écart »."
        )
        self.l_filtre_aide.setObjectName("discret")
        self.l_filtre_aide.setWordWrap(True)

        self.cb_filtre = QComboBox()
        self.cb_filtre.currentTextChanged.connect(self._on_select_filtre)
        self.sp_offset_filtre = QSpinBox()
        self.sp_offset_filtre.setRange(-10000, 10000)
        self.sp_offset_filtre.setSuffix(" pas focuser")
        self.chk_adapter_filtre = QCheckBox("Adapter aussi expo/gain conseillés du filtre")
        self.chk_adapter_filtre.setChecked(True)
        self.bt_changer_filtre = QPushButton("Appliquer filtre")
        self.bt_changer_filtre.setObjectName("principal")
        self.bt_changer_filtre.clicked.connect(lambda: self._appliquer_filtre())
        self.bt_ref_filtre = QPushButton("Définir = Réf (0 pas)")
        self.bt_ref_filtre.clicked.connect(self._definir_ref_filtre)
        self.bt_mem_filtre = QPushButton("Mémoriser écart AF")
        self.bt_mem_filtre.clicked.connect(self._memoriser_filtre)
        self.bt_origine_roue = QPushButton("Origine roue (Hall)")
        self.bt_origine_roue.clicked.connect(self._origine_roue)

        hb_roue = QHBoxLayout()
        self.boutons_roue = []
        for slot, nom_slot in enumerate(POSITIONS_ROUE_GRAVITON, start=1):
            bt = QPushButton(f"{slot}: {nom_slot}")
            bt.setCheckable(True)
            bt.clicked.connect(lambda _=False, n=nom_slot: self._appliquer_filtre(n))
            hb_roue.addWidget(bt)
            self.boutons_roue.append(bt)

        self.ed_nouveau_filtre = QLineEdit()
        self.ed_nouveau_filtre.setPlaceholderText("ex: CH4, IR742, UV, Ha…")
        self.sp_nouvel_offset = QSpinBox()
        self.sp_nouvel_offset.setRange(-10000, 10000)
        self.sp_nouvel_offset.setSuffix(" pas")
        self.bt_add_filtre = QPushButton("+ Ajouter")
        self.bt_add_filtre.clicked.connect(self._ajouter_filtre_perso)
        self.bt_suppr_filtre = QPushButton("Supprimer filtre")
        self.bt_suppr_filtre.setObjectName("danger")
        self.bt_suppr_filtre.clicked.connect(self._supprimer_filtre_perso)
        self.l_filtre_info = QLabel("Filtres et décalages sauvegardés automatiquement.")
        self.l_filtre_info.setObjectName("discret")
        self.l_filtre_info.setWordWrap(True)

        gf.addWidget(self.l_filtre_aide, 0, 0, 1, 3)
        gf.addLayout(hb_roue, 1, 0, 1, 3)
        gf.addWidget(QLabel("Filtre actif"), 2, 0); gf.addWidget(self.cb_filtre, 2, 1); gf.addWidget(self.sp_offset_filtre, 2, 2)
        gf.addWidget(self.chk_adapter_filtre, 3, 0, 1, 2); gf.addWidget(self.bt_origine_roue, 3, 2)
        gf.addWidget(self.bt_changer_filtre, 4, 0); gf.addWidget(self.bt_ref_filtre, 4, 1); gf.addWidget(self.bt_mem_filtre, 4, 2)
        gf.addWidget(QLabel("Nouveau filtre"), 5, 0); gf.addWidget(self.ed_nouveau_filtre, 5, 1); gf.addWidget(self.sp_nouvel_offset, 5, 2)
        gf.addWidget(self.bt_add_filtre, 6, 0, 1, 2); gf.addWidget(self.bt_suppr_filtre, 6, 2)
        gf.addWidget(self.l_filtre_info, 7, 0, 1, 3)
        v.addWidget(b_fil)
        v.addStretch(1)
        return cont

    # ---------- Onglet 4 : Assistant réglage ADC ----------

    def _tab_adc(self):
        cont = QWidget()
        v = QVBoxLayout(cont)
        b_adc = QGroupBox("Assistant réglage ADC (dispersion chromatique)")
        va = QVBoxLayout(b_adc)
        self.chk_adc = QCheckBox("Activer la mesure ADC en direct")
        self.chk_adc.toggled.connect(self._basculer_adc)
        self.widget_adc = CibleADC()
        h_sim = QHBoxLayout()
        h_sim.addWidget(QLabel("Simu dispersion :"))
        self.sl_adc_sim = QSlider(Qt.Horizontal)
        self.sl_adc_sim.setRange(-30, 30)
        self.sl_adc_sim.setValue(0)
        self.sl_adc_sim.valueChanged.connect(self._regler_sim_adc)
        h_sim.addWidget(self.sl_adc_sim)
        va.addWidget(self.chk_adc)
        va.addWidget(self.widget_adc)
        va.addLayout(h_sim)
        v.addWidget(b_adc)
        v.addStretch(1)
        return cont

    # ---------- Onglet 7 : Mosaïque lunaire / planétaire automatique ----------

    def _tab_mosaique(self):
        cont = QWidget()
        v = QVBoxLayout(cont)
        b_mos = QGroupBox("Mosaïque automatique (Lune / grand champ planétaire)")
        gm = QGridLayout(b_mos)

        self.sp_mos_cols = QSpinBox(); self.sp_mos_cols.setRange(1, 6); self.sp_mos_cols.setValue(2)
        self.sp_mos_lignes = QSpinBox(); self.sp_mos_lignes.setRange(1, 6); self.sp_mos_lignes.setValue(2)
        self.sp_mos_recouvr = QSpinBox(); self.sp_mos_recouvr.setRange(10, 60); self.sp_mos_recouvr.setValue(30); self.sp_mos_recouvr.setSuffix(" %")
        self.sp_mos_frames = QSpinBox(); self.sp_mos_frames.setRange(5, 5000); self.sp_mos_frames.setValue(20)
        self.sp_mos_garder = QSpinBox(); self.sp_mos_garder.setRange(10, 100); self.sp_mos_garder.setValue(50); self.sp_mos_garder.setSuffix(" %")
        self.chk_mos_af = QCheckBox("Autofocus sur la tuile 1")
        self.chk_mos_af.setChecked(False)

        self.bt_previs_mos = QPushButton("Calculer emprise")
        self.bt_previs_mos.clicked.connect(self._previs_mosaique)
        self.bt_mosaique = QPushButton("Lancer mosaïque automatique (.SER + Multi-AP + Assemblage)")
        self.bt_mosaique.setObjectName("principal")
        self.bt_mosaique.clicked.connect(self._lancer_mosaique)
        self.prog_mos = QProgressBar()
        self.l_mos = QLabel("Idéal sur la Lune : pointe les tuiles en serpentin, empile puis fusionne sans raccord.")
        self.l_mos.setObjectName("discret")
        self.l_mos.setWordWrap(True)

        gm.addWidget(QLabel("Colonnes"), 0, 0); gm.addWidget(self.sp_mos_cols, 0, 1)
        gm.addWidget(QLabel("Lignes"), 0, 2); gm.addWidget(self.sp_mos_lignes, 0, 3)
        gm.addWidget(QLabel("Recouvrement"), 1, 0); gm.addWidget(self.sp_mos_recouvr, 1, 1)
        gm.addWidget(QLabel("Img / tuile"), 1, 2); gm.addWidget(self.sp_mos_frames, 1, 3)
        gm.addWidget(QLabel("À garder"), 2, 0); gm.addWidget(self.sp_mos_garder, 2, 1)
        gm.addWidget(self.chk_mos_af, 2, 2, 1, 2)
        gm.addWidget(self.bt_previs_mos, 3, 0, 1, 4)
        gm.addWidget(self.bt_mosaique, 4, 0, 1, 4)
        gm.addWidget(self.prog_mos, 5, 0, 1, 4)
        gm.addWidget(self.l_mos, 6, 0, 1, 4)
        v.addWidget(b_mos)
        v.addStretch(1)
        return cont

    # ---------- Onglet 4 : Capture (Rapide SER vs Mode exprès Pose Longue FITS) ----------

    def _tab_capture(self):
        cont = QWidget()
        v = QVBoxLayout(cont)

        b_cap = QGroupBox("Mode d'acquisition (Planétaire rapide vs Pose longue)")
        vc = QVBoxLayout(b_cap)

        hm = QHBoxLayout()
        self.rb_rapide = QRadioButton("Rapide Lucky Imaging (.SER, ms)")
        self.rb_longue = QRadioButton("Mode exprès Pose Longue (.FITS, s)")
        self.rb_rapide.setChecked(True)
        self._grp_cap = QButtonGroup(b_cap)
        self._grp_cap.addButton(self.rb_rapide, 0)
        self._grp_cap.addButton(self.rb_longue, 1)
        self.rb_rapide.toggled.connect(self._basculer_mode_capture)
        hm.addWidget(self.rb_rapide)
        hm.addWidget(self.rb_longue)
        vc.addLayout(hm)

        # Sous-panneau Rapide SER
        self.pan_rapide = QWidget()
        gr = QGridLayout(self.pan_rapide)
        gr.setContentsMargins(0, 6, 0, 0)
        self.sp_ser_frames = QSpinBox(); self.sp_ser_frames.setRange(10, 50000); self.sp_ser_frames.setValue(150)
        self.roi_capture = (256, 256)
        self.chk_roi = QCheckBox(""); self.chk_roi.setChecked(True)
        self._maj_libelle_roi()
        self.bt_ser = QPushButton("Enregistrer .SER maintenant")
        self.bt_ser.setObjectName("principal")
        self.bt_ser.clicked.connect(self._capturer_ser)
        gr.addWidget(QLabel("Nb images SER"), 0, 0); gr.addWidget(self.sp_ser_frames, 0, 1)
        gr.addWidget(self.chk_roi, 1, 0, 1, 2)
        gr.addWidget(self.bt_ser, 2, 0, 1, 2)
        vc.addWidget(self.pan_rapide)

        # Sous-panneau Pose Longue exprès
        self.pan_longue = QWidget()
        gl = QGridLayout(self.pan_longue)
        gl.setContentsMargins(0, 6, 0, 0)
        self.sp_pose_s = QDoubleSpinBox()
        self.sp_pose_s.setRange(0.5, 300.0)
        self.sp_pose_s.setValue(60.0)
        self.sp_pose_s.setSuffix(" s")
        self.sp_pose_s.valueChanged.connect(self._on_expo_s_change)
        hp = QHBoxLayout()
        for sec in (5, 15, 30, 60, 120):
            b = QPushButton(f"{sec}s")
            b.clicked.connect(lambda _, s=sec: self.sp_pose_s.setValue(float(s)))
            hp.addWidget(b)
        self.sp_nb_longues = QSpinBox(); self.sp_nb_longues.setRange(1, 500); self.sp_nb_longues.setValue(6)
        self.sp_refocus_long = QSpinBox(); self.sp_refocus_long.setRange(0, 50); self.sp_refocus_long.setValue(2)
        self.sp_dither_long = QSpinBox(); self.sp_dither_long.setRange(0, 50); self.sp_dither_long.setValue(2)
        self.chk_fractionner_long = QCheckBox("Auto-fractionner en tranches guidées de 10 s (1 cam)")
        self.chk_fractionner_long.setChecked(True)
        self.chk_stack_long = QCheckBox("Empiler Sigma-Clipping à la fin")
        self.chk_stack_long.setChecked(True)
        self.bt_lancer_longues = QPushButton("Lancer capture Pose Longue (.FITS)")
        self.bt_lancer_longues.setObjectName("principal")
        self.bt_lancer_longues.clicked.connect(self._capturer_poses_longues)

        gl.addWidget(QLabel("Temps de pose"), 0, 0); gl.addWidget(self.sp_pose_s, 0, 1)
        gl.addLayout(hp, 1, 0, 1, 2)
        gl.addWidget(QLabel("Nombre de poses"), 2, 0); gl.addWidget(self.sp_nb_longues, 2, 1)
        gl.addWidget(QLabel("Refocus auto /N poses"), 3, 0); gl.addWidget(self.sp_refocus_long, 3, 1)
        gl.addWidget(QLabel("Dithering /N poses"), 4, 0); gl.addWidget(self.sp_dither_long, 4, 1)
        gl.addWidget(self.chk_fractionner_long, 5, 0, 1, 2)
        gl.addWidget(self.chk_stack_long, 6, 0, 1, 2)
        gl.addWidget(self.bt_lancer_longues, 7, 0, 1, 2)
        self.pan_longue.setVisible(False)
        vc.addWidget(self.pan_longue)

        self.prog_cap = QProgressBar()
        self.l_cap_etat = QLabel("Prêt")
        self.l_cap_etat.setObjectName("discret")
        self.l_cap_etat.setWordWrap(True)
        vc.addWidget(self.prog_cap)
        vc.addWidget(self.l_cap_etat)
        v.addWidget(b_cap)
        v.addStretch(1)
        return cont

    # ---------- Onglet 5 : Séquenceur multi-filtres (CH4, LRGB, poses longues...) ----------

    def _tab_sequences(self):
        cont = QWidget()
        v = QVBoxLayout(cont)

        b_seq = QGroupBox("Séquenceur multi-filtres && poses longues")
        vs = QVBoxLayout(b_seq)
        self.tab_seq = QTableWidget(0, 5)
        self.tab_seq.setHorizontalHeaderLabels(["Filtre", "Mode", "Poses", "Durée", "Refocus/N"])
        self.tab_seq.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tab_seq.setSelectionBehavior(QTableWidget.SelectRows)
        self.tab_seq.setMinimumHeight(180)
        vs.addWidget(self.tab_seq)

        g_add = QGridLayout()
        self.seq_filtre = QComboBox()
        self.seq_mode = QComboBox()
        self.seq_mode.addItems(["ser (ms)", "fits (pose longue s)"])
        self.seq_mode.currentIndexChanged.connect(self._on_seq_mode_change)
        self.seq_poses = QSpinBox(); self.seq_poses.setRange(1, 5000); self.seq_poses.setValue(60)
        self.seq_expo = QDoubleSpinBox(); self.seq_expo.setRange(0.1, 2000.0); self.seq_expo.setValue(8.0); self.seq_expo.setSuffix(" ms")
        self.seq_gain = QSpinBox(); self.seq_gain.setRange(0, 600); self.seq_gain.setValue(280)
        self.seq_refocus = QSpinBox(); self.seq_refocus.setRange(0, 100); self.seq_refocus.setValue(0)
        self.seq_dither = QSpinBox(); self.seq_dither.setRange(0, 50); self.seq_dither.setValue(0)

        g_add.addWidget(QLabel("Filtre"), 0, 0); g_add.addWidget(self.seq_filtre, 0, 1)
        g_add.addWidget(QLabel("Mode"), 0, 2); g_add.addWidget(self.seq_mode, 0, 3)
        g_add.addWidget(QLabel("Poses"), 1, 0); g_add.addWidget(self.seq_poses, 1, 1)
        g_add.addWidget(QLabel("Expo"), 1, 2); g_add.addWidget(self.seq_expo, 1, 3)
        g_add.addWidget(QLabel("Gain"), 2, 0); g_add.addWidget(self.seq_gain, 2, 1)
        g_add.addWidget(QLabel("Refocus /N"), 2, 2); g_add.addWidget(self.seq_refocus, 2, 3)
        g_add.addWidget(QLabel("Dither /N"), 3, 0); g_add.addWidget(self.seq_dither, 3, 1)
        vs.addLayout(g_add)

        hb_test = QHBoxLayout()
        self.bt_suggerer_seq = QPushButton("Suggérer réglages (Cible + Filtre)")
        self.bt_suggerer_seq.clicked.connect(self._suggerer_etape_ui)
        self.bt_tester_etape = QPushButton("Tester 1 pose (Aperçu)")
        self.bt_tester_etape.clicked.connect(self._tester_etape_ui)
        hb_test.addWidget(self.bt_suggerer_seq)
        hb_test.addWidget(self.bt_tester_etape)
        vs.addLayout(hb_test)

        hb1 = QHBoxLayout()
        bt_add = QPushButton("+ Étape")
        bt_add.clicked.connect(self._ajouter_etape_ui)
        bt_up = QPushButton("↑")
        bt_up.clicked.connect(lambda: self._deplacer_etape(-1))
        bt_dn = QPushButton("↓")
        bt_dn.clicked.connect(lambda: self._deplacer_etape(1))
        bt_del = QPushButton("Suppr")
        bt_del.clicked.connect(self._supprimer_etape)
        bt_clear = QPushButton("Vider")
        bt_clear.clicked.connect(self._vider_seq)
        for b in (bt_add, bt_up, bt_dn, bt_del, bt_clear):
            hb1.addWidget(b)
        vs.addLayout(hb1)

        hb2 = QHBoxLayout()
        self.bt_preset_planetaire = QPushButton("+ Planétaire RVB → CH4")
        self.bt_preset_planetaire.clicked.connect(self._preset_planetaire)
        bt_lrgb = QPushButton("+ L-R-G-B")
        bt_lrgb.clicked.connect(self._preset_lrgb)
        bt_ch4 = QPushButton("+ CH4 / IR / RVB")
        bt_ch4.clicked.connect(self._preset_ch4)
        bt_120 = QPushButton("+ Pose longue 120s AF")
        bt_120.clicked.connect(self._preset_120s)
        for b in (self.bt_preset_planetaire, bt_lrgb, bt_ch4, bt_120):
            hb2.addWidget(b)
        vs.addLayout(hb2)

        self.chk_seq_journal = QCheckBox("Journaliser la séquence dans le journal de nuit")
        self.chk_seq_journal.setChecked(True)
        vs.addWidget(self.chk_seq_journal)

        self.bt_lancer_seq = QPushButton("Lancer la séquence complète")
        self.bt_lancer_seq.setObjectName("principal")
        self.bt_lancer_seq.clicked.connect(self._lancer_sequence)
        self.prog_seq = QProgressBar()
        self.l_seq = QLabel("Prêt")
        self.l_seq.setObjectName("discret")
        self.l_seq.setWordWrap(True)
        vs.addWidget(self.bt_lancer_seq)
        vs.addWidget(self.prog_seq)
        vs.addWidget(self.l_seq)
        v.addWidget(b_seq)

        b_bench = QGroupBox("Campagne Benchmark Article (Jupiter / Cible)")
        vbn = QVBoxLayout(b_bench)
        l_bench_desc = QLabel(
            "Enchaîne automatiquement en 1 clic : 2× Autofocus (répétabilité) → Calibration W/N → "
            "Suivi SANS PEC → Apprentissage ReseauPEC → Validation AVEC :Tc# → Pose longue A/B (12s sim / 240s ciel CH4) → "
            "Captures UV/IR-Cut + IR685 + CH4 → Graviton-SR & Graviton-Tomo3D + rapport CSV/JSON/MD."
        )
        l_bench_desc.setObjectName("discret")
        l_bench_desc.setWordWrap(True)
        gbn = QGridLayout()
        self.cb_bench_mode = QComboBox()
        self.cb_bench_mode.addItems(["Simulation EQ5 (1 tour vis = 60 s, ~3 min)", "Ciel réel EQ5 (1 tour vis = 600 s, ~23 min)"])
        self.chk_bench_af = QCheckBox("Autofocus ×2"); self.chk_bench_af.setChecked(True)
        self.chk_bench_pec = QCheckBox("PEC A/B (:Tc#)"); self.chk_bench_pec.setChecked(True)
        self.chk_bench_pl = QCheckBox("Pose longue A/B"); self.chk_bench_pl.setChecked(True)
        self.sp_bench_pl_s = QSpinBox(); self.sp_bench_pl_s.setRange(5, 360); self.sp_bench_pl_s.setValue(12); self.sp_bench_pl_s.setSuffix(" s")
        self.chk_bench_mb = QCheckBox("Multi-Bandes + 3D"); self.chk_bench_mb.setChecked(True)
        self.cb_bench_mode.currentIndexChanged.connect(lambda idx: self.sp_bench_pl_s.setValue(240 if idx == 1 else 12))
        gbn.addWidget(QLabel("Profil"), 0, 0); gbn.addWidget(self.cb_bench_mode, 0, 1, 1, 3)
        gbn.addWidget(self.chk_bench_af, 1, 0); gbn.addWidget(self.chk_bench_pec, 1, 1)
        gbn.addWidget(self.chk_bench_pl, 1, 2); gbn.addWidget(self.sp_bench_pl_s, 1, 3)
        gbn.addWidget(self.chk_bench_mb, 2, 0, 1, 2)
        self.bt_benchmark = QPushButton("Lancer Benchmark Jupiter (1 clic)")
        self.bt_benchmark.setObjectName("principal")
        self.bt_benchmark.clicked.connect(self._lancer_benchmark)
        self.bt_ouvrir_bench = QPushButton("Ouvrir dernier dossier benchmark")
        self.bt_ouvrir_bench.setEnabled(False)
        self.bt_ouvrir_bench.clicked.connect(self._ouvrir_dossier_benchmark)
        self.bt_ouvrir_labo = QPushButton("Ouvrir Graviton Lab (Bancs Modulaires && Télémétrie)")
        self.bt_ouvrir_labo.clicked.connect(self._ouvrir_labo)
        self._fen_labo = None
        self.prog_bench = QProgressBar()
        self.l_bench = QLabel("Prêt — pointe la cible (ex. Jupiter), connecte et clique Lancer.")
        self.l_bench.setObjectName("discret")
        self.l_bench.setWordWrap(True)
        self._dernier_dossier_bench = None
        vbn.addWidget(l_bench_desc)
        vbn.addLayout(gbn)
        vbn.addWidget(self.bt_benchmark)
        vbn.addWidget(self.bt_ouvrir_bench)
        vbn.addWidget(self.bt_ouvrir_labo)
        vbn.addWidget(self.prog_bench)
        vbn.addWidget(self.l_bench)
        v.addWidget(b_bench)

        b_cal = QGroupBox("Darks et flats (ciel profond)")
        gcal = QGridLayout(b_cal)
        l_cal = QLabel("Darks : tube bouché, même pose et même gain que la nuit (cadre « Nuit complète »). "
                       "Flats : écran blanc ou ciel du crépuscule devant le tube, mise au point inchangée ; "
                       "le temps de pose se règle seul, puis les darks de flat, tube rebouché.")
        l_cal.setWordWrap(True)
        l_cal.setObjectName("discret")
        self.sp_cal_nb = QSpinBox(); self.sp_cal_nb.setRange(5, 100); self.sp_cal_nb.setValue(20)
        self.sp_cal_nb.setSuffix(" images par série")
        self.bt_darks = QPushButton("Faire les darks")
        self.bt_darks.clicked.connect(self._faire_darks)
        self.bt_flats = QPushButton("Faire les flats")
        self.bt_flats.clicked.connect(self._faire_flats)
        self.chk_calibration = QCheckBox("Appliquer darks et flats aux poses de la nuit")
        self.l_calibration = QLabel("")
        self.l_calibration.setWordWrap(True)
        gcal.addWidget(l_cal, 0, 0, 1, 3)
        gcal.addWidget(self.sp_cal_nb, 1, 0)
        gcal.addWidget(self.bt_darks, 1, 1)
        gcal.addWidget(self.bt_flats, 1, 2)
        gcal.addWidget(self.chk_calibration, 2, 0, 1, 3)
        gcal.addWidget(self.l_calibration, 3, 0, 1, 3)
        v.addWidget(b_cal)
        self.calibration = Calibration.charger(DOSSIER_MAITRES)
        self.chk_calibration.setChecked(not self.calibration.vide)
        self._maj_calibration()

        v.addStretch(1)
        return cont

    # ---------- Onglet 5 : Traitement (Stacking Multi-AP & Ondelettes) ----------

    def _tab_traitement(self):
        cont = QWidget()
        v = QVBoxLayout(cont)

        b_st = QGroupBox("Empilement Lucky Imaging (Multi-AP)")
        gs = QGridLayout(b_st)
        self.sp_garder = QSpinBox(); self.sp_garder.setRange(5, 100); self.sp_garder.setValue(35); self.sp_garder.setSuffix(" %")
        self.cb_ap = QComboBox(); self.cb_ap.addItems(["32", "48", "64", "96"]); self.cb_ap.setCurrentIndex(1)
        self.cb_drizzle = QComboBox(); self.cb_drizzle.addItems(["1.0", "1.5", "2.0"])
        self.bt_charger_ser = QPushButton("Ouvrir .SER…")
        self.bt_charger_ser.clicked.connect(self._ouvrir_ser)
        self.bt_empiler = QPushButton("Empiler dernière capture")
        self.bt_empiler.setObjectName("principal")
        self.bt_empiler.clicked.connect(self._empiler_ser)
        self.prog_stack = QProgressBar()
        self.l_stack = QLabel("Aucun .SER chargé")
        self.l_stack.setObjectName("discret")
        self.l_stack.setWordWrap(True)
        gs.addWidget(QLabel("Images à garder"), 0, 0); gs.addWidget(self.sp_garder, 0, 1)
        gs.addWidget(QLabel("Taille AP (px)"), 1, 0); gs.addWidget(self.cb_ap, 1, 1)
        gs.addWidget(QLabel("Drizzle"), 2, 0); gs.addWidget(self.cb_drizzle, 2, 1)
        gs.addWidget(self.bt_charger_ser, 3, 0); gs.addWidget(self.bt_empiler, 3, 1)
        gs.addWidget(self.prog_stack, 4, 0, 1, 2)
        gs.addWidget(self.l_stack, 5, 0, 1, 2)
        v.addWidget(b_st)

        b_ond = QGroupBox("Ondelettes dyadiques, Déconvolution RL && Alignement RVB")
        go = QGridLayout(b_ond)
        self.chk_align_rvb = QCheckBox("Alignement RVB auto (anti-dispersion)")
        self.chk_align_rvb.toggled.connect(lambda _: self._maj_traitement())
        go.addWidget(self.chk_align_rvb, 0, 0, 1, 2)

        self.sl_rl = QSlider(Qt.Horizontal); self.sl_rl.setRange(0, 15); self.sl_rl.setValue(0)
        self.sl_rl.valueChanged.connect(lambda _: self._maj_traitement())
        go.addWidget(QLabel("Déconvolution RL"), 1, 0); go.addWidget(self.sl_rl, 1, 1)

        self.sl_ond = []
        for idx in range(6):
            sl = QSlider(Qt.Horizontal)
            sl.setRange(100, 350)
            sl.setValue(100 if idx > 1 else 130)
            sl.valueChanged.connect(lambda _: self._maj_traitement())
            go.addWidget(QLabel(f"Niveau {idx + 1}"), idx + 2, 0)
            go.addWidget(sl, idx + 2, 1)
            self.sl_ond.append(sl)

        self.sl_bruit = QSlider(Qt.Horizontal); self.sl_bruit.setRange(0, 50); self.sl_bruit.setValue(5)
        self.sl_gamma = QSlider(Qt.Horizontal); self.sl_gamma.setRange(50, 200); self.sl_gamma.setValue(100)
        self.sl_sat = QSlider(Qt.Horizontal); self.sl_sat.setRange(50, 220); self.sl_sat.setValue(115)
        for s in (self.sl_bruit, self.sl_gamma, self.sl_sat):
            s.valueChanged.connect(lambda _: self._maj_traitement())
        go.addWidget(QLabel("Anti-bruit"), 8, 0); go.addWidget(self.sl_bruit, 8, 1)
        go.addWidget(QLabel("Gamma"), 9, 0); go.addWidget(self.sl_gamma, 9, 1)
        go.addWidget(QLabel("Saturation"), 10, 0); go.addWidget(self.sl_sat, 10, 1)

        self.bt_sauver = QPushButton("Exporter PNG / TIFF 16 bits / FITS…")
        self.bt_sauver.clicked.connect(self._exporter_resultat)
        go.addWidget(self.bt_sauver, 11, 0, 1, 2)
        v.addWidget(b_ond)

        b_mb = QGroupBox("Fusion Multi-Bandes (UV/IR-Cut + IR685 + CH4)")
        gmb = QGridLayout(b_mb)
        self.bt_mb_rgb = QPushButton("UV/IR-Cut : pile actuelle")
        self.bt_mb_ir = QPushButton("IR685 : charger…")
        self.bt_mb_ch4 = QPushButton("CH4 : charger…")
        self.bt_mb_rgb.clicked.connect(lambda: self._assigner_bande("rgb", charger_fichier=False))
        self.bt_mb_ir.clicked.connect(lambda: self._assigner_bande("ir", charger_fichier=True))
        self.bt_mb_ch4.clicked.connect(lambda: self._assigner_bande("ch4", charger_fichier=True))
        bt_mb_rgb_f = QPushButton("Fichier…")
        bt_mb_rgb_f.clicked.connect(lambda: self._assigner_bande("rgb", charger_fichier=True))
        bt_mb_ir_cur = QPushButton("= pile actuelle")
        bt_mb_ir_cur.clicked.connect(lambda: self._assigner_bande("ir", charger_fichier=False))
        bt_mb_ch4_cur = QPushButton("= pile actuelle")
        bt_mb_ch4_cur.clicked.connect(lambda: self._assigner_bande("ch4", charger_fichier=False))

        self.cb_mode_mb = QComboBox()
        self.cb_mode_mb.addItems([
            "IR-RGB (Luminance IR685 nette + Couleur UV/IR-Cut)",
            "CH4 Surimpression (Anticyclones Méthane + RGB/IR)",
            "Cartographie CH4 / IR / Visible (R=CH4, V=IR, B=Vis)",
            "Carte altitude Méthane (Minnaert CH4 / IR)",
            "Relief nuageux 3D (couleur vraie + relief)",
            "Relief nuageux 3D (altitude + ombres)",
        ])
        self.chk_super_res = QCheckBox("Super-résolution guidée IR → CH4 (débruitage + transfert netteté)")
        self.chk_super_res.setChecked(True)
        self.sl_poids_ir = QSlider(Qt.Horizontal); self.sl_poids_ir.setRange(0, 100); self.sl_poids_ir.setValue(65)
        self.sl_poids_ch4 = QSlider(Qt.Horizontal); self.sl_poids_ch4.setRange(0, 100); self.sl_poids_ch4.setValue(55)
        self.sl_relief_3d = QSlider(Qt.Horizontal); self.sl_relief_3d.setRange(5, 45); self.sl_relief_3d.setValue(22)
        self.sp_azimut_3d = QSpinBox(); self.sp_azimut_3d.setRange(-180, 180); self.sp_azimut_3d.setSuffix("°"); self.sp_azimut_3d.setValue(-45)
        self.sp_dt_ir = QDoubleSpinBox(); self.sp_dt_ir.setRange(-180.0, 180.0); self.sp_dt_ir.setDecimals(1); self.sp_dt_ir.setSuffix(" min"); self.sp_dt_ir.setValue(0.0)
        self.sp_dt_ch4 = QDoubleSpinBox(); self.sp_dt_ch4.setRange(-180.0, 180.0); self.sp_dt_ch4.setDecimals(1); self.sp_dt_ch4.setSuffix(" min"); self.sp_dt_ch4.setValue(0.0)
        self.sp_rot_h = QDoubleSpinBox(); self.sp_rot_h.setRange(1.0, 3000.0); self.sp_rot_h.setDecimals(2); self.sp_rot_h.setSuffix(" h"); self.sp_rot_h.setValue(9.93)

        self.bt_fusion_mb = QPushButton("Fusionner les bandes (FFT + Super-Rés. + 3D)")
        self.bt_fusion_mb.setObjectName("principal")
        self.bt_fusion_mb.clicked.connect(self._fusionner_multibandes_ui)
        self.l_mb = QLabel("Assigne tes piles UV/IR-Cut, IR685 et/ou CH4 puis fusionne.")
        self.l_mb.setObjectName("discret")
        self.l_mb.setWordWrap(True)

        gmb.addWidget(self.bt_mb_rgb, 0, 0); gmb.addWidget(bt_mb_rgb_f, 0, 1)
        gmb.addWidget(self.bt_mb_ir, 1, 0); gmb.addWidget(bt_mb_ir_cur, 1, 1)
        gmb.addWidget(self.bt_mb_ch4, 2, 0); gmb.addWidget(bt_mb_ch4_cur, 2, 1)
        gmb.addWidget(self.cb_mode_mb, 3, 0, 1, 2)
        gmb.addWidget(self.chk_super_res, 4, 0, 1, 2)
        gmb.addWidget(QLabel("Poids IR"), 5, 0); gmb.addWidget(self.sl_poids_ir, 5, 1)
        gmb.addWidget(QLabel("Poids CH4"), 6, 0); gmb.addWidget(self.sl_poids_ch4, 6, 1)
        ligne_3d = QHBoxLayout()
        ligne_3d.addWidget(QLabel("Relief 3D")); ligne_3d.addWidget(self.sl_relief_3d)
        ligne_3d.addWidget(QLabel("Soleil")); ligne_3d.addWidget(self.sp_azimut_3d)
        gmb.addLayout(ligne_3d, 7, 0, 1, 2)
        ligne_dt = QHBoxLayout()
        ligne_dt.addWidget(QLabel("Δt IR")); ligne_dt.addWidget(self.sp_dt_ir)
        ligne_dt.addWidget(QLabel("Δt CH4")); ligne_dt.addWidget(self.sp_dt_ch4)
        gmb.addLayout(ligne_dt, 8, 0, 1, 2)
        gmb.addWidget(QLabel("Période rot. globe"), 9, 0); gmb.addWidget(self.sp_rot_h, 9, 1)
        gmb.addWidget(self.bt_fusion_mb, 10, 0, 1, 2)
        gmb.addWidget(self.l_mb, 11, 0, 1, 2)
        v.addWidget(b_mb)

        b_cartes = QGroupBox("Cartes de la planète")
        gc = QGridLayout(b_cartes)
        self.cb_planete_carte = QComboBox()
        self.cb_planete_carte.addItems(list(PLANETES))
        bt_plani = QPushButton("Planisphère de l'image actuelle")
        bt_plani.clicked.connect(self._carte_planisphere)
        bt_nuit = QPushButton("Mosaïque de la nuit (plusieurs images)…")
        bt_nuit.clicked.connect(self._carte_mosaique_nuit)
        bt_vents = QPushButton("Profil des vents (images de la nuit, idéalement à ~1 h 30)…")
        bt_vents.clicked.connect(self._carte_vents)
        bt_brumes = QPushButton("Brumes et altitude des nuages (nuit continuum + méthane)…")
        bt_brumes.setToolTip("Suit chaque point de la planète pendant la rotation et sépare la brume des nuages hauts, "
                             "ce qu'une seule image méthane ne permet pas. Il faut 3 à 5 h d'images des deux filtres.")
        bt_brumes.clicked.connect(self._carte_brumes)
        self.l_cartes = QLabel("L'orientation du pôle est mesurée sur les bandes. Heure lue dans FITS (DATE-OBS), nom WinJUPOS ou date du fichier.")
        self.l_cartes.setObjectName("discret")
        self.l_cartes.setWordWrap(True)
        gc.addWidget(QLabel("Planète"), 0, 0); gc.addWidget(self.cb_planete_carte, 0, 1)
        gc.addWidget(bt_plani, 1, 0, 1, 2)
        gc.addWidget(bt_nuit, 2, 0, 1, 2)
        gc.addWidget(bt_vents, 3, 0, 1, 2)
        gc.addWidget(bt_brumes, 4, 0, 1, 2)
        gc.addWidget(self.l_cartes, 5, 0, 1, 2)
        v.addWidget(b_cartes)
        v.addStretch(1)
        return cont

    def _carte_brumes(self):
        cont, m_cont = self._charger_images_datees("1/2 : images CONTINUUM de la nuit (IR ou rouge, sans méthane)")
        if len(cont) < 4:
            self.l_cartes.setText("Brumes : il faut au moins 4 images continuum réparties sur la nuit.")
            return
        t0_cont = self._derniere_date_chargee
        ch4, m_ch4 = self._charger_images_datees("2/2 : images MÉTHANE (CH4 889 nm) de la même nuit")
        if len(ch4) < 4:
            self.l_cartes.setText("Brumes : il faut au moins 4 images méthane réparties sur la nuit.")
            return
        # Même horloge pour les deux séries.
        decal = (self._derniere_date_chargee - t0_cont) / 60.0
        m_ch4 = [m + decal for m in m_ch4]
        planete = self.cb_planete_carte.currentText()
        self.l_cartes.setText("Brumes : calcul en cours (orientation, éclairement, ajustement point par point)…")
        QApplication.processEvents()
        try:
            res, mn, info = cartographier_brumes(cont, m_cont, ch4, m_ch4, planete,
                                                 datetime.datetime.fromtimestamp(t0_cont, datetime.timezone.utc))
        except Exception as e:
            self.l_cartes.setText(f"Brumes : échec ({e}).")
            return
        planche = dessiner_brumes(res, mn)
        horo = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        dossier_br = os.path.join("captures", f"brumes_{horo}")
        exporter_dossier_brumes(dossier_br, res, mn, info, planche_rgb=planche, planete=planete)
        self._montrer_carte(planche.astype(np.float32))
        tc = info.get("transparence_ch4") or [1.0]
        src_h = getattr(self, "_derniere_source_horodatage", "fichier")
        self.l_cartes.setText(
            f"Brumes : {info['couverture']:.0%} de la planète · phase {info['phase_deg']:+.1f}° · "
            f"D_E {info.get('lat_centre_deg', 0.0):+.1f}° · transparence {min(tc):.2f}–{max(tc):.2f} · "
            f"{'miroir corrigé · ' if info['miroir'] else ''}durée {info['duree_h']:.1f} h (horodatage : {src_h}) → {dossier_br}")

    def _charger_images_datees(self, titre: str):
        chemins, _ = QFileDialog.getOpenFileNames(self, titre, "captures", "Images (*.fits *.fit *.png *.tiff *.tif)")
        images = []
        sources = set()
        for chemin in chemins:
            entete = None
            if os.path.splitext(chemin)[1].lower() in (".fit", ".fits"):
                im, entete = lire_fits(chemin)
            else:
                brut = cv2.imread(chemin, cv2.IMREAD_UNCHANGED)
                if brut is None:
                    continue
                im = cv2.cvtColor(brut, cv2.COLOR_BGR2RGB) if brut.ndim == 3 else brut
            ts, src = extraire_horodatage_fichier(chemin, entete)
            sources.add(src)
            images.append((ts, im.astype(np.float32)))
        if not images:
            return [], []
        images.sort(key=lambda x: x[0])
        t0 = images[0][0]
        self._derniere_date_chargee = t0
        self._derniere_source_horodatage = "/".join(sorted(sources))
        return [im for _, im in images], [(t - t0) / 60.0 for t, _ in images]

    def _montrer_carte(self, rgb: np.ndarray):
        self.image_empilee = rgb.astype(np.float32)
        self.bt_bascule_vue.setEnabled(True)
        self.bt_bascule_vue.setChecked(True)
        self.voir_resultat = True
        self._maj_traitement()

    def _carte_planisphere(self):
        im = self.image_traitee if self.image_traitee is not None else self.image_empilee
        if im is None:
            self.l_cartes.setText("Aucune image empilée pour l'instant.")
            return
        _, aplat, _ = PLANETES[self.cb_planete_carte.currentText()]
        p = projeter_cylindrique(im, 0.0, aplat, 720, 360)
        self._montrer_carte(dessiner_planisphere(p))
        self.l_cartes.setText(f"Planisphère : {100 * p.couverture():.0f} % de la planète couverts (méridien central = 0°).")

    def _carte_mosaique_nuit(self):
        images, minutes = self._charger_images_datees("Images de la nuit (même planète, pôle nord en haut)")
        if len(images) < 2:
            self.l_cartes.setText("Choisis au moins deux images prises à des heures différentes.")
            return
        p = mosaique_nuit(images, minutes, self.cb_planete_carte.currentText())
        self._montrer_carte(dessiner_planisphere(p))
        self.l_cartes.setText(f"Mosaïque de {len(images)} images sur {minutes[-1]:.0f} min : {100 * p.couverture():.0f} % de la planète couverts.")

    def _carte_vents(self):
        images, minutes = self._charger_images_datees("Images de la même nuit (au moins deux, à ~1 h 30 d'écart)")
        if len(images) < 2 or max(minutes) - min(minutes) < 20:
            self.l_cartes.setText("Choisis au moins deux images séparées d'au moins 20 min (idéalement 1 h 30, plusieurs paires).")
            return
        planete = self.cb_planete_carte.currentText()
        ecart = min(90.0, max(minutes) - min(minutes))
        try:
            res = vents_nuit(images, minutes, planete, ecart_min=ecart)
        except ValueError as e:
            self.l_cartes.setText(f"Vents : {e}.")
            return
        self._montrer_carte(dessiner_profil_vents(res))
        fiables = int(np.sum(res["correlation"] > 0.5))
        self.l_cartes.setText(
            f"Profil des vents : médiane de {res['nb_paires']} paire(s) à ~{ecart:.0f} min · {fiables} bandes "
            f"de latitude fiables (corrélation > 0,5) · incertitude de méthode ~30 m/s.")

    # ---------- Onglet 9 : Science & Modèles Mathématiques ----------

    def _tab_plugins(self):
        self.contexte_plugins = Contexte(self)
        self.plugins = charger_plugins()
        cont = QWidget()
        self._v_plugins = QVBoxLayout(cont)
        haut = QHBoxLayout()
        bt_dossier = QPushButton("Ouvrir le dossier des plugins")
        bt_dossier.clicked.connect(self._ouvrir_dossier_plugins)
        bt_recharger = QPushButton("Recharger")
        bt_recharger.clicked.connect(self._recharger_plugins)
        haut.addWidget(bt_dossier); haut.addWidget(bt_recharger)
        self._v_plugins.addLayout(haut)
        aide = QLabel("Un plugin est un fichier Python déposé dans Documents\\Graviton\\plugins. "
                      "N'installer que des plugins dont on connaît la source : ils s'exécutent sur ce PC.")
        aide.setWordWrap(True)
        aide.setObjectName("discret")
        self._v_plugins.addWidget(aide)
        self._zone_plugins = QWidget()
        self._v_zone = QVBoxLayout(self._zone_plugins)
        self._v_zone.setContentsMargins(0, 0, 0, 0)
        self._v_plugins.addWidget(self._zone_plugins)
        self._v_plugins.addStretch(1)
        self._afficher_plugins()
        return cont

    def _afficher_plugins(self):
        while self._v_zone.count():
            w = self._v_zone.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        for pl in self.plugins:
            titre = f"{pl.nom}" + (f" · {pl.version}" if pl.version else "")
            g = QGroupBox(titre)
            v = QVBoxLayout(g)
            if pl.description:
                d = QLabel(pl.description)
                d.setWordWrap(True)
                v.addWidget(d)
            for libelle, fonction in (pl.appeler("actions", self.contexte_plugins) or []):
                b = QPushButton(libelle)
                b.clicked.connect(lambda _=False, f=fonction, p=pl: self._lancer_action_plugin(p, f))
                v.addWidget(b)
            panneau = pl.appeler("page", self.contexte_plugins)
            if panneau is not None:
                v.addWidget(panneau)
            if pl.erreur:
                e = QLabel("Arrêté après une erreur : " + pl.erreur.strip().splitlines()[-1])
                e.setWordWrap(True)
                e.setStyleSheet("color: #ff8a65;")
                v.addWidget(e)
            self._v_zone.addWidget(g)
        langue.appliquer(self._zone_plugins)

    def _lancer_action_plugin(self, plugin, fonction):
        try:
            fonction()
        except Exception as e:
            plugin.erreur, plugin.actif = str(e), False
            self.statusBar().showMessage(f"Plugin « {plugin.nom} » : {e}", 10000)
            self._afficher_plugins()

    def _evenement_plugins(self, type_: str, valeur=None):
        for pl in getattr(self, "plugins", []):
            pl.appeler("evenement", self.contexte_plugins, type_, valeur)

    def _ouvrir_dossier_plugins(self):
        os.makedirs(DOSSIER_UTILISATEUR, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(DOSSIER_UTILISATEUR))

    def _recharger_plugins(self):
        self.plugins = charger_plugins()
        self._afficher_plugins()

    def _tab_science(self):
        cont = QWidget()
        v = QVBoxLayout(cont)

        b_tel = QGroupBox("Télémétrie des modèles en direct")
        vt = QVBoxLayout(b_tel)
        self.l_science_session = QLabel("Aucun modèle calibré pour l'instant — connecte et lance l'apprentissage PEC ou une fusion multi-bandes.")
        self.l_science_session.setObjectName("discret")
        self.l_science_session.setWordWrap(True)
        ligne_bt = QHBoxLayout()
        bt_raf = QPushButton("Actualiser mesures")
        bt_raf.clicked.connect(self._maj_onglet_science)
        bt_doc = QPushButton("Ouvrir doc scientifique (.md)")
        bt_doc.clicked.connect(self._ouvrir_doc_science)
        ligne_bt.addWidget(bt_raf)
        ligne_bt.addWidget(bt_doc)
        vt.addWidget(self.l_science_session)
        vt.addLayout(ligne_bt)
        v.addWidget(b_tel)

        b_eq = QGroupBox("Équations && Algorithmes embarqués")
        ve = QVBoxLayout(b_eq)
        self.vue_science = QTextBrowser()
        self.vue_science.setMinimumHeight(440)
        self.vue_science.setStyleSheet(
            "QTextBrowser { background: #0a0e16; border: 1px solid #242934; border-radius: 6px; padding: 8px; color: #dbe2ea; }"
        )
        self.vue_science.setHtml(self._html_modeles_science())
        ve.addWidget(self.vue_science)
        v.addWidget(b_eq, 1)
        return cont

    @staticmethod
    def _html_modeles_science() -> str:
        eq = "background:#131a27; border-left:3px solid #ffb347; padding:6px 8px; margin:5px 0; font-family:Consolas,monospace; font-size:9pt; color:#fde68a;"
        tit = "color:#ffb347; font-weight:600; margin-top:10px; margin-bottom:3px; font-size:10pt;"
        sub = "color:#93c5fd; font-weight:600; margin-top:6px;"
        return f"""
        <div style="line-height:1.42; font-size:9.2pt;">
          <div style="{tit}">1. Suivi Prédictif EQ5 sur 1 Caméra (ReseauPEC)</div>
          <div style="{sub}">Décomposition cinématique &amp; boucle fermée :</div>
          <div style="{eq}">
            y(t) = c<sub>0</sub> + v<sub>lin</sub>·t + a<sub>1</sub>cos(ωt) + b<sub>1</sub>sin(ωt) + r<sub>NN</sub>(ωt), &nbsp; ω = 2π / P<sub>vis</sub><br/>
            y<sub>monture</sub>(t<sub>n</sub>) = e<sub>capteur</sub>(t<sub>n</sub>) − Σ<sub>k&lt;n</sub> (7,5205″/s · u<sub>k</sub>)
          </div>
          <div>L'étalonnage <b>maintenir_centre</b> garde la planète verrouillée sur le capteur via u<sub>k</sub> et reconstruit l'erreur brute de la vis EQ5.</div>

          <div style="{sub}">MLP Périodique (8 → 16 → 1 tanh) &amp; vitesse analytique :Tc# :</div>
          <div style="{eq}">
            <b>x</b>(t) = [sin(kωt), cos(kωt)]<sub>k=1..4</sub> ∈ ℝ<sup>8</sup><br/>
            r̂<sub>NN</sub>(t) = s<sub>y</sub> · (tanh(<b>x</b>W<sub>1</sub> + b<sub>1</sub>) W<sub>2</sub> + b<sub>2</sub>)<br/>
            v<sub>comp</sub>(t) = −[ v<sub>lin</sub> − a<sub>1</sub>ω sin(ωt) + b<sub>1</sub>ω cos(ωt) + d r̂<sub>NN</sub> / dt ]
          </div>
          <div>Adam (Cosine LR) + ré-estimation conjointe sans biais de v<sub>lin</sub> sur (y − r̂<sub>NN</sub>). Recalage de phase sur <b>120 phases</b> puis affinage, sur 40 % d'un tour de vis : min<sub>φ, v_loc</sub> ||y − c<sub>0</sub> − v<sub>loc</sub>t − PEC(t+φ)||².</div>

          <div style="{tit}">2. Super-Résolution Guidée FTM (IR685 → CH4 / RVB)</div>
          <div style="{eq}">
            a<sub>k</sub> = cov<sub>ωk</sub>(G * K<sub>σ</sub>, C) / (var<sub>ωk</sub>(G * K<sub>σ</sub>) + ε) ∈ [−2,4 ; +2,4]<br/>
            Ĉ<sub>SR</sub> = ā<sub>k</sub>·G<sub>net</sub> + b̄<sub>k</sub> + 0,55 (C − Ĉ<sub>base</sub>)<sub>BF</sub> + (0,45 + 0,55 R<sub>k</sub>²)·HP
          </div>
          <div>Le gain local <b>signé</b> a<sub>k</sub> gère les inversions de contraste du méthane et compense la perte de FTM ; le poids R<sub>k</sub>² empêche toute hallucination sur les brumes pures.</div>

          <div style="{tit}">3. Photométrie de Minnaert &amp; relief nuageux ombré (indicateur d'altitude relative)</div>
          <div style="{eq}">
            I(μ) ∝ μ<sup>k</sup>, &nbsp; μ = √(1 − r²), &nbsp; k̂ = cov(ln μ, ln I) / var(ln μ)<br/>
            h(x,y) = 0,68 · norm(Î<sub>CH4,corr</sub> / (Î<sub>IR,corr</sub> + 0,16)) + 0,32 · Î<sub>IR,corr</sub><br/>
            <b>n</b>(x,y) = (−g ∂<sub>x</sub>h, −g ∂<sub>y</sub>h, 1) / ||·||, &nbsp; I<sub>3D</sub> = (0,35 + 0,92 <b>n</b>·<b>L</b>)·ombre·AO
          </div>
          <div>Lancer de rayon rasant orientable (Soleil α) sur 4 pas pour restituer les ombres portées réelles des panaches et anticyclones.</div>

          <div style="{tit}">4. Recalage Rigide ECC &amp; Fusion CIE L*a*b*</div>
          <div style="{eq}">
            D(I) = 0,55 Ĩ + 0,45 |∇I|̃ &nbsp;→&nbsp; FFT + ECC rigide (MOTION_EUCLIDEAN, det=1)<br/>
            L*<sub>out</sub> = (1−0,5pw) L*<sub>RVB</sub> + 0,5pw L<sub>IR,BF</sub> + pw (0,90 L<sub>moy</sub> + 1,25 L<sub>fin</sub>)
          </div>
          <div>Préserve rigoureusement les anneaux de Saturne lors de la dérotation et conserve la chrominance (a*, b*) sans liseré de limbe.</div>
        </div>
        """

    def _maj_onglet_science(self):
        lignes = []
        if self.guideur.loi_suivi:
            l = self.guideur.loi_suivi
            c_ra = l.get("coeffs_ra", [0.0, 0.0])
            c_dec = l.get("coeffs_dec", [0.0, 0.0])
            cra, cdec = self.guideur.predire_compensation_a()
            n_pts = l.get("nb_points", 0)
            p_vis = l.get("periode_vis_s", 600.0)
            r2_m = 0.5 * (float(l.get("r2_ra", 0.0)) + float(l.get("r2_dec", 0.0)))
            lignes.append(
                f"• Modèle #1 actif : {l.get('modele', '?')} · {n_pts} pts · P_vis={p_vis:.0f} s · R²={r2_m:.3f}\n"
                f"  Pentes apprises : v_RA={c_ra[1]:+.4f}\"/s · v_DEC={c_dec[1]:+.4f}\"/s · Comp. :Tc#={cra:+.3f}, {cdec:+.3f}\"/s"
            )
            if l.get("nn_ra"):
                w1 = np.asarray(l["nn_ra"]["w1"], dtype=float)
                n_m = len(l["nn_ra"].get("membres") or [1])
                lignes.append(
                    f"  ReseauPEC : ensemble de {n_m} × ({w1.shape[0]}→{w1.shape[1]}→1 tanh) · "
                    f"poids du réseau AD {float(l.get('gain_nn_ra', 1.0)):.2f} · courbure AD {float(l.get('courbure_ra', 0.0)):+.2e} \"/s²"
                )
        else:
            lignes.append("• Modèle #1 (ReseauPEC) : non calibré sur cette session.")

        chargees = [k.upper() for k, v in self.bandes_mb.items() if v is not None]
        sr_on = "activée" if self.chk_super_res.isChecked() else "désactivée"
        lignes.append(
            f"• Modèle #2 : bandes [{', '.join(chargees) if chargees else 'aucune'}] · "
            f"Super-Rés IR→CH4 {sr_on} · Relief 3D={self.sl_relief_3d.value() / 10.0:.1f} · Soleil={self.sp_azimut_3d.value()}°"
        )
        self.l_science_session.setText("\n".join(lignes))

    def _ouvrir_doc_science(self):
        racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        chemin = os.path.join(racine, "docs", "METHODOLOGIE_SCIENTIFIQUE.md")
        if os.path.isfile(chemin):
            QDesktopServices.openUrl(QUrl.fromLocalFile(chemin))
            self.l_science_session.setText(self.l_science_session.text() + f"\nOuvert : {chemin}")
        else:
            self.l_science_session.setText(f"Fichier introuvable : {chemin}")

    # ---------- Connexion & cycle de vie ----------

    def _activer(self, oui: bool):
        controles = (
            self.boutons_pas + self.boutons_roue + [
                self.bouton_aller, self.bouton_stop, self.bouton_af,
                self.bt_changer_filtre, self.bt_ref_filtre, self.bt_mem_filtre, self.bt_origine_roue,
                self.bt_goto_cible,
                self.bt_resoudre, self.bt_spirale, self.bt_recentrer_disque, self.bt_dec_test,
                self.bt_n, self.bt_s, self.bt_e, self.bt_w, self.bt_stop_m, self.sp_vmax_m,
                self.bt_cal_guide, self.bt_apprendre_derive, self.bt_resync_pec, self.bt_suivi_actif, self.bt_reset_ref,
                self.chk_adc, self.bt_ser, self.bt_lancer_longues, self.bt_lancer_seq,
                self.bt_tester_etape, self.bt_benchmark, self.bt_mosaique,
            ]
        )
        for w in controles:
            w.setEnabled(oui)
        if hasattr(self, "raquette"):
            self.raquette.activer(oui)
            if oui and self.monture is not None:
                self._maj_vitesses_monture()
            for w in self.boutons_focus_rapide + [self.bt_af_rapide]:
                w.setEnabled(oui)

    # ---------- ASCOM Alpaca ----------

    ROLES_ALPACA = (("Monture", "telescope"), ("Focuser", "focuser"), ("Caméra", "camera"),
                    ("Roue à filtres", "filterwheel"))

    def _groupe_alpaca(self):
        b = QGroupBox("ASCOM Alpaca (matériel d'autres marques, par le réseau)")
        b.setToolTip("Montures, caméras, focusers et roues qui parlent Alpaca : OnStep, ASCOM Remote, pilotes\n"
                     "des fabricants, ASIAIR, INDI… Un appareil choisi ici remplace celui du mode de connexion.")
        g = QGridLayout(b)
        self.ed_alpaca = QLineEdit()
        self.ed_alpaca.setPlaceholderText("adresse:port (192.168.1.20:11111) ou passerelle (https://…)")
        self.bt_alpaca_chercher = QPushButton("Chercher sur le réseau")
        self.bt_alpaca_chercher.clicked.connect(self._chercher_alpaca)
        self.bt_alpaca_lire = QPushButton("Lire ce serveur")
        self.bt_alpaca_lire.clicked.connect(lambda: self._lire_serveur_alpaca(self.ed_alpaca.text()))
        g.addWidget(QLabel("Serveur"), 0, 0); g.addWidget(self.ed_alpaca, 0, 1)
        g.addWidget(self.bt_alpaca_lire, 0, 2); g.addWidget(self.bt_alpaca_chercher, 0, 3)
        self.cb_alpaca = {}
        for i, (libelle, type_) in enumerate(self.ROLES_ALPACA, start=1):
            cb = QComboBox()
            cb.addItem("Aucun (mode de connexion)", None)
            self.cb_alpaca[type_] = cb
            g.addWidget(QLabel(libelle), i, 0); g.addWidget(cb, i, 1, 1, 3)
        self.l_alpaca = QLabel("")
        self.l_alpaca.setWordWrap(True)
        n = len(self.ROLES_ALPACA)
        g.addWidget(self.l_alpaca, n + 1, 0, 1, 4)
        # Planétaire à distance : la vidéo s'enregistre sur le PC du télescope, seul l'aperçu voyage.
        self.sp_duree_distante = QSpinBox()
        self.sp_duree_distante.setRange(5, 3600)
        self.sp_duree_distante.setValue(90)
        self.sp_duree_distante.setSuffix(" s")
        self.bt_capture_distante = QPushButton("Vidéo SER sur le PC du télescope")
        self.bt_capture_distante.setToolTip("La vidéo s'enregistre à pleine vitesse sur le PC du télescope (pont Graviton),\n"
                                            "avec la fenêtre de capture, la pose et le gain réglés ici. Seul l'aperçu\n"
                                            "passe par le réseau ; le fichier SER reste là-bas pour l'empilement.")
        self.bt_capture_distante.setEnabled(False)
        self.bt_capture_distante.clicked.connect(self._capture_distante)
        self.l_capture_distante = QLabel("")
        self.l_capture_distante.setWordWrap(True)
        g.addWidget(QLabel("Durée"), n + 2, 0); g.addWidget(self.sp_duree_distante, n + 2, 1)
        g.addWidget(self.bt_capture_distante, n + 2, 2, 1, 2)
        g.addWidget(self.l_capture_distante, n + 3, 0, 1, 4)
        self._minuterie_distante = QTimer(self)
        self._minuterie_distante.timeout.connect(self._suivre_capture_distante)
        return b

    def _capture_distante(self):
        cam = self.camera
        if not isinstance(cam, CameraAlpaca):
            return
        try:
            if cam.capture_distante:
                cam.arreter_capture_distante()
                self._suivre_capture_distante()
                return
            cam.regler(self.expo.value(), self.gain.value())
            w, h = self.roi_capture
            etat = cam.lancer_capture_distante(self.sp_duree_distante.value(), self.cb_cible.currentText(), w, h)
        except Exception as e:
            self.l_capture_distante.setText(f"{langue.tr('Capture impossible')} : {e}")
            return
        self.bt_capture_distante.setText(langue.tr("Arrêter la vidéo"))
        self.l_capture_distante.setText(f"{langue.tr('Enregistrement sur le PC du télescope')} : {etat.get('fichier', '')}")
        self._noter("capture distante", etat.get("fichier", ""))
        self._minuterie_distante.start(1000)

    def _suivre_capture_distante(self):
        cam = self.camera
        if not isinstance(cam, CameraAlpaca):
            self._minuterie_distante.stop()
            return
        try:
            e = cam.etat_capture_distante()
        except Exception:
            return
        texte = (f"{e.get('images', 0)} {langue.tr('images')}, {e.get('fps', 0):.0f} {langue.tr('im/s')}, "
                 f"{e.get('ecoule_s', 0):.0f} / {e.get('duree_s', 0):.0f} s")
        if e.get("perdues"):
            texte += f", {e['perdues']} {langue.tr('perdues (USB saturé)')}"
        if e.get("erreur"):
            texte += f" — {langue.tr('erreur')} : {e['erreur']}"
        if not e.get("en_cours"):
            self._minuterie_distante.stop()
            self.bt_capture_distante.setText(langue.tr("Vidéo SER sur le PC du télescope"))
            texte = f"{langue.tr('Terminé')} : {texte}. {langue.tr('Fichier')} : {e.get('fichier', '')}"
            self._evenement_plugins("fin_sequence", e.get("fichier"))
        self.l_capture_distante.setText(texte)

    def _chercher_alpaca(self):
        self.bt_alpaca_chercher.setEnabled(False)
        self.l_alpaca.setText(langue.tr("Recherche des serveurs Alpaca…"))
        self._tache_alpaca = TacheTravail(lambda stop, prog: decouvrir(2.0))
        self._tache_alpaca.fini.connect(self._fin_recherche_alpaca)
        self._tache_alpaca.start()

    def _fin_recherche_alpaca(self, r):
        self.bt_alpaca_chercher.setEnabled(True)
        if isinstance(r, Exception) or not r:
            self.l_alpaca.setText(langue.tr("Aucun serveur Alpaca trouvé. Saisis son adresse:port à la main."))
            return
        for hote, port in r:
            self._lire_serveur_alpaca(f"{hote}:{port}")
        self.ed_alpaca.setText(f"{r[0][0]}:{r[0][1]}")

    def _lire_serveur_alpaca(self, texte):
        texte = texte.strip()
        try:
            if "://" in texte:                       # passerelle : adresse complète, éventuellement en https
                hote, port = texte.rstrip("/"), 0
            else:
                hote, _, port = texte.rpartition(":")
                hote, port = hote or "127.0.0.1", int(port)
            appareils = ClientAlpaca(hote, port, delai_s=3.0).appareils()
        except Exception as e:
            self.l_alpaca.setText(f"{langue.tr('Serveur Alpaca illisible')} ({texte}) : {e}")
            return
        n = 0
        for a in appareils:
            cb = self.cb_alpaca.get(str(a.get("DeviceType", "")).lower())
            if cb is None:
                continue
            cle = (hote, port, int(a.get("DeviceNumber", 0)))
            if cb.findData(cle) < 0:
                cb.addItem(f"{a.get('DeviceName', '?')} · {texte}", cle)
                if cb.currentIndex() == 0:
                    cb.setCurrentIndex(cb.count() - 1)
            n += 1
        self.l_alpaca.setText(f"{n} {langue.tr('appareil(s) Alpaca trouvé(s) sur')} {texte}")

    def _appareil_alpaca(self, type_):
        """Pilote Alpaca choisi pour ce rôle, ou None."""
        cle = self.cb_alpaca[type_].currentData()
        if not cle:
            return None
        hote, port, numero = cle
        client = ClientAlpaca(hote, port)
        if type_ == "camera":
            return CameraAlpaca(client, numero, couleur=self.chk_couleur.isChecked())
        return {"telescope": MontureAlpaca, "focuser": FocuserAlpaca, "filterwheel": RoueAlpaca}[type_](client, numero)

    def _connecter(self):
        if self.camera or self.focuser or self.monture:
            self._deconnecter()
            return
        try:
            mode = self.mode.currentIndex()
            couleur = self.chk_couleur.isChecked() and mode != 1
            port_m = self.port_mnt.currentText()
            cible_nom = self.cb_cible.currentText()
            ra_c, dec_c = coordonnees_cible(cible_nom)

            self._verif_moteurs_ok = False
            self._focuser_muet_connexion = False
            monture_alpaca = self._appareil_alpaca("telescope")
            if monture_alpaca is not None or port_m not in ("Simulation EQ5", "aucun port", ""):
                self.monture = monture_alpaca or MontureLX200(port_m)
                # Heure et site : la monture en a besoin pour le côté du pilier et la butée du méridien.
                self.monture.definir_site_heure(self.sp_lat.value(), self.sp_lon.value())
                depart = self.cb_depart.currentIndex()
                if depart == 0:
                    self.monture.position_depart(self.sp_lon.value())
                elif depart == 1:
                    self.monture.synchroniser(ra_c, dec_c)
            else:
                self.monture = MontureSimulee(ra_deg=ra_c, dec_deg=dec_c,
                                              amplitude_ep_arcsec=5.5, derive_ra_arcsec_s=0.65,
                                              derive_dec_arcsec_s=-0.18)

            self.focuser = self._appareil_alpaca("focuser")
            if self.focuser is None:
                if mode in (0, 1):
                    self.focuser = FocuserSimule(20200)
                else:
                    port_f = self.port_foc.currentText()
                    if port_f in ("aucun port", ""):
                        self.focuser = None
                        self._focuser_muet_connexion = True
                    else:
                        try:
                            self.focuser = FocuserMoonlite(port_f)
                        except Exception:
                            # Un focuser absent ou muet (port inexistant) ne bloque pas caméra + monture
                            self.focuser = None
                            self._focuser_muet_connexion = True
            camera_alpaca = self._appareil_alpaca("camera")
            ech_reelle, _ = calculer_echantillonnage_et_fov(640, 480, self.sp_focale.value(), self.sp_pixel.value())

            if camera_alpaca is not None or mode == 3:
                if camera_alpaca is not None:
                    self.camera, self.camera_suivi = camera_alpaca, None
                else:
                    self.camera = CameraZWO(self.dll.text(), couleur=couleur)
                    try:
                        self.camera_suivi = CameraZWO(self.dll.text(), index=1, couleur=False)
                    except Exception:
                        self.camera_suivi = None
            else:
                if est_ciel_profond(cible_nom):
                    # Ciel profond : champ riche, comme après un GOTO (sinon le petit champ du Mak est vide).
                    self.catalogue = generer_catalogue_local(ra_c, dec_c, rayon_deg=1.0, nb_etoiles=3000, graine=42)
                else:
                    self.catalogue = generer_catalogue_local(ra_c, dec_c, rayon_deg=0.45, nb_etoiles=280, graine=42)
                foc_cam = self.focuser if self.focuser is not None else FocuserSimule(20200)
                meilleur = foc_cam.position() + 300 if (mode == 2 and self.focuser is not None) else 21350
                self.camera = CameraSimulee(
                    foc_cam, meilleur=meilleur, seeing=0.75, graine=int(time.time()),
                    couleur=couleur, monture=self.monture, cible_ra_deg=ra_c, cible_dec_deg=dec_c,
                    echelle_arcsec_px=0.8, angle_cam_deg=18.0,
                    dispersion_adc=self.sl_adc_sim.value() / 10.0, catalogue_etoiles=self.catalogue,
                    cible=cible_nom,
                )
                self.camera_suivi = CameraSimulee(
                    FocuserSimule(21350, jeu=0), meilleur=21350, seeing=0.45, graine=99,
                    couleur=False, monture=self.monture, cible_ra_deg=ra_c, cible_dec_deg=dec_c,
                    echelle_arcsec_px=3.0, angle_cam_deg=18.0, catalogue_etoiles=self.catalogue,
                    cible=cible_nom,
                )

            roue_alpaca = self._appareil_alpaca("filterwheel")
            port_r = self.port_roue.currentText() if hasattr(self, "port_roue") else "Simulation roue (5 pos.)"
            if roue_alpaca is not None:
                self.roue = roue_alpaca
            elif port_r not in ("Simulation roue (5 pos.)", "Roue manuelle", "aucun port", ""):
                self.roue = RoueFiltresSerie(port_r, noms=list(POSITIONS_ROUE_GRAVITON))
            elif port_r == "Roue manuelle" or ((camera_alpaca is not None or mode == 3) and port_r in ("aucun port", "")):
                self.roue = RoueFiltresManuelle(
                    noms=list(self.profils_filtres.keys()),
                    demander_callback=self._prompt_filtre_bloquant,
                )
            else:
                self.roue = RoueFiltresSimulee.graviton_5_positions(
                    camera=self.camera if isinstance(self.camera, CameraSimulee) else None,
                    offsets={n: p.offset_pas for n, p in self.profils_filtres.items()},
                )
            self.gest_filtres = GestFiltres(self.roue, dict(self.profils_filtres), CHEMIN_FILTRES_DEFAUT)
        except Exception as e:
            self._deconnecter()
            QMessageBox.warning(self, "Connexion impossible", str(e))
            return

        self.camera.regler(self.expo.value(), self.gain.value())
        if self.camera_suivi is not None and isinstance(self.camera_suivi, CameraSimulee):
            self.camera_suivi.regler(exposition_ms=250.0, gain=500)
        if self.focuser is not None:
            try:
                pos_init = int(self.focuser.position())
                self.cible.setValue(pos_init)
                self._etat_materiel["focuser_pos"] = pos_init
            except Exception:
                pass
        elif self._focuser_muet_connexion:
            self.l_etat.setText("Focuser muet")
            if hasattr(self, "l_focus_rapide"):
                self.l_focus_rapide.setText("Focuser muet")
            self.statusBar().showMessage("Focuser muet", 6000)
        self.flux = Flux(self.camera, self.camera_suivi)
        self.flux.adc_actif = self.chk_adc.isChecked()
        self.flux.inverser = self.chk_af_sombre.isChecked()
        self.flux.image_prete.connect(self._afficher)
        self.flux.image_guide.connect(self._sur_image_guide)
        self.flux.start()
        if self.journal is not None:
            self.journal.completer_session(camera=type(self.camera).__name__, monture=type(self.monture).__name__,
                                           focuser=type(self.focuser).__name__ if self.focuser else "Aucun",
                                           roue=type(self.roue).__name__,
                                           mode_connexion=self.mode.currentText())
            self.journal.demarrer_moteurs(self.monture, self.focuser, passif=True)
            self._noter("connexion", self.mode.currentText())
        self._demarrer_interrogateur()
        self.bouton_connexion.setText("Déconnecter")
        mnt_txt = (f" · EQ5 sur {port_m}" if isinstance(self.monture, MontureLX200)
                   else f" · {self.monture.nom} (Alpaca)" if isinstance(self.monture, MontureAlpaca) else "")
        self.l_cible_statut.setText(f"En ligne — {self.cb_cible.currentText()}{mnt_txt}")
        self._synchroniser_listes_filtres()
        self.cb_bench_mode.setCurrentIndex(1 if isinstance(self.monture, (MontureLX200, MontureAlpaca)) else 0)
        self._activer(True)
        self._evenement_plugins("connexion", type(self.camera).__name__ if self.camera else None)
        self.bt_capture_distante.setEnabled(isinstance(self.camera, CameraAlpaca) and self.camera.capture_sur_place)
        self._appliquer_profil(self.cb_profil.currentIndex())

    def _demarrer_interrogateur(self, periode_s: float = 0.25, delai_muet_s: float = 2.0, delai_lecture_s: float = 0.25):
        """Lance le QThread d'interrogation matériel (1 lecture/tour par appareil, sans bloquer Qt)."""
        self._arreter_interrogateur()
        if self.monture is None and self.focuser is None:
            return
        self.interrogateur = InterrogateurMateriel(
            self.monture,
            self.focuser,
            periode_s=periode_s,
            delai_muet_s=delai_muet_s,
            delai_lecture_s=delai_lecture_s,
            journal=self.journal,
        )
        _garder_vivant(self.interrogateur)
        self.interrogateur.etat_pret.connect(self._appliquer_etat_materiel)
        self.interrogateur.start()

    def _arreter_interrogateur(self):
        if self.interrogateur is not None:
            self.interrogateur.arreter()
            if not self.interrogateur.wait(2000):
                self._garder_jusqua_la_fin(self.interrogateur)
            self.interrogateur = None

    def _garder_jusqua_la_fin(self, fil):
        """Un QThread détruit pendant qu'il tourne fait quitter tout le programme sans message : un fil encore
        bloqué (pose longue, caméra réseau lente) est gardé ici jusqu'à ce qu'il se termine vraiment."""
        if not hasattr(self, "_fils_en_fin"):
            self._fils_en_fin = []
        self._fils_en_fin.append(fil)
        fil.finished.connect(lambda f=fil: self._fils_en_fin.remove(f) if f in self._fils_en_fin else None)

    def _deconnecter(self):
        self._minuterie_distante.stop()
        self.bt_capture_distante.setEnabled(False)
        self.bt_capture_distante.setText("Vidéo SER sur le PC du télescope")
        self._arreter_interrogateur()
        self._etat_materiel = {}
        self._focuser_muet_connexion = False
        if self.journal is not None:
            self.journal.arreter_moteurs()
            self._noter("déconnexion")
        self.bt_suivi_actif.setChecked(False)
        if self.tache:
            self.tache.stop.set()
            if not self.tache.wait(5000):
                self._garder_jusqua_la_fin(self.tache)
        if self.flux:
            self.flux.actif = False
            if not self.flux.wait(2000):
                self._garder_jusqua_la_fin(self.flux)
        for o in (self.camera, self.camera_suivi, self.focuser, self.monture, self.roue):
            if o is not None:
                try:
                    o.fermer()
                except Exception:
                    pass
        self.focuser = self.camera = self.camera_suivi = self.monture = self.roue = self.gest_filtres = self.flux = None
        self.bouton_connexion.setText("Connecter")
        self.l_position.setText("—")
        self.l_cible_statut.setText("Hors ligne")
        self.voyants["Roue"].definir(False)
        self.g_guide.vider()
        self._activer(False)
        if EDITION_PUBLIQUE:
            self._masquer_hors_edition_publique()
        elif os.path.isfile(CHEMIN_PEC_DEFAUT) and self.guideur.charger_loi(CHEMIN_PEC_DEFAUT):
            self.l_guide.setText(f"Profil vis EQ5 chargé auto ({self.guideur.loi_suivi['modele']}) · Recaler la phase (4 min)")

    # ---------- Exposition / Mode exprès Pose longue ----------

    def _basculer_mode_capture(self, est_rapide: bool):
        self.pan_rapide.setVisible(est_rapide)
        self.pan_longue.setVisible(not est_rapide)
        if not self.camera:
            return
        if est_rapide:
            if self.expo.value() > 500.0:
                self.expo.setValue(8.0)
        else:
            self._on_expo_s_change(self.sp_pose_s.value())

    def _on_expo_ms_change(self, val_ms: float):
        if self.camera:
            self.camera.regler(exposition_ms=val_ms)
        if not self._maj_expo_lock and self.rb_longue.isChecked():
            self._maj_expo_lock = True
            self.sp_pose_s.setValue(max(0.5, min(300.0, val_ms / 1000.0)))
            self._maj_expo_lock = False

    def _on_expo_s_change(self, val_s: float):
        if not self._maj_expo_lock:
            self._maj_expo_lock = True
            self.expo.setValue(val_s * 1000.0)
            self._maj_expo_lock = False

    # ---------- Filtres personnalisés (CH4...) & Focuser ----------

    def _synchroniser_listes_filtres(self):
        if self.roue is not None and (getattr(self.roue, "slots_fixes", False) or isinstance(self.roue, RoueAlpaca)):
            noms = self.roue.filtres()
        else:
            noms = list(self.profils_filtres.keys())
        cur_f = self._filtre_actuel() or self.cb_filtre.currentText()
        cur_s = self.seq_filtre.currentText()
        self.cb_filtre.blockSignals(True)
        self.cb_filtre.clear()
        self.cb_filtre.addItems(noms)
        if cur_f in noms:
            self.cb_filtre.setCurrentText(cur_f)
        self.cb_filtre.blockSignals(False)

        self.seq_filtre.clear()
        self.seq_filtre.addItems(noms)
        if cur_s in noms:
            self.seq_filtre.setCurrentText(cur_s)
        actif = self.cb_filtre.currentText()
        self._on_select_filtre(actif)
        self._maj_boutons_roue(noms, actif)
        if hasattr(self, "raquette"):
            self.raquette.maj_filtres(noms, actif)
        if "Roue" in getattr(self, "voyants", {}):
            self.voyants["Roue"].definir(self.roue is not None, actif if self.roue is not None else "")

    def _maj_boutons_roue(self, noms: list[str], actif: str):
        for i, bt in enumerate(getattr(self, "boutons_roue", [])):
            if i < len(noms):
                bt.setText(f"{i + 1}: {noms[i]}")
                bt.setVisible(True)
                bt.blockSignals(True)
                bt.setChecked(noms[i] == actif)
                bt.blockSignals(False)
            else:
                bt.setVisible(False)

    def _on_select_filtre(self, nom: str):
        p = self.profils_filtres.get(nom)
        if p:
            self.sp_offset_filtre.setValue(p.offset_pas)

    def _selectionner_filtre_raquette(self, nom: str):
        self._appliquer_filtre(nom)

    def _origine_roue(self):
        if not self.roue:
            return
        try:
            self.roue.origine()
            noms = self.roue.filtres()
            nom_idx = self.roue.courant()
            nom = noms[nom_idx] if 0 <= nom_idx < len(noms) else ""
            if self.gest_filtres and nom:
                self.gest_filtres._dernier_nom = nom
            self._synchroniser_listes_filtres()
            self.l_filtre_info.setText(f"Mise à l'origine roue OK : {nom}")
            self._noter("roue", f"origine Hall OK ({nom})")
        except Exception as e:
            self.l_filtre_info.setText(f"Erreur origine roue : {e}")
            self._noter("incident", f"roue : {e}")

    def _ajouter_filtre_perso(self):
        nom = self.ed_nouveau_filtre.text().strip()
        if not nom:
            return
        off = self.sp_nouvel_offset.value()
        self.profils_filtres[nom] = ProfilFiltre(nom, off)
        if self.gest_filtres:
            self.gest_filtres.ajouter_filtre(nom, off)
        else:
            from .roue_filtres import sauver_profils_filtres
            sauver_profils_filtres(self.profils_filtres, CHEMIN_FILTRES_DEFAUT)
        self.ed_nouveau_filtre.clear()
        self._synchroniser_listes_filtres()
        self.cb_filtre.setCurrentText(nom)
        self.seq_filtre.setCurrentText(nom)
        self.l_filtre_info.setText(f"Filtre « {nom} » ajouté ({off:+d} pas) et disponible dans les séquences.")

    def _supprimer_filtre_perso(self):
        nom = self.cb_filtre.currentText()
        if len(self.profils_filtres) <= 1 or not nom:
            return
        self.profils_filtres.pop(nom, None)
        if self.gest_filtres:
            self.gest_filtres.supprimer_filtre(nom)
        self._synchroniser_listes_filtres()
        self.l_filtre_info.setText(f"Filtre « {nom} » supprimé.")

    def _pas(self, facteur: int):
        if self.focuser:
            self._focus_relatif(facteur * self.pas.value())

    def _appliquer_filtre(self, nom: str = None):
        if not self.gest_filtres:
            return
        if not isinstance(nom, str) or not nom:
            nom = self.cb_filtre.currentText()
        if not nom or nom not in self.gest_filtres.roue.filtres():
            return
        ancien = getattr(self.gest_filtres, "_dernier_nom", "") or ""
        if self.cb_filtre.currentText() != nom:
            self.cb_filtre.blockSignals(True)
            self.cb_filtre.setCurrentText(nom)
            self.cb_filtre.blockSignals(False)
            self._on_select_filtre(nom)
        self.gest_filtres.memoriser_offset(nom, self.sp_offset_filtre.value())
        if nom in self.profils_filtres:
            self.profils_filtres[nom].offset_pas = self.sp_offset_filtre.value()
        delta = self.gest_filtres.changer(nom, focuser=self.focuser)
        if self.journal is not None:
            pos_foc = self.focuser.position() if self.focuser is not None else None
            self.journal.changement_filtre(ancien, nom, delta, pos_foc)
        self._maj_boutons_roue(self.gest_filtres.roue.filtres(), nom)
        if hasattr(self, "raquette"):
            self.raquette.maj_filtres(self.gest_filtres.roue.filtres(), nom)
        if "Roue" in getattr(self, "voyants", {}):
            self.voyants["Roue"].definir(True, nom)
        extra = ""
        if self.chk_adapter_filtre.isChecked():
            reg = conseiller_reglages(self.cb_cible.currentText(), nom)
            self.expo.setValue(reg["exposition_ms"])
            self.gain.setValue(reg["gain"])
            extra = f" · expo {reg['exposition_ms']:.0f} ms, gain {reg['gain']}"
        self.l_filtre_info.setText(f"Filtre actif : {nom} (compensation {delta:+d} pas{extra})")

    def _temperature_camera_courante(self):
        lire_t = getattr(self.camera, "temperature_c", None)
        if lire_t is None:
            return None
        try:
            return lire_t() if callable(lire_t) else lire_t
        except Exception:
            return None

    def _definir_ref_filtre(self):
        if not self.gest_filtres or not self.focuser:
            return
        nom = self.cb_filtre.currentText()
        self._pos_ref_filtre = self.focuser.position()
        self.gest_filtres.definir_reference(nom, self._pos_ref_filtre, temperature_c=self._temperature_camera_courante())
        if nom in self.profils_filtres:
            self.profils_filtres[nom].offset_pas = 0
        self.sp_offset_filtre.setValue(0)
        self.l_filtre_info.setText(f"« {nom} » défini comme référence 0 pas (position focuser {self._pos_ref_filtre}).")

    def _memoriser_filtre(self):
        if self.gest_filtres and self.focuser:
            nom = self.cb_filtre.currentText()
            pos_cour = self.focuser.position()
            off = self.gest_filtres.apprendre_autofocus(nom, pos_cour, temperature_c=self._temperature_camera_courante())
            if off is None:
                self.l_filtre_info.setText(f"Écart « {nom} » non appris : {self.gest_filtres.dernier_refus_apprentissage}.")
                return
            if nom in self.profils_filtres:
                self.profils_filtres[nom].offset_pas = off
            self.sp_offset_filtre.setValue(off)
            if self.journal is not None:
                self.journal.decalage_appris(nom, off, pos_cour)
            self.l_filtre_info.setText(f"Écart « {nom} » mémorisé : {off:+d} pas vs référence.")

    def _prompt_filtre_bloquant(self, nom_filtre: str):
        ev = threading.Event()
        self._signal_filtre_manuel.emit(nom_filtre, ev)
        ev.wait()

    def _demander_filtre_manuel(self, nom_filtre: str, ev: threading.Event):
        QMessageBox.information(self, "Changement de filtre", f"Passe manuellement sur le filtre « {nom_filtre} », puis clique OK.")
        ev.set()

    def _basculer_inversion(self, actif):
        if getattr(self, "flux", None) is not None:
            self.flux.inverser = bool(actif)

    def _autofocus(self):
        if not self.camera or not self.focuser:
            return
        if self.tache:
            self.tache.stop.set()
            return
        self.flux.pause.set()
        reglages = dict(amplitude=self.amplitude.value(), pas=self.pas_af.value(), images=self.images.value())
        suivi_af = bool(self.chk_suivi_af.isChecked() and self.monture is not None)
        if suivi_af and self.guideur.matrice_inv is None:
            self.guideur.definir_calibration_manuelle(
                getattr(self.camera, "angle_cam_deg", 0.0),
                getattr(self.camera, "echelle_arcsec_px", 0.8),
            )
        ref_af = [None]

        def guider_pendant_af(im):
            z = zone_planete(im)
            if z is None:
                return
            c = centroide_planete(im, z)
            if c is None:
                return
            if ref_af[0] is None:
                ref_af[0] = c
                return
            dx, dy = c[0] - ref_af[0][0], c[1] - ref_af[0][1]
            self.guideur.corriger(self.monture, dx, dy)
            err_ra, err_dec = self.guideur.erreur_arcsec(dx, dy)
            self.g_guide.ajouter(err_ra, err_dec)

        ciel_profond = self._mode_ciel_profond()
        terrestre = bool(self.chk_af_terrestre.isChecked() and not ciel_profond)
        camera_af = self.camera

        def job(stop, emit):
            if ciel_profond:
                # Étoiles : HFR médian et courbe en V, mesurable même loin du foyer.
                return autofocus_etoiles(
                    self.focuser, self.camera, amplitude=reglages["amplitude"], pas=reglages["pas"],
                    poses=max(1, min(3, reglages["images"] // 4)),
                    rappel=lambda k, n, p, s, im: emit((k, n, p, s, im)), stop=stop)
            return autofocus_complet(
                self.focuser, camera_af,
                rappel=lambda k, n, p, s, im: emit((k, n, p, s, im)),
                stop=stop,
                guider_fn=guider_pendant_af if suivi_af and not terrestre else None,
                mesure_serie=tenengrad_serie if terrestre else None,
                **reglages,
            )

        self.points_af = []
        self.g_af.definir([])
        if self.journal is not None:
            self.journal.debut_autofocus("HFR étoiles" if ciel_profond else
                                         "Tenengrad image entière" if terrestre else "contraste disque",
                                         self._filtre_actuel())
        self.bouton_af.setText("Arrêter")
        self.l_af.setText("Balayage autofocus sur les étoiles (HFR)…" if ciel_profond else "Balayage autofocus…")
        self.tache = TacheTravail(job)
        self.tache.progression.connect(self._prog_af)
        self.tache.fini.connect(self._fin_af)
        self.tache.start()

    def _prog_af(self, payload):
        k, n, pos, score, im = payload
        if k == 1:
            self.points_af = []
        if score == score:
            self.points_af.append((pos, score))
        if self.journal is not None:
            self.journal.point_autofocus(pos, score)
        self.progres.setValue(int(100 * k / max(1, n)))
        self.g_af.definir(self.points_af)
        sans_zone = self._mode_ciel_profond() or self.chk_af_terrestre.isChecked()
        self._dessiner_frame(im, None if sans_zone else zone_planete(im), score if score == score else 0.0)

    def _fin_af(self, r):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        self.bouton_af.setText("Lancer l'autofocus")
        self.progres.setValue(0)
        if isinstance(r, Exception):
            self.l_af.setText(f"Erreur : {r}")
            self._humeur("fache", "autofocus")
            self._etape_suivante(False, f"autofocus : {r}")
            return
        if r.annule:
            self.l_af.setText("Autofocus arrêté.")
            self._etape_suivante(False, "autofocus arrêté")
            return
        if r.plat:
            self.l_af.setText("Aucun pic visible : rapproche la mise au point ou augmente l'amplitude.")
            self._humeur("fache", "autofocus sans pic")
            self._etape_suivante(False, "autofocus sans minimum")
            return
        courbe = []
        if r.courbe:
            a, b, c, p0, fond = r.courbe
            xs = np.linspace(min(p for p, _ in r.points), max(p for p, _ in r.points), 120)
            courbe = [(x, min(1.3 * max(v for _, v in r.points), fond + np.exp(a * (x - p0) ** 2 + b * (x - p0) + c))) for x in xs]
        self.g_af.definir(r.points, courbe, r.meilleur)
        self.l_af.setText(f"Meilleure position : {r.meilleur}")
        t_capteur = self._temperature_camera_courante()
        filtre_actif = self._filtre_actuel()
        if self.gest_filtres is not None and filtre_actif:
            off = self.gest_filtres.apprendre_autofocus(filtre_actif, r.meilleur, temperature_c=t_capteur)
            if off is not None:
                if filtre_actif in self.profils_filtres:
                    self.profils_filtres[filtre_actif].offset_pas = off
                if self.cb_filtre.currentText() == filtre_actif:
                    self.sp_offset_filtre.setValue(off)
                if self.journal is not None:
                    self.journal.decalage_appris(filtre_actif, off, r.meilleur)
        if t_capteur is not None:
            self.modele_thermique.ajouter(t_capteur, r.meilleur, self.cb_filtre.currentText())
            self.modele_thermique.sauver()
            self.chk_nuit_thermique.setToolTip("Appris à chaque autofocus réussi : " + self.modele_thermique.resume())
        self._humeur("heureux", f"mise au point à {r.meilleur}")
        if self.journal is not None:
            self.journal.fin_autofocus(r.meilleur, "au bord" if r.au_bord else "")
        self._etape_suivante(True)

    # ---------- Suivi EQ5, Astrométrie & Monture ----------

    def _maj_fov_calcule(self):
        cam = getattr(self, "camera", None)
        if cam is not None and not isinstance(cam, CameraSimulee):
            w, h = cam.largeur, cam.hauteur
        elif hasattr(self, "profils"):
            prof = self.profils[self.cb_profil.currentIndex()]
            w, h = prof.largeur_px // prof.binning, prof.hauteur_px // prof.binning
        else:
            w, h = 640, 480
        ech, fov = calculer_echantillonnage_et_fov(w, h, self.sp_focale.value(), self.sp_pixel.value())
        avert = " · Champ étroit (<0,35°) : 2e cam/retrait Barlow utile" if fov < 0.35 else " · Champ compatible Plate Solve"
        self.l_fov.setText(f"Optique réelle : {ech:.2f}\"/px · Champ {fov:.2f}°{avert}")

    def _choisir_ou_tester_astap(self):
        txt = self.ed_astap.text().strip()
        if not txt and not trouver_astap():
            chemin, _ = QFileDialog.getOpenFileName(self, "Localiser astap_cli / astap", "", "Exécutable (*.exe *)")
            if chemin:
                self.ed_astap.setText(chemin)
        self._maj_statut_astap()

    def _maj_statut_astap(self):
        exe = trouver_astap(self.ed_astap.text().strip() or None)
        if exe:
            self.l_astap.setText(f"ASTAP détecté : {exe}")
        else:
            self.l_astap.setText("ASTAP absent sur ce PC (la simu utilise son catalogue interne ; sur vrai ciel installe ASTAP + base D50).")

    def _maj_coord_cible(self, nom: str):
        ra, dec = coordonnees_cible(nom)
        self.l_coord_cible.setText(f"Éphémérides : RA {ra / 15.0:.3f}h  DEC {dec:+.2f}°")
        if hasattr(self, "sp_rot_h"):
            rot_map = {"jupiter": 9.93, "saturne": 10.66, "mars": 24.62, "lune": 655.7, "soleil": 609.1, "vénus": 2802.0}
            t_low = nom.lower()
            per = next((v for k, v in rot_map.items() if k in t_low), 9.93)
            self.sp_rot_h.setValue(per)
        if self.camera is not None:
            self.l_cible_statut.setText(f"En ligne — {nom}")
        if isinstance(self.camera, CameraSimulee):
            self.catalogue = generer_catalogue_local(ra, dec, rayon_deg=1.8, nb_etoiles=220, graine=42)
            self.camera.changer_cible(nom, ra, dec, self.catalogue)
            if self.monture is not None:
                self.monture.synchroniser(ra, dec)
        if isinstance(self.camera_suivi, CameraSimulee):
            self.camera_suivi.changer_cible(nom, ra, dec, self.catalogue)
        self._appliquer_mouvement_cible(nom)

    def _appliquer_mouvement_cible(self, nom: str):
        """Donne à la loi de suivi la vitesse de la cible par rapport aux étoiles (éphémérides)."""
        if not hasattr(self, "guideur"):
            return
        v_ra, v_dec = vitesse_apparente(nom)
        self.guideur.definir_mouvement_cible(nom, v_ra, v_dec)
        for cam in (self.camera, self.camera_suivi):
            if isinstance(cam, CameraSimulee):
                cam.definir_mouvement_propre(v_ra, v_dec)
        if hasattr(self, "l_coord_cible"):
            self.l_coord_cible.setText(self.l_coord_cible.text().split("  ·")[0]
                                       + f"  · mouvement {v_ra * 3600:+.0f}\"/h AD, {v_dec * 3600:+.0f}\"/h Déc")

    def _verifier_cible(self) -> bool:
        """Reconnaît la planète sur l'image et la compare à la cible choisie. Si ce n'est pas net,
        demande à l'utilisateur. Renvoie False s'il annule."""
        choisi = self.cb_cible.currentText()
        try:
            img = self.camera.image()
        except Exception:
            return True
        # La taille apparente n'a de sens qu'avec la vraie optique (le simulateur dessine tout à la même taille).
        echelle = None if isinstance(self.camera, CameraSimulee) else getattr(self.camera, "echelle_arcsec_px", None)
        r = identifier_planete(img, datetime.datetime.now(datetime.timezone.utc), echelle)
        nom = r["nom"]
        if nom == "Étoile" and choisi in CATALOGUE:
            nom = choisi
        if nom == choisi:
            self.l_guide.setText(f"Cible reconnue : {nom} ({r['confiance']:.0%} · {r['raison']})")
            return True
        noms = [self.cb_cible.itemText(i) for i in range(self.cb_cible.count())]
        if nom and nom in noms:
            rep_ = QMessageBox.question(
                self, "Cible",
                f"L'image ressemble à {nom} ({r['confiance']:.0%} · {r['raison']}).\n"
                f"La cible choisie est {choisi}.\n\nSuivre {nom} ?")
            if rep_ == QMessageBox.Yes:
                self.cb_cible.setCurrentText(nom)
            return True
        ordre = [n for n, _ in r.get("classement", []) if n in noms]
        options = ordre + [n for n in noms if n not in ordre]
        if choisi in options:
            options.remove(choisi)
        options.insert(0, choisi)
        indice = "\n".join(f"  {n} : {p:.0%}" for n, p in r.get("classement", [])[:3])
        texte = (f"Je ne reconnais pas la cible avec certitude ({r.get('raison', '')}).\n"
                 + (f"Le plus probable :\n{indice}\n" if indice else "") + "\nQuelle est la cible ?")
        choix, ok = QInputDialog.getItem(self, "Cible", texte, options, 0, False)
        if not ok:
            return False
        if choix != choisi:
            self.cb_cible.setCurrentText(choix)
        else:
            self._appliquer_mouvement_cible(choix)
        return True

    def _confirmer(self, titre: str, texte: str) -> bool:
        if os.environ.get("GRAVITON_SANS_DIALOGUE"):
            return True
        return QMessageBox.question(self, titre, texte) == QMessageBox.Yes

    def _goto_autorise(self, nom: str, ra: float, dec: float) -> bool:
        """Soleil et horizon. Sur la monture simulée, le vrai ciel du moment n'a pas de sens : simple avis."""
        lat, lon = (self.sp_lat.value(), self.sp_lon.value()) if hasattr(self, "sp_lat") else charger_site()
        verdict, raison = verifier_pointage(ra, dec, lat, lon)
        if isinstance(self.monture, MontureSimulee):
            if verdict != "ok":
                self.statusBar().showMessage(f"Simulation — sur le vrai ciel : {raison}", 8000)
            return True
        if verdict == "refus":
            self._noter("goto refusé", f"{nom} : {raison}")
            QMessageBox.warning(self, "GOTO refusé", f"{nom} : {raison}.")
            return False
        if verdict == "confirmer" and not self._confirmer("GOTO", f"{nom} : {raison}\n\nContinuer ?"):
            self._noter("goto annulé", f"{nom} : {raison}")
            return False
        return True

    def _goto_cible(self) -> bool:
        if not self._moteurs_prets():
            return False
        if self.monture:
            nom = self.cb_cible.currentText()
            ra, dec = coordonnees_cible(nom)
            if not self._goto_autorise(nom, ra, dec):
                return False
            self._noter("goto", f"{nom} AD {ra:.5f}° Déc {dec:+.5f}°")
            if isinstance(self.camera, CameraSimulee):
                if est_ciel_profond(nom):
                    # Champ dense comme le vrai ciel jusqu'à la magnitude 14-15 : de quoi guider et faire
                    # la mise au point sur les étoiles dans le petit champ du Mak.
                    self.catalogue = generer_catalogue_local(ra, dec, rayon_deg=1.0, nb_etoiles=3000, graine=42)
                else:
                    self.catalogue = generer_catalogue_local(ra, dec, rayon_deg=1.8, nb_etoiles=220, graine=42)
                self.camera.changer_cible(nom, ra, dec, self.catalogue)
            self.monture.aller_a(ra, dec)
            return True
        return False

    def _decaler_simu(self):
        if isinstance(self.monture, MontureSimulee):
            ra, dec = self.monture.position()
            self.monture.synchroniser(ra - 0.075, dec + 0.055)
            self.l_solve.setText("Monture simulée décalée hors champ (-4,5' AD, +3,3' DEC)")

    def _resoudre_et_centrer(self):
        if not self._moteurs_prets():
            return
        if not self.monture or not self.camera or self.tache:
            return
        ra_c, dec_c = coordonnees_cible(self.cb_cible.currentText())
        if not self._goto_autorise(self.cb_cible.currentText(), ra_c, dec_c):
            return
        self.flux.pause.set()
        utilise_cam2 = self.cb_mode_suivi.currentIndex() == 1 and self.camera_suivi is not None
        cam_solve = self.camera_suivi if utilise_cam2 else self.camera
        ech_calc, fov_calc = calculer_echantillonnage_et_fov(cam_solve.largeur, cam_solve.hauteur,
                                                            self.sp_focale.value(), self.sp_pixel.value())
        exe_astap = self.ed_astap.text().strip() or None
        self.l_solve.setText("Résolution astrométrique en cours…")

        def job(stop, emit):
            old_exp = getattr(cam_solve, "exposition_ms", 8.0)
            old_ech = getattr(cam_solve, "echelle_arcsec_px", 0.8)
            if isinstance(cam_solve, CameraSimulee):
                cam_solve.echelle_arcsec_px = 3.0
                cam_solve.regler(exposition_ms=140.0, gain=500)
                ech_eff, fov_eff = 3.0, 1.5
            else:
                ech_eff = 3.0 if utilise_cam2 else ech_calc
                fov_eff = 2.0 if utilise_cam2 else fov_calc
            try:
                return centrer_cible(
                    self.monture, cam_solve, ra_c, dec_c,
                    catalogue_etoiles=self.catalogue,
                    echelle_init_arcsec_px=ech_eff,
                    fov_deg=fov_eff,
                    executable_astap=exe_astap,
                    camera_disque=self.camera,
                    rappel=lambda k, n, r: emit((k, n, r)),
                )
            finally:
                if isinstance(cam_solve, CameraSimulee):
                    cam_solve.echelle_arcsec_px = old_ech
                    cam_solve.regler(exposition_ms=old_exp, gain=self.gain.value())

        self.tache = TacheTravail(job)
        self.tache.progression.connect(lambda p: self.l_solve.setText(f"Itération {p[0]}/{p[1]} : {'OK' if p[2].reussi else p[2].erreur}"))
        self.tache.fini.connect(self._fin_solve)
        self.tache.start()

    def _fin_solve(self, res):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        if isinstance(res, Exception):
            self.l_solve.setText(f"Erreur : {res}")
            self._humeur("fache", "résolution")
            self._etape_suivante(False, str(res))
        elif res and res.reussi:
            self.guidage_ref = None
            self.l_solve.setText(f"Centré ({res.methode}) : RA {res.ra_deg / 15.0:.3f}h, DEC {res.dec_deg:+.2f}°, {res.nb_inliers} étoiles")
            self._noter("résolution", f"{res.methode} AD {res.ra_deg:.5f}° Déc {res.dec_deg:+.5f}° {res.nb_inliers} étoiles")
            self._humeur("heureux", "centré")
            self._etape_suivante(True)
        else:
            self.l_solve.setText(res.erreur if res else "Échec de résolution")
            self._humeur("fache", "résolution ratée")
            self._noter("résolution", "échec")
            self._etape_suivante(False, "résolution astrométrique impossible")

    def _recentrer_disque_seul(self):
        if not self._moteurs_prets():
            return
        if not self.monture or not self.camera or self.tache:
            return
        ra_c, dec_c = coordonnees_cible(self.cb_cible.currentText())
        if not self._goto_autorise(self.cb_cible.currentText(), ra_c, dec_c):
            return
        self.flux.pause.set()
        ang = getattr(self.camera, "angle_cam_deg", 0.0)
        ech = getattr(self.camera, "echelle_arcsec_px", 0.8)

        def job(stop, emit):
            return recentrer_planete_direct(self.monture, self.camera, ra_c, dec_c, angle_deg=ang, echelle_arcsec_px=ech)

        self.tache = TacheTravail(job)
        self.tache.fini.connect(self._fin_recentrer)
        self.tache.start()

    def _fin_recentrer(self, ok):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        self.guidage_ref = None
        self.l_solve.setText("Disque planétaire centré sur la croix" if ok else "Aucune planète détectée à centrer")

    def _spirale_centrer(self):
        if not self._moteurs_prets():
            return
        if not self.monture or not self.camera or self.tache:
            return
        ra_c, dec_c = coordonnees_cible(self.cb_cible.currentText())
        if not self._goto_autorise(self.cb_cible.currentText(), ra_c, dec_c):
            return
        self.flux.pause.set()
        ang = getattr(self.camera, "angle_cam_deg", 0.0)
        ech = getattr(self.camera, "echelle_arcsec_px", 0.8)
        self.l_solve.setText("Recherche en spirale (sans démonter le train optique)…")

        def job(stop, emit):
            return rechercher_et_centrer_spirale(
                self.monture, self.camera, ra_c, dec_c,
                echelle_arcsec_px=ech, angle_deg=ang, anneaux_max=4,
                stop=stop, rappel=lambda i, n, sx, sy, vu: emit((i, n, sx, sy, vu)),
            )

        self.tache = TacheTravail(job)
        self.tache.progression.connect(lambda p: self.l_solve.setText(f"Spirale {p[0]}/{p[1]} ({p[2]:+d},{p[3]:+d}) — {'trouvée !' if p[4] else 'exploration…'}"))
        self.tache.fini.connect(self._fin_spirale)
        self.tache.start()

    def _fin_spirale(self, res):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        self.guidage_ref = None
        if isinstance(res, Exception):
            self.l_solve.setText(f"Erreur spirale : {res}")
            return
        ok, essais = res
        self.l_solve.setText(f"Planète retrouvée, centrée & EQ5 synchronisée ({essais} cases)" if ok else f"Introuvable après {essais} cases")

    def _changer_source_suivi(self, idx: int):
        self.guidage_ref = None
        self.guidage_ref_cam2 = None
        if idx == 1 and self.camera_suivi is None:
            self.l_guide.setText("Aucune 2e caméra ZWO détectée (reste sur suivi disque ou connecte une cam guide).")

    def _reinit_ref_guidage(self):
        self.guidage_ref = None
        self.guidage_ref_cam2 = None
        self.g_guide.vider()

    def _changer_suivi(self, idx: int):
        if self.monture:
            self.monture.suivi(["sidereal", "lunar", "off"][idx])

    def _raquette(self, ra_s: int, dec_s: int):
        if not self.monture:
            return
        i = self.cb_vitesse_m.currentIndex()
        mult = self.vitesses_m[i] if 0 <= i < len(self.vitesses_m) else 16.0
        self._commander_monture(lambda mnt, r=ra_s * mult, d=dec_s * mult: mnt.vitesse_manuelle(r, d),
                                cle_fusion="raquette")

    def _arreter_raquette(self):
        if self.monture is not None:
            self._commander_monture(lambda mnt: mnt.arreter(), cle_fusion="raquette", vider_file=True)

    def _maj_vitesses_monture(self):
        """Remplit les deux raquettes avec les vitesses que la monture fait vraiment, et la vitesse max."""
        m = self.monture
        vitesses = list(getattr(m, "VITESSES_MANUELLES", (1.0, 16.0, 64.0, 360.0)))
        if hasattr(self, "raquette"):
            self.raquette.maj_vitesses(vitesses)
            self.raquette.maj_vitesse_max(getattr(m, "vitesse_max", None))
        if vitesses != self.vitesses_m:
            ancienne = self.vitesses_m[self.cb_vitesse_m.currentIndex()] if self.cb_vitesse_m.currentIndex() >= 0 else 16.0
            self.vitesses_m = vitesses
            self.cb_vitesse_m.blockSignals(True)
            self.cb_vitesse_m.clear()
            for v in vitesses:
                self.cb_vitesse_m.addItem(f"{v:g}x" + (" (rapide)" if v == vitesses[-1] and len(vitesses) > 1 else ""))
            self.cb_vitesse_m.setCurrentIndex(min(range(len(vitesses)), key=lambda k: abs(vitesses[k] - ancienne)))
            self.cb_vitesse_m.blockSignals(False)
        vmax = getattr(m, "vitesse_max", None)
        self.l_vmax_m.setVisible(vmax is not None); self.sp_vmax_m.setVisible(vmax is not None)
        if vmax is not None:
            self.sp_vmax_m.blockSignals(True); self.sp_vmax_m.setValue(int(vmax)); self.sp_vmax_m.blockSignals(False)

    def _regler_vitesse_max(self, v: int):
        m = self.monture
        if m is None or not hasattr(m, "regler_vitesse_max"):
            return
        if not getattr(self, "_vmax_connecte", False):
            self._resultat_vitesse_max.connect(self._apres_regler_vitesse_max)
            self._vmax_connecte = True
        # Passe par l'interrogateur (pas de lecture série dans le fil Qt) ; le signal ramène la réponse.
        self._commander_monture(
            lambda mnt, val=int(v): mnt.regler_vitesse_max(val),
            cle_fusion="vitesse_max",
            rappel_ok=lambda lu: self._resultat_vitesse_max.emit(lu),
            rappel_erreur=lambda e: self._resultat_vitesse_max.emit(e),
        )

    def _apres_regler_vitesse_max(self, res):
        if isinstance(res, Exception):
            self.statusBar().showMessage(f"Monture : {res}", 5000)
        else:
            self.statusBar().showMessage(f"Vitesse max de la monture : {res}× sidéral", 5000)
        self._maj_vitesses_monture()

    def _calibrer_guideur(self):
        if not self._moteurs_prets():
            return
        if not self.monture or not self.camera or self.tache:
            return
        utilise_cam2 = self.cb_mode_suivi.currentIndex() == 1 and self.camera_suivi is not None
        cam_c = self.camera_suivi if utilise_cam2 else self.camera
        self.flux.pause.set()
        self.l_guide.setText("Calibration axes caméra…")

        def job(stop, emit):
            centre = CentreChamp(self._mode_ciel_profond())

            def det():
                c = centre(cam_c.image())
                if c is None:
                    raise RuntimeError("cible perdue pendant la calibration")
                return c

            return self.guideur.calibrer(self.monture, det, duree_impulsion_ms=450, attente_s=0.5)

        self.tache = TacheTravail(job)
        self.tache.fini.connect(self._fin_cal_guide)
        self.tache.start()

    def _fin_cal_guide(self, r):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        if isinstance(r, Exception):
            self.l_guide.setText(f"Échec calibration : {r}")
        else:
            self.l_guide.setText(f"Calibré ({r['arcsec_par_px']:.2f}\"/px, {r['angle_deg']:.1f}°)")

    def _apprendre_derive(self):
        if not self._moteurs_prets():
            return
        if not self.monture or not self.camera or self.tache:
            return
        if not self._verifier_cible():
            return
        self.flux.pause.set()
        durees = [10.0, 20.0, 30.0, 60.0, 120.0, PERIODE_VIS_EQ5_S, 2.0 * PERIODE_VIS_EQ5_S]
        duree_s = durees[self.cb_duree_derive.currentIndex()]
        simu = isinstance(self.monture, MontureSimulee)
        # Sur la vraie EQ5, la vis fait un tour en 598,4 s : il faut au moins un tour pour apprendre sa forme.
        per_vis = 60.0 if simu else PERIODE_VIS_EQ5_S
        cycles = None if simu else CYCLES_ELEC_NEMA17
        self.g_guide.vider()
        self.l_guide.setText(f"Apprentissage loi de suivi ({int(duree_s)} s sur 1 caméra)…")

        def job(stop, emit):
            centre = CentreChamp(self._mode_ciel_profond())

            def det():
                # Planète, Lune ou champ d'étoiles (ciel profond) : même apprentissage de la loi.
                return centre(self.camera.image())

            if self.guideur.matrice_inv is None:
                self.guideur.definir_calibration_manuelle(
                    getattr(self.camera, "angle_cam_deg", 0.0),
                    getattr(self.camera, "echelle_arcsec_px", 0.8),
                )
            return self.guideur.apprendre_derive(
                self.monture, det, duree_s=duree_s, intervalle_s=0.25, periode_vis_s=per_vis,
                neuronal=self.chk_neuronal.isChecked(), cycles_elec=cycles,
                maintenir_centre=True, sauver_chemin=CHEMIN_PEC_DEFAUT,
                stop=stop, rappel=lambda n, dx, dy, e_ra, e_dec: emit((n, dx, dy, e_ra, e_dec)),
            )

        self.tache = TacheTravail(job)
        self.tache.progression.connect(self._prog_derive)
        self.tache.fini.connect(self._fin_derive)
        self.tache.start()

    def _prog_derive(self, payload):
        n, dx, dy, e_ra, e_dec = payload
        self.g_guide.ajouter(e_ra, e_dec)
        self.l_guide.setText(f"Calibration vis EQ5 (cible maintenue centrée) : {n} pts · totale AD {e_ra:+.1f}\"")

    def _fin_derive(self, r):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        if isinstance(r, Exception):
            self.l_guide.setText(f"Échec apprentissage loi : {r}")
        else:
            sauv = " · Profil sauvé auto" if r.get("fiable") else ""
            self.l_guide.setText(
                f"{r['modele']} ({r['nb_points']} pts, R²={r['r2']:.2f}, écart max {r['max_excursion_px']:.1f} px{sauv})"
            )

    def _sauver_loi_pec(self):
        if not self.guideur.loi_suivi:
            self.l_guide.setText("Apprends d'abord une loi de suivi avant de la sauvegarder.")
            return
        self.guideur.sauver_loi(CHEMIN_PEC_DEFAUT)
        self.l_guide.setText(f"Loi PEC sauvegardée ({os.path.basename(CHEMIN_PEC_DEFAUT)})")

    def _charger_loi_pec(self):
        if not self.guideur.charger_loi(CHEMIN_PEC_DEFAUT):
            self.l_guide.setText("Aucune loi PEC enregistrée sur ce PC.")
            return
        if self.monture is not None:
            self.monture.definir_compensation(*self.guideur.predire_compensation_a())
        self.cb_mode_suivi.setCurrentIndex(2)
        loi = self.guideur.loi_suivi
        self.l_guide.setText(f"Loi PEC chargée : {loi['modele']} ({loi['nb_points']} pts) · clique « Recaler la phase » sur la cible (4 min).")

    def _resync_phase_pec(self):
        if not self._moteurs_prets():
            return
        if not self.monture or not self.camera or self.tache:
            return
        if not self.guideur.loi_suivi:
            self.l_guide.setText("Apprends ou charge d'abord une loi PEC avant de recaler la phase.")
            return
        self.flux.pause.set()
        self.l_guide.setText("Recalage de la phase de la vis et de la dérive locale (40 % d'un tour)…")

        def job(stop, emit):
            centre = CentreChamp(self._mode_ciel_profond())

            def det():
                # Planète, Lune ou champ d'étoiles (ciel profond) : même apprentissage de la loi.
                return centre(self.camera.image())

            if self.guideur.matrice_inv is None:
                self.guideur.definir_calibration_manuelle(
                    getattr(self.camera, "angle_cam_deg", 0.0),
                    getattr(self.camera, "echelle_arcsec_px", 0.8),
                )
            return self.guideur.resynchroniser_phase(
                self.monture, det, duree_s=None, intervalle_s=0.25,
                stop=stop, rappel=lambda n, dx, dy, e_ra, e_dec: emit((n, dx, dy, e_ra, e_dec)),
            )

        self.tache = TacheTravail(job)
        self.tache.progression.connect(self._prog_derive)
        self.tache.fini.connect(self._fin_resync_pec)
        self.tache.start()

    def _fin_resync_pec(self, r):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        if isinstance(r, Exception):
            self.l_guide.setText(f"Échec recalage phase : {r}")
        else:
            self.cb_mode_suivi.setCurrentIndex(2)
            self.l_guide.setText(
                f"Phase recalée (+{r['phase_s']:.1f} s, conf. {int(r.get('confiance', 0) * 100)} %, RMS {r['rms_res_arcsec']:.2f}\") · AD {r['v_ra_arcsec_s']:+.3f}\"/s"
            )

    def _basculer_guidage(self, actif: bool):
        self.g_guide.actif = bool(actif)
        self.bt_suivi_actif.setText("Suivi ACTIF (cliquer pour stopper)" if actif else "Activer le suivi")
        self.bt_suivi_actif.setObjectName("actif_vert" if actif else "principal")
        self.bt_suivi_actif.style().polish(self.bt_suivi_actif)
        if actif and self.guideur.matrice_inv is None:
            cam_c = self.camera_suivi if (self.cb_mode_suivi.currentIndex() == 1 and self.camera_suivi) else self.camera
            self.guideur.definir_calibration_manuelle(
                getattr(cam_c, "angle_cam_deg", 0.0),
                getattr(cam_c, "echelle_arcsec_px", 0.8),
            )
        self.guidage_ref = None
        self.guidage_ref_cam2 = None
        self._t_err_prec = time.monotonic()
        self._dernier_tc = None
        if actif and self.guideur.loi_suivi:
            # Le réseau et la loi continuent d'apprendre pendant tout le suivi prédictif.
            self.guideur.demarrer_adaptation()
        elif not actif:
            self.guideur.arreter_adaptation()
        if actif:
            self.g_guide.vider()
        else:
            self.l_guide.setText("Suivi en pause")

    def _traiter_echantillon_guidage(self, dx: float, dy: float):
        now = time.monotonic()
        err_ra, err_dec = self.guideur.erreur_arcsec(dx, dy)
        dt_g = now - getattr(self, "_t_err_prec", now)
        self._t_err_prec = now
        if self.cb_mode_suivi.currentIndex() == 2 and self.guideur.loi_suivi:
            if self.guideur._adapt is None:
                self.guideur.demarrer_adaptation()
            self.guideur.observer_suivi(err_ra, err_dec)
        self.g_guide.ajouter(err_ra, err_dec)
        self.guideur.derniere_impulsion = None
        self.guideur.corriger(self.monture, dx, dy)
        if self.journal is not None:
            loi = None
            if self.guideur.loi_suivi:
                try:
                    loi = self.guideur.predire_compensation_a()
                except Exception:
                    loi = None
            source = ["disque/étoiles", "caméra de guidage", "loi + caméra principale"][self.cb_mode_suivi.currentIndex()]
            self.journal.guidage(source, dx, dy, err_ra, err_dec, self.guideur.derniere_impulsion, loi)
        tot, r_ra, r_dec = self.g_guide.rms()
        etat = "Suivi BON" if tot <= 1.2 else ("Moyen" if tot <= 2.5 else "Dérive importante")
        self.l_guide.setText(f"{etat} · RMS {tot:.2f}\" (AD {r_ra:.2f}\" · DEC {r_dec:.2f}\")")

    def _sur_image_guide(self, img):
        if self.cb_mode_suivi.currentIndex() != 1 or not self.bt_suivi_actif.isChecked():
            return
        if not self.monture or self.monture.en_mouvement():
            return
        if self.guidage_ref_cam2 is None:
            self._centre_cam2 = CentreChamp(self._mode_ciel_profond())
        c = self._centre_cam2(img)
        if c is None:
            return
        if self.guidage_ref_cam2 is None:
            self.guidage_ref_cam2 = c
            return
        self._traiter_echantillon_guidage(c[0] - self.guidage_ref_cam2[0], c[1] - self.guidage_ref_cam2[1])

    def _basculer_adc(self, actif: bool):
        if self.flux:
            self.flux.adc_actif = actif

    def _regler_sim_adc(self, val: int):
        if isinstance(self.camera, CameraSimulee):
            self.camera.dispersion_adc = val / 10.0

    # ---------- Capture (SER + Pose Longue exprès) & Séquenceur ----------

    def _capturer_ser(self):
        if not self.camera:
            return
        if self.tache:
            self.tache.stop.set()
            return
        self.flux.pause.set()
        nb = self.sp_ser_frames.value()
        suivi_roi = self.chk_roi.isChecked()
        os.makedirs("captures", exist_ok=True)
        nom = datetime.datetime.now().strftime("captures/graviton_%Y%m%d_%H%M%S.ser")

        def job(stop, emit):
            # Même chemin que le séquenceur : fenêtre lue par la caméra elle-même (ZWO), qui suit la
            # planète, et reprise sur erreur caméra.
            seq = Sequenceur(self.camera, None, None, None, None, dossier_sortie="captures")
            seq.incident = lambda texte: self._noter("incident", texte)
            seq.seeing = Seeing()
            seq.retour = lambda type_, valeur: self._file_nuit.append((type_, valeur))
            et = EtapeSequence(nom="SER", filtre=self.cb_filtre.currentText() or "L", mode="ser", nb_poses=nb,
                               exposition_ms=self.expo.value(), gain=self.gain.value(), autofocus_debut=False,
                               roi_taille=self.roi_capture if suivi_roi else None, suivi_roi=suivi_roi,
                               empiler_apres=False)
            res = seq.executer([et], rappel=lambda i, n, k, tot, msg: emit((k, tot, msg)), stop=stop)
            return res.fichiers[0] if res.fichiers else nom

        self.bt_ser.setText("Arrêter capture")
        self.tache = TacheTravail(job)
        self.tache.progression.connect(lambda p: (
            self.prog_cap.setValue(int(100 * p[0] / max(1, p[1]))),
            self.l_cap_etat.setText(p[2]),
            self.l_seq.setText(p[2]),
        ))
        self.tache.fini.connect(self._fin_ser)
        self.tache.start()

    def _fin_ser(self, r):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        self.bt_ser.setText("Enregistrer .SER maintenant")
        self.prog_cap.setValue(0)
        if isinstance(r, Exception):
            txt = f"Erreur capture : {r}"
            self.l_cap_etat.setText(txt)
            self.l_seq.setText(txt)
        else:
            self.dernier_ser = r
            txt = f"Enregistré : {os.path.basename(r)}"
            self.l_cap_etat.setText(txt)
            self.l_seq.setText(txt)
            self.l_stack.setText(f"Prêt à empiler : {os.path.basename(r)}")

    def _capturer_poses_longues(self):
        if not self.camera:
            return
        if self.tache:
            self.tache.stop.set()
            return
        filtre_cur = self.cb_filtre.currentText() or "L"
        pose_s = self.sp_pose_s.value()
        nb_poses = self.sp_nb_longues.value()
        # Si 1 seule caméra + mode fractionné coché et pose > 10s : découpe en tranches de 10 s guidées entre poses
        if self.chk_fractionner_long.isChecked() and pose_s > 10.0:
            tranches = max(1, int(round(pose_s / 10.0)))
            nb_poses *= tranches
            pose_s = pose_s / tranches
            if self.guideur.matrice_inv is None:
                self.guideur.definir_calibration_manuelle(
                    getattr(self.camera, "angle_cam_deg", 0.0),
                    getattr(self.camera, "echelle_arcsec_px", 0.8),
                )
        et = EtapeSequence(
            nom=f"{self.cb_cible.currentText().split()[0]}_{int(round(pose_s))}s",
            filtre=filtre_cur,
            mode="fits",
            nb_poses=nb_poses,
            exposition_ms=pose_s * 1000.0,
            gain=self.gain.value(),
            autofocus_debut=False,
            refocus_toutes=self.sp_refocus_long.value(),
            dither_toutes=self.sp_dither_long.value(),
            empiler_apres=self.chk_stack_long.isChecked(),
        )
        self._demarrer_sequence([et], bouton=self.bt_lancer_longues, label_arret="Arrêter poses longues", label_normal="Lancer capture Pose Longue (.FITS)")

    def _on_seq_mode_change(self, idx: int):
        if idx == 0:
            self.seq_expo.setRange(0.1, 2000.0)
            self.seq_expo.setValue(8.0)
            self.seq_expo.setSuffix(" ms")
        else:
            self.seq_expo.setRange(0.5, 300.0)
            self.seq_expo.setValue(60.0)
            self.seq_expo.setSuffix(" s")

    def _rafraichir_table_seq(self):
        self.tab_seq.setRowCount(len(self.etapes_seq))
        for row, et in enumerate(self.etapes_seq):
            duree = f"{et.exposition_ms / 1000.0:g}s" if et.mode == "fits" else f"{et.exposition_ms:g}ms"
            vals = [et.filtre, et.mode.upper(), str(et.nb_poses), duree, str(et.refocus_toutes)]
            for col, txt in enumerate(vals):
                self.tab_seq.setItem(row, col, QTableWidgetItem(txt))

    def _ajouter_etape(self, et: EtapeSequence):
        self.etapes_seq.append(et)
        self._rafraichir_table_seq()

    def _etape_depuis_ui(self) -> EtapeSequence:
        mode = "ser" if self.seq_mode.currentIndex() == 0 else "fits"
        expo_ms = self.seq_expo.value() if mode == "ser" else self.seq_expo.value() * 1000.0
        return EtapeSequence(
            nom=f"{self.cb_cible.currentText().split()[0]}_{self.seq_filtre.currentText()}",
            filtre=self.seq_filtre.currentText(),
            mode=mode,
            nb_poses=self.seq_poses.value(),
            exposition_ms=expo_ms,
            gain=self.seq_gain.value(),
            refocus_toutes=self.seq_refocus.value(),
            dither_toutes=self.seq_dither.value(),
            suivi_roi=(mode == "ser"),
            roi_taille=self.roi_capture if mode == "ser" else None,
        )

    def _ajouter_etape_ui(self):
        self._ajouter_etape(self._etape_depuis_ui())

    def _suggerer_etape_ui(self):
        reg = conseiller_reglages(self.cb_cible.currentText(), self.seq_filtre.currentText())
        self.seq_mode.setCurrentIndex(0 if reg["mode"] == "ser" else 1)
        self.seq_expo.setValue(reg["exposition_ms"] if reg["mode"] == "ser" else reg["exposition_ms"] / 1000.0)
        self.seq_gain.setValue(reg["gain"])
        self.seq_poses.setValue(reg["nb_poses"])
        self.l_seq.setText(reg["conseil"])

    def _tester_etape_ui(self):
        if not self.camera or self.tache:
            return
        self.flux.pause.set()
        et = self._etape_depuis_ui()
        if et.exposition_ms > 2000.0 and isinstance(self.camera, CameraZWO):
            # En réel sur pose longue, vérifie sur 2 s max pour ne pas bloquer l'aperçu
            et_test = EtapeSequence(filtre=et.filtre, mode=et.mode, exposition_ms=min(et.exposition_ms, 2000.0), gain=et.gain)
        else:
            et_test = et
        try:
            img, diag = tester_apercu_etape(self.camera, et_test, focuser=self.focuser, gest_filtres=self.gest_filtres)
            self._dessiner_frame(img, zone_planete(img), diag["nettete"])
            self.l_seq.setText(
                f"Test {et.filtre} ({diag['verdict']}) : pic {diag['pic']:.0f}/255 · sat {diag['pct_sat']:.1f}% · netteté {diag['nettete']:.1f}"
            )
        finally:
            self.camera.regler(exposition_ms=self.expo.value(), gain=self.gain.value())
            if self.flux:
                self.flux.pause.clear()

    def _deplacer_etape(self, sens: int):
        row = self.tab_seq.currentRow()
        cible = row + sens
        if 0 <= row < len(self.etapes_seq) and 0 <= cible < len(self.etapes_seq):
            self.etapes_seq[row], self.etapes_seq[cible] = self.etapes_seq[cible], self.etapes_seq[row]
            self._rafraichir_table_seq()
            self.tab_seq.selectRow(cible)

    def _supprimer_etape(self):
        row = self.tab_seq.currentRow()
        if 0 <= row < len(self.etapes_seq):
            self.etapes_seq.pop(row)
            self._rafraichir_table_seq()

    def _preset_lrgb(self):
        for f in ("L", "R", "G", "B"):
            self._ajouter_etape(EtapeSequence(
                nom=f"Planete_{f}", filtre=f, mode="ser", nb_poses=100,
                exposition_ms=8.0, autofocus_debut=True, empiler_apres=True,
                suivi_roi=True, roi_taille=self.roi_capture,
            ))

    def _preset_planetaire(self):
        cible = self.cb_cible.currentText()
        dispo = self.roue.filtres() if self.roue is not None else list(self.profils_filtres.keys())
        flt_ch4 = "CH4 889 nm" if "CH4 889 nm" in dispo else "CH4"
        for et in construire_sequence_planetaire(
            cible,
            ("UV/IR-Cut", flt_ch4),
            profils=self.profils_filtres,
            roi_taille=self.roi_capture,
        ):
            self._ajouter_etape(et)

    def _preset_ch4(self):
        dispo = self.roue.filtres() if self.roue is not None else list(self.profils_filtres.keys())
        filtre_vis = "UV/IR-Cut" if "UV/IR-Cut" in dispo else ("L" if "L" in dispo else dispo[0])
        flt_ch4 = "CH4 889 nm" if "CH4 889 nm" in dispo else "CH4"
        cible = self.cb_cible.currentText()
        for et in construire_sequence_planetaire(
            cible,
            (filtre_vis, "IR685", flt_ch4),
            profils=self.profils_filtres,
            roi_taille=self.roi_capture,
        ):
            self._ajouter_etape(et)

    def _preset_120s(self):
        f_cur = self.seq_filtre.currentText() or "L"
        self._ajouter_etape(EtapeSequence(
            nom="PosesLongues_120s", filtre=f_cur, mode="fits",
            nb_poses=6, exposition_ms=120000.0, autofocus_debut=True,
            refocus_toutes=2, dither_toutes=2, empiler_apres=True,
        ))

    def _vider_seq(self):
        self.etapes_seq.clear()
        self._rafraichir_table_seq()

    def _camera_refroidie(self):
        return self.camera is not None and getattr(self.camera, "refroidie", False)

    def _refroidir(self):
        if not self._camera_refroidie():
            self.l_froid.setText("Cette caméra n'est pas refroidie (ou pas connectée).")
            return
        self.rampe = self.rampe or RampeRefroidissement(self.camera)
        self.camera.regler_refroidissement(True, anti_buee=self.chk_anti_buee.isChecked())
        self.rampe.refroidir(self.sp_consigne.value())
        self._noter("refroidissement", f"descente vers {self.sp_consigne.value()} °C")
        self._tic_froid()

    def _rechauffer(self):
        if not self._camera_refroidie() or self.rampe is None:
            return
        self.rampe.rechauffer()
        self._noter("refroidissement", "remontée avant arrêt")
        self._tic_froid()

    def _tic_froid(self):
        if not self._camera_refroidie():
            return
        try:
            if self.rampe is not None:
                self.rampe.tic()
                self.l_froid.setText(self.rampe.texte())
            else:
                e = self.camera.refroidissement()
                self.l_froid.setText(f"Capteur {e['temperature']:.1f} °C — refroidissement "
                                     f"{'en marche' if e['actif'] else 'arrêté'}")
        except Exception as ex:
            self.l_froid.setText(f"Refroidissement : {ex}")

    def _tester_moteurs(self):
        if self.monture is not None and not self._moteurs_prets():
            return
        if self.tache:
            self.l_test_moteurs.setText("Une autre tâche tourne : attendre qu'elle finisse.")
            return
        if self.monture is None and self.focuser is None:
            self.l_test_moteurs.setText("Connecter d'abord la monture ou le focuser.")
            return
        amplitude = self.sp_test_amplitude.value()
        monture, focuser = self.monture, self.focuser

        def job(stop, emit):
            return tester_moteurs(monture, focuser, amplitude, stop=stop, rappel=emit)

        self.bt_test_moteurs.setEnabled(False)
        self.l_test_moteurs.setText("Test en cours…")
        self.tache = TacheTravail(job)
        self.tache.progression.connect(lambda txt: self.l_test_moteurs.setText(txt))
        self.tache.fini.connect(self._fin_test_moteurs)
        self.tache.start()

    def _fin_test_moteurs(self, res):
        self.tache = None
        self.bt_test_moteurs.setEnabled(True)
        txt = f"Erreur : {res}" if isinstance(res, Exception) else resume_essai_moteurs(res)
        self.l_test_moteurs.setText(txt)
        reussi = not isinstance(res, Exception) and res and all(r.get("ok") for r in res)
        self._humeur("heureux" if reussi else "fache", "test des moteurs")
        self._noter("test moteurs", txt.replace(chr(10), " | "))

    def definir_fenetre_capture(self, largeur: int, hauteur: int):
        """Fenêtre de capture planétaire (lue par la caméra elle-même, centrée sur la planète)."""
        self.roi_capture = (max(64, largeur // 8 * 8), max(64, hauteur // 2 * 2))
        self._maj_libelle_roi()
        self._noter("capture", f"fenêtre {self.roi_capture[0]} × {self.roi_capture[1]}")

    def _maj_libelle_roi(self):
        w, h = self.roi_capture
        self.chk_roi.setText(langue.tr("Fenêtre centrée sur la planète") + f" ({w} × {h})")

    def _changer_langue(self, idx: int):
        langue.definir_langue("en" if idx == 1 else "fr")
        langue.appliquer(self)
        self._maj_libelle_roi()
        self._evenement_plugins("langue", langue.langue())
        self.l_profil.setText(langue.tr_resume(self.profils[self.cb_profil.currentIndex()].resume()))
        self._changer_page(self.navigation.currentRow())

    def _lire_reglages_mode(self) -> dict:
        """Ce que l'utilisateur a réglé dans un mode, pour le lui rendre quand il y revient."""
        d = {"etirement": self.cb_etirement.currentIndex(), "etoiles": self.chk_etoiles.isChecked()}
        for nom in ("gain", "expo", "sp_pose_s", "cb_mode_suivi", "chk_roi", "rb_longue"):
            w = getattr(self, nom, None)
            if w is not None:
                d[nom] = reglages_ui.lire_widget(w)
        return d

    def _poser_reglages_mode(self, mode: str):
        """Réglages du mode : ceux laissés la dernière fois, sinon ceux par défaut du mode."""
        memo = getattr(self, "_reglages_par_mode", {}).get(mode)
        r = REGLAGES_MODE[mode]
        cp = mode == "ciel_profond"
        defaut = {"etirement": 1 if r["etirement"] == "automatique" else 0, "etoiles": cp, "gain": int(r["gain"]),
                  "expo": r["apercu_ms"], "sp_pose_s": r["pose_ms"] / 1000.0,
                  # planétaire : guidage sur le disque, fenêtre qui suit la planète, vidéo SER
                  # ciel profond : suivi prédictif sur les étoiles (ou caméra de guidage), poses longues FITS
                  "cb_mode_suivi": None, "chk_roi": not cp, "rb_longue": cp}
        d = dict(defaut, **(memo or {}))
        self._maj_expo_lock = True
        self.cb_etirement.setCurrentIndex(int(d["etirement"]))
        self.chk_etoiles.setChecked(bool(d["etoiles"]))
        for nom in ("gain", "expo", "sp_pose_s", "chk_roi"):
            w = getattr(self, nom, None)
            if w is not None and d.get(nom) is not None:
                reglages_ui.ecrire_widget(w, d[nom])
        if hasattr(self, "cb_mode_suivi"):
            if d.get("cb_mode_suivi") is not None:
                reglages_ui.ecrire_widget(self.cb_mode_suivi, d["cb_mode_suivi"])
            else:
                self.cb_mode_suivi.setCurrentIndex(2 if cp else 0)
        if hasattr(self, "rb_longue"):
            (self.rb_longue if d.get("rb_longue") else self.rb_rapide).setChecked(True)
        self._maj_expo_lock = False

    def _gerer_profils(self, depuis_camera: bool = False):
        cam = self.camera if getattr(self.camera, "taille_pixel_um", None) else None
        d = DialogueProfils(self.profils, cam, self, nouveau_depuis_camera=depuis_camera)
        if d.exec() != QDialog.Accepted:
            return
        actuel = self.cb_profil.currentText()
        self.profils = d.profils
        sauver_profils(self.profils)
        self.cb_profil.blockSignals(True)
        self.cb_profil.clear()
        self.cb_profil.addItems([p.nom for p in self.profils])
        self.cb_profil.blockSignals(False)
        i = self.cb_profil.findText(actuel)
        self.cb_profil.setCurrentIndex(i if i >= 0 else len(self.profils) - 1)
        self._appliquer_profil(self.cb_profil.currentIndex())

    def _humeur_de_fond(self) -> str:
        if self.monture is None and self.camera is None:
            return "dodo"
        try:
            # état lu par l'interrogateur quand il tourne : pas de lecture série depuis l'interface
            if self.monture is not None and self._monture_en_mouvement_cache():
                return "surpris"
        except Exception:
            return "neutre"
        return "neutre"

    def _humeur(self, humeur: str, detail: str = "", duree_ms: int = 5000):
        if hasattr(self, "mascotte"):
            self.mascotte.signaler(humeur, duree_ms, detail)

    def _moteurs_prets(self) -> bool:
        """Une fois par connexion à une vraie monture : liste de vérifications avant le premier mouvement."""
        if (getattr(self, "_verif_moteurs_ok", False) or self.monture is None
                or isinstance(self.monture, MontureSimulee) or os.environ.get("GRAVITON_SANS_DIALOGUE")):
            return True
        if DialogueAvantMoteurs(self).exec() != QDialog.Accepted:
            self.statusBar().showMessage("Mouvement annulé : vérifications non faites", 6000)
            return False
        self._verif_moteurs_ok = True
        self._noter("monture", "vérifications avant moteurs faites")
        return True

    def _position_depart(self):
        if self.monture is None or isinstance(self.monture, MontureSimulee):
            return
        self.monture.position_depart(self.sp_lon.value())
        self._noter("monture", "position de départ")
        self.statusBar().showMessage("Monture en position de départ (contrepoids en bas, tube vers le pôle)", 8000)

    def _parquer(self, raison: str = ""):
        if not self._moteurs_prets():
            return
        if self.monture is None:
            return
        try:
            seule = self.monture.parquer(self.sp_lon.value())
        except Exception as e:
            self.statusBar().showMessage(f"Parcage impossible : {e}", 10000)
            return
        self._noter("monture", f"parcage {raison}".strip())
        self.statusBar().showMessage("Parcage en cours…", 8000)
        if seule:
            return
        essais = [0]

        def attendre():
            essais[0] += 1
            if self.monture is None:
                return
            if self.monture.en_mouvement() and essais[0] < 600:
                QTimer.singleShot(500, attendre)
            else:
                try:
                    self.monture.suivi("off")
                except Exception:
                    pass
                self.statusBar().showMessage("Monture parquée, suivi coupé", 8000)
        QTimer.singleShot(500, attendre)

    def _centrer_bloquant(self, ra, dec):
        """Résoudre et centrer sans l'interface, depuis la tâche de séquence (après un retournement)."""
        ech, fov = calculer_echantillonnage_et_fov(self.camera.largeur, self.camera.hauteur,
                                                   self.sp_focale.value(), self.sp_pixel.value())
        res = centrer_cible(self.monture, self.camera, ra, dec, catalogue_etoiles=self.catalogue,
                            echelle_init_arcsec_px=ech, fov_deg=fov,
                            executable_astap=self.ed_astap.text().strip() or None, recentrer_disque=False)
        self._noter("retournement", f"centrage {'réussi' if res and res.reussi else 'raté'}")
        return res

    def _ajouter_file(self):
        ligne = self.tb_cibles.currentRow()
        if ligne < 0:
            self.statusBar().showMessage("Choisis d'abord une cible dans le tableau", 5000)
            return
        nom, type_ = (self.tb_cibles.item(ligne, 0).data(langue.ROLE_FR) or self.tb_cibles.item(ligne, 0).text()), (self.tb_cibles.item(ligne, 1).data(langue.ROLE_FR) or self.tb_cibles.item(ligne, 1).text())
        if type_ in ("planète", "coordonnées"):
            self.statusBar().showMessage("La file sert au ciel profond (poses longues) : pas de planète", 6000)
            return
        self._file_nuit_cibles.append({
            "nom": nom, "pose_s": self.sp_nuit_pose.value(), "nb": self.sp_nuit_nb.value(),
            "dither": self.sp_nuit_dither.value(), "hfr": self.sp_nuit_hfr.value(),
        })
        self._maj_file()

    def _retirer_file(self):
        i = self.liste_file.currentRow()
        if 0 <= i < len(self._file_nuit_cibles):
            del self._file_nuit_cibles[i]
            self._maj_file()

    def _maj_file(self):
        if not hasattr(self, "liste_file"):
            return
        self.liste_file.clear()
        for k, c in enumerate(self._file_nuit_cibles, start=1):
            self.liste_file.addItem(f"{k}. {c['nom']} — {c['nb']} × {c['pose_s']:g} s")
        self.bt_lancer_file.setEnabled(bool(self._file_nuit_cibles) and not self._file_active)

    def _lancer_file(self):
        if not self._file_nuit_cibles or self.tache or not self.monture or not self.camera:
            return
        if not self._moteurs_prets():
            return
        self._file_active = True
        self._noter("nuit", f"file de {len(self._file_nuit_cibles)} cibles")
        self._cible_suivante()

    def _cible_suivante(self):
        if not self._file_active or not self._file_nuit_cibles or self.tache:
            self._file_active = False
            self._maj_file()
            return
        c = self._file_nuit_cibles.pop(0)
        self.sp_nuit_pose.setValue(c["pose_s"]); self.sp_nuit_nb.setValue(c["nb"])
        self.sp_nuit_dither.setValue(c["dither"]); self.sp_nuit_hfr.setValue(c["hfr"])
        self._maj_file()
        self._noter("nuit", f"cible suivante : {c['nom']}")
        self._lancer_nuit_cible(c["nom"])

    def _maj_suivi_nuit(self):
        file, self._file_nuit = self._file_nuit, []
        pile = None
        for type_, valeur in file:
            self._evenement_plugins({"qualite": "pose"}.get(type_, type_), valeur)
            if type_ == "qualite":
                k, n, q = valeur
                item = QListWidgetItem(f"Pose {k}/{n} : {q.texte()}")
                if q.note == "nuages":
                    item.setForeground(QColor("#ff8a65"))
                elif q.note == "floue":
                    item.setForeground(QColor("#ffd166"))
                self.liste_qualite.addItem(item)
                self.liste_qualite.scrollToBottom()
                self._noter("qualité", f"pose {k} : {q.texte()}")
            elif type_ == "pile":
                pile = valeur
            elif type_ == "seeing" and self.tache is not None:
                self.l_cap_etat.setText(f"Seeing : {valeur:.0f} / 100 (meilleure image de la capture = 100)")
        if pile is not None and pile[0] is not None:
            image, n = pile
            self.image_empilee = image
            self.bt_bascule_vue.setEnabled(True)
            self.l_seq.setText(f"Empilement en direct : {n} poses")
            if self.voir_resultat:
                self._maj_traitement()

    def _maj_calibration(self):
        self.l_calibration.setText(f"Maîtres : {self.calibration.resume()} (dossier {DOSSIER_MAITRES})")

    def _serie_calibration(self, type_, exposition_ms, suite):
        dossier = os.path.join("captures", "calibration",
                               datetime.datetime.now().strftime(f"{type_}_%Y%m%d_%H%M%S"))
        nb, gain, camera = self.sp_cal_nb.value(), self.gain.value(), self.camera
        self.flux.pause.set()
        self._cal_type, self._cal_suite = type_, suite

        def job(stop, emit):
            return capturer_calibration(camera, type_, nb, exposition_ms, gain, dossier, stop=stop,
                                        rappel=lambda k, n, m: emit(m))

        self.tache = TacheTravail(job)
        self.tache.progression.connect(self.l_calibration.setText)
        # Méthode de la fenêtre (et non fonction locale) : Qt l'exécute dans le fil de l'interface.
        self.tache.fini.connect(self._fin_serie_calibration)
        self.tache.start()

    def _fin_serie_calibration(self, r):
        self.tache = None
        self.flux.pause.clear()
        if isinstance(r, Exception):
            self.l_calibration.setText(f"Erreur : {r}")
            self._humeur("fache", self._cal_type)
            return
        self._cal_suite(r)

    def _faire_darks(self):
        if not self.camera or self.tache:
            return
        if not self._confirmer("Darks", "Bouche le tube (bouchon, rien ne doit entrer comme lumière), puis OK."):
            return
        expo = self.sp_nuit_pose.value() * 1000.0

        def suite(chemins):
            dark, hdr = maitre_dark(chemins)
            self.calibration.dark, self.calibration.hdr_dark = dark, hdr
            self.calibration.sauver(DOSSIER_MAITRES)
            self._maj_calibration()
            self.chk_calibration.setChecked(True)
            self._noter("calibration", f"maître dark : {len(chemins)} poses de {expo / 1000:g} s")
            self._humeur("heureux", "maître dark prêt")

        self._serie_calibration("dark", expo, suite)

    def _faire_flats(self):
        if not self.camera or self.tache:
            return
        if not self._confirmer("Flats", "Écran blanc ou ciel du crépuscule devant le tube, mise au point inchangée, puis OK."):
            return
        self.l_calibration.setText("Réglage du temps de pose des flats…")
        camera = self.camera
        self.flux.pause.set()

        def job(stop, emit):
            return exposition_flat(camera)

        self.tache = TacheTravail(job)
        self.tache.fini.connect(self._fin_reglage_flats)
        self.tache.start()

    def _fin_reglage_flats(self, t):
        self.tache = None
        if isinstance(t, Exception):
            self.flux.pause.clear()
            self.l_calibration.setText(f"Erreur : {t}")
            return

        def apres_flats(flats):
            if not self._confirmer("Darks de flat", "Rebouche le tube pour les darks de flat (même temps de pose), puis OK."):
                self._finir_flat(flats, [])
                return
            self._serie_calibration("dark_flat", t, lambda dflats: self._finir_flat(flats, dflats))

        self._serie_calibration("flat", t, apres_flats)

    def _finir_flat(self, flats, dflats):
        flat, hdr = maitre_flat(flats, dflats)
        self.calibration.flat, self.calibration.hdr_flat = flat, hdr
        self.calibration.sauver(DOSSIER_MAITRES)
        self._maj_calibration()
        self.chk_calibration.setChecked(True)
        self._noter("calibration", f"maître flat : {len(flats)} flats, {len(dflats)} darks de flat")
        self._humeur("heureux", "maître flat prêt")

    def _demarrer_sequence(self, etapes, bouton, label_arret, label_normal, arret=None, retournement=None):
        if not self._moteurs_prets():
            return
        self.flux.pause.set()
        reglage_af = dict(amplitude=self.amplitude.value(), pas=self.pas_af.value(), images=self.images.value())
        seq = Sequenceur(self.camera, self.focuser, self.monture, self.guideur, self.gest_filtres, dossier_sortie="captures")
        prof = self.profils[self.cb_profil.currentIndex()]
        seq.entete_commune = {
            "TELESCOP": prof.nom[:68], "FOCALLEN": float(prof.focale_mm), "APTDIA": float(prof.diametre_mm),
            "XPIXSZ": float(prof.pixel_um * prof.binning), "YPIXSZ": float(prof.pixel_um * prof.binning),
            "INSTRUME": str(getattr(self.camera, "nom", type(self.camera).__name__))[:68],
            "SWCREATE": "Graviton",
        }
        if self.journal is not None:
            seq.apres_pose = lambda chemin, im, k, n: self._noter("pose", f"{k}/{n} {os.path.basename(chemin)}")
        seq.condition_arret = arret
        if self.chk_calibration.isChecked() and not self.calibration.vide:
            seq.calibration = self.calibration
        # La séquence dépose ses résultats dans une file, lue par l'interface chaque seconde.
        seq.retour = lambda type_, valeur: self._file_nuit.append((type_, valeur))
        if prof.mode == "ciel_profond" and self.chk_nuit_direct.isChecked():
            seq.empilement_direct = EmpilementDirect()
        if prof.mode != "ciel_profond":
            seq.seeing = Seeing()
        if prof.mode == "ciel_profond" and self.chk_nuit_thermique.isChecked() and self.focuser is not None:
            seq.compensation_thermique = CompensateurThermique(self.modele_thermique, self.focuser, self.camera)
        seq.incident = lambda texte: self._noter("incident", texte)
        if retournement is not None:
            seq.retournement = retournement.appeler
        if prof.mode == "ciel_profond":
            seq.af_etoiles = True
            seq.exposition_af_ms = float(REGLAGES_MODE["ciel_profond"]["apercu_ms"])
        seq.cible = self.cb_cible.currentText()
        seq.journal = self.journal

        def job(stop, emit):
            journal_local = None
            if seq.journal is None and getattr(self, "chk_seq_journal", None) is not None and self.chk_seq_journal.isChecked():
                journal_local = JournalNuit(
                    seq.dossier_sortie,
                    infos={"cible": seq.cible, "roue": type(self.roue).__name__ if self.roue else ""},
                )
                seq.journal = journal_local
            try:
                return seq.executer(etapes, rappel=lambda i, n, k, tot, msg: emit((i, n, k, tot, msg)), stop=stop, reglage_af=reglage_af)
            finally:
                if journal_local is not None:
                    journal_local.fermer()

        bouton.setText(label_arret)
        self._btn_seq_actif = (bouton, label_normal)
        self.tache = TacheTravail(job)
        self.tache.progression.connect(self._prog_seq)
        self.tache.fini.connect(self._fin_seq)
        self.tache.start()

    def _lancer_sequence(self):
        if not self.camera or not self.etapes_seq:
            return
        if self.tache:
            self.tache.stop.set()
            return
        self._demarrer_sequence(list(self.etapes_seq), self.bt_lancer_seq, "Arrêter la séquence", "Lancer la séquence complète")

    def _prog_seq(self, payload):
        i, n, k, tot, msg = payload
        pct = int(100 * ((i - 1) + k / max(1, tot)) / max(1, n))
        txt = f"Étape {i}/{n} — {msg}"
        self.l_seq.setText(txt)
        self.l_cap_etat.setText(txt)
        self.prog_seq.setValue(pct)
        self.prog_cap.setValue(pct)

    def _fin_seq(self, r):
        self.tache = None
        try:
            self.modele_thermique.sauver()
        except OSError:
            pass
        if self.flux:
            self.flux.pause.clear()
        if hasattr(self, "_btn_seq_actif"):
            bt, txt = self._btn_seq_actif
            bt.setText(txt)
        self.prog_seq.setValue(0)
        self.prog_cap.setValue(0)
        if isinstance(r, Exception):
            self._file_active = False
            txt = f"Erreur séquence : {r}"
            self.l_seq.setText(txt)
            self.l_cap_etat.setText(txt)
            self._humeur("fache", "séquence", 15000)
            return
        if r.stacks:
            nom, st = r.stacks[-1]
            self.image_empilee = st.image if hasattr(st, "image") else st
            self.bt_bascule_vue.setEnabled(True)
            self.bt_bascule_vue.setChecked(True)
            self.voir_resultat = True
            self._maj_traitement()
            txt = f"Terminé ({len(r.fichiers)} fichiers, pile « {nom} » affichée)"
        else:
            txt = "Séquence arrêtée." if r.annulee else f"Terminé ({len(r.fichiers)} fichiers)"
        if getattr(r, "seeing", ""):
            txt += f" — {r.seeing}"
            self._noter("seeing", r.seeing)
        if getattr(r, "retournements", 0):
            txt += f" — {r.retournements} retournement(s) au méridien"
        if r.arret:
            txt += f" — arrêt automatique : {r.arret}"
            self._noter("arrêt", r.arret)
            if "aube" in r.arret:
                self._humeur("fatigue", "aube", 120000)
            elif "panne" in r.arret or "refus" in r.arret or "pas retourn" in r.arret:
                self._humeur("fache", r.arret, 60000)
            else:
                self._humeur("heureux", r.arret, 10000)
        elif not r.annulee:
            self._humeur("heureux", "séquence terminée", 10000)
        # File de cibles : cible trop basse, méridien ou poses terminées → la suivante ; aube, panne ou
        # arrêt demandé → fin de la file.
        en_file = getattr(self, "_file_active", False)
        fin_de_nuit = r.annulee or any(m in (r.arret or "") for m in ("aube", "panne", "refus", "pas retourn"))
        if en_file and not fin_de_nuit and self._file_nuit_cibles:
            txt += " — cible suivante de la file dans quelques secondes"
            QTimer.singleShot(3000, self._cible_suivante)
        else:
            self._file_active = False
            if (r.arret or (en_file and not r.annulee)) and self.monture is not None:
                if self.chk_nuit_parquer.isChecked() and not isinstance(self.monture, MontureSimulee):
                    self._parquer(r.arret or "fin de la file")
                else:
                    try:
                        self.monture.suivi("off")
                    except Exception:
                        pass
        self._maj_file()
        self._evenement_plugins("fin_sequence", r)
        self.l_seq.setText(txt)
        self.l_cap_etat.setText(txt)

    def _lancer_benchmark(self):
        if not self._moteurs_prets():
            return
        if not self.camera:
            return
        if self.tache:
            self.tache.stop.set()
            return
        self.flux.pause.set()
        rapide = self.cb_bench_mode.currentIndex() == 0
        cible = self.cb_cible.currentText()
        cfg = BenchmarkConfig(
            cible=cible,
            mode_rapide=rapide,
            nb_frames_ser=36 if rapide else 200,
            nb_poses_ch4=12 if rapide else 40,
            faire_autofocus=self.chk_bench_af.isChecked(),
            faire_suivi=self.chk_bench_pec.isChecked(),
            faire_pose_longue=self.chk_bench_pl.isChecked(),
            duree_pose_longue_s=float(self.sp_bench_pl_s.value()),
            faire_multibandes=self.chk_bench_mb.isChecked(),
            dossier_sortie="captures",
        )
        reg_af = dict(amplitude=self.amplitude.value(), pas=self.pas_af.value(), images=self.images.value())

        def job(stop, emit):
            return executer_benchmark_jupiter(
                self.camera, focuser=self.focuser, monture=self.monture,
                guideur=self.guideur, gest_filtres=self.gest_filtres,
                config=cfg, reglage_af=reg_af,
                rappel=lambda pct, msg: emit((pct, msg)), stop=stop,
            )

        self.bt_benchmark.setText("Arrêter le Benchmark")
        self.prog_bench.setValue(0)
        self.l_bench.setText("Lancement du benchmark complet…")
        self.tache = TacheTravail(job)
        self.tache.progression.connect(self._prog_benchmark)
        self.tache.fini.connect(self._fin_benchmark)
        self.tache.start()

    def _prog_benchmark(self, payload):
        pct, msg = payload
        self.prog_bench.setValue(max(0, min(100, int(pct))))
        self.l_bench.setText(msg)

    def _fin_benchmark(self, r):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        self.bt_benchmark.setText("Lancer Benchmark Jupiter (1 clic)")
        self.prog_bench.setValue(0)
        if isinstance(r, Exception):
            self.l_bench.setText(f"Erreur benchmark : {r}")
            return
        self._dernier_dossier_bench = r.dossier
        self.bt_ouvrir_bench.setEnabled(True)
        if r.annulee:
            self.l_bench.setText(f"Benchmark interrompu ({r.dossier}).")
            return

        mb = r.multibandes_stats
        if mb and mb.get("stacks"):
            for k in ("rgb", "ir", "ch4"):
                if mb["stacks"].get(k) is not None:
                    self.bandes_mb[k] = mb["stacks"][k].astype(np.float32)
            vis = mb.get("tomo_col") if mb.get("tomo_col") is not None else mb.get("hd_rgb")
            if vis is not None:
                self.image_empilee = vis
                self.bt_bascule_vue.setEnabled(True)
                self.bt_bascule_vue.setChecked(True)
                self.voir_resultat = True
                self._maj_traitement()

        sv = r.suivi_stats
        resume = []
        if r.focuser_stats:
            resume.append(f"AF Δ={r.focuser_stats['ecart_pas']} pas")
        if sv and sv.get("avec_pec_tc"):
            s0, s1 = sv["sans_pec"], sv["avec_pec_tc"]
            resume.append(f"AD {s0['rms_ra_arcsec']:.2f}\"→{s1['rms_ra_arcsec']:.2f}\" (-{sv['gain_rms_ra_pct']:.0f}%)")
        pl = r.pose_longue_stats
        if pl:
            resume.append(f"PL {pl['duree_s']:.0f}s Net {pl['nettete_sans_pec']:.1f}→{pl['nettete_avec_pec']:.1f}")
        if mb and mb.get("graviton_tomo3d_m42"):
            t = mb["graviton_tomo3d_m42"]
            resume.append(f"Tomo3D p95={t['altitude_p95']} k_IR={t['k_ir']} k_CH4={t['k_ch4']}")
        self._maj_onglet_science()
        self.l_bench.setText(f"Benchmark OK ({' · '.join(resume)}) → {r.dossier}")

    def _ouvrir_dossier_benchmark(self):
        if self._dernier_dossier_bench and os.path.isdir(self._dernier_dossier_bench):
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(self._dernier_dossier_bench)))

    def _ouvrir_labo(self):
        from graviton_planetaire.labo import FenetreLabo
        if self._fen_labo is None:
            self._fen_labo = FenetreLabo()
        self._fen_labo.show()
        self._fen_labo.raise_()

    # ---------- Mosaïque automatique ----------

    def _previs_mosaique(self):
        cols, lignes = self.sp_mos_cols.value(), self.sp_mos_lignes.value()
        rec = self.sp_mos_recouvr.value() / 100.0
        w = getattr(self.camera, "largeur", 640)
        h = getattr(self.camera, "hauteur", 480)
        ech = getattr(self.camera, "echelle_arcsec_px", 0.8)
        tot_w = w * (1.0 + (cols - 1) * (1.0 - rec)) * ech / 60.0
        tot_h = h * (1.0 + (lignes - 1) * (1.0 - rec)) * ech / 60.0
        self.l_mos.setText(f"Grille {cols}×{lignes} ({cols * lignes} tuiles) · Emprise estimée : {tot_w:.1f}' × {tot_h:.1f}'")

    def _lancer_mosaique(self):
        if not self._moteurs_prets():
            return
        if not self.camera or not self.monture:
            return
        if self.tache:
            self.tache.stop.set()
            return
        ra_c, dec_c = coordonnees_cible(self.cb_cible.currentText())
        if not self._goto_autorise(self.cb_cible.currentText(), ra_c, dec_c):
            return
        self.flux.pause.set()
        cols = self.sp_mos_cols.value()
        lignes = self.sp_mos_lignes.value()
        rec = self.sp_mos_recouvr.value() / 100.0
        nb_img = self.sp_mos_frames.value()
        garder = self.sp_mos_garder.value() / 100.0
        ech = getattr(self.camera, "echelle_arcsec_px", 0.8)
        ang = getattr(self.camera, "angle_cam_deg", 0.0)
        af = self.chk_mos_af.isChecked()
        reg_af = dict(amplitude=self.amplitude.value(), pas=self.pas_af.value(), images=self.images.value())
        stab = 0.05 if isinstance(self.camera, CameraSimulee) else 0.5

        def job(stop, emit):
            return executer_mosaique(
                self.camera, self.monture, ra_c, dec_c,
                cols=cols, lignes=lignes, chevauchement=rec,
                frames_par_tuile=nb_img, garder=garder,
                echelle_arcsec_px=ech, angle_cam_deg=ang,
                focuser=self.focuser, af_debut=af, reglage_af=reg_af,
                stabilisation_s=stab, dossier_sortie="captures",
                stop=stop, rappel=lambda i, n, m: emit((i, n, m)),
            )

        self.bt_mosaique.setText("Arrêter la mosaïque")
        self.tache = TacheTravail(job)
        self.tache.progression.connect(lambda p: (
            self.prog_mos.setValue(int(100 * p[0] / max(1, p[1]))),
            self.l_mos.setText(f"Tuile {p[0]}/{p[1]} — {p[2]}"),
        ))
        self.tache.fini.connect(self._fin_mosaique)
        self.tache.start()

    def _fin_mosaique(self, r):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        self.bt_mosaique.setText("Lancer mosaïque automatique (.SER + Multi-AP + Assemblage)")
        self.prog_mos.setValue(0)
        if isinstance(r, Exception):
            self.l_mos.setText(f"Erreur mosaïque : {r}")
            return
        self.image_empilee = r.image
        self.bt_bascule_vue.setEnabled(True)
        self.bt_bascule_vue.setChecked(True)
        self.voir_resultat = True
        self._maj_traitement()
        h, w = r.image.shape[:2]
        self.l_mos.setText(f"Mosaïque prête : {w}×{h} px ({r.cols}×{r.lignes} tuiles, {r.nb_paires_recalées} paires recalées FFT)")

    # ---------- Empilement & Ondelettes ----------

    def _ouvrir_ser(self):
        chemin, _ = QFileDialog.getOpenFileName(self, "Ouvrir une capture SER", "captures", "Vidéo astro (*.ser)")
        if chemin:
            self.dernier_ser = chemin
            self.l_stack.setText(f"Chargé : {os.path.basename(chemin)}")

    def _empiler_ser(self):
        if not self.dernier_ser or self.tache:
            return
        if self.flux:
            self.flux.pause.set()
        chemin = self.dernier_ser
        garder = self.sp_garder.value() / 100.0
        ap = int(self.cb_ap.currentText())
        driz = float(self.cb_drizzle.currentText())

        def job(stop, emit):
            # Relu depuis le disque : seules les meilleures images sont chargées en mémoire.
            return empiler_ser(chemin, garder=garder, taille_ap=ap, drizzle=driz,
                               progression=lambda k, n, m: emit((k, n, m)))

        self.tache = TacheTravail(job)
        self.tache.progression.connect(lambda p: (self.prog_stack.setValue(int(100 * p[0] / max(1, p[1]))), self.l_stack.setText(p[2])))
        self.tache.fini.connect(self._fin_stack)
        self.tache.start()

    def _fin_stack(self, r):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        self.prog_stack.setValue(0)
        if isinstance(r, Exception):
            self.l_stack.setText(f"Erreur empilement : {r}")
            return
        self.image_empilee = r.image
        self.bt_bascule_vue.setEnabled(True)
        self.bt_bascule_vue.setChecked(True)
        self.voir_resultat = True
        self._maj_traitement()
        self.l_stack.setText(f"Empilé : {r.nb_retenues}/{r.nb_entrees} frames · {r.nb_ap} AP · Drizzle {r.drizzle}×")

    def _maj_traitement(self):
        if self.image_empilee is None:
            return
        im = self.image_empilee
        if self.chk_align_rvb.isChecked() and im.ndim == 3:
            im = aligner_rvb(im)
        rl_it = self.sl_rl.value()
        if rl_it > 0:
            im = deconvoluer_richardson_lucy(im, sigma_psf=1.35, iterations=rl_it, protection_limbe=True)
        gains = tuple(s.value() / 100.0 for s in self.sl_ond)
        im = ondelettes(im, gains=gains, lissage_bruit=self.sl_bruit.value() / 10.0)
        im = ajuster_niveaux(im, gamma=self.sl_gamma.value() / 100.0, saturation=self.sl_sat.value() / 100.0)
        self.image_traitee = np.clip(im, 0, 255).astype(np.uint8)
        if self.voir_resultat:
            self._dessiner_frame(self.image_traitee, None, nettete(self.image_traitee))

    def _basculer_vue(self, checked: bool):
        self.voir_resultat = bool(checked and self.image_traitee is not None)
        if self.voir_resultat:
            self.bt_bascule_vue.setText("Revenir au direct")
            self._dessiner_frame(self.image_traitee, None, nettete(self.image_traitee))
        else:
            self.bt_bascule_vue.setText("Afficher image traitée")

    def _exporter_resultat(self):
        if self.image_traitee is None:
            return
        chemin, _ = QFileDialog.getSaveFileName(self, "Exporter l'image finale", "captures/graviton_final.png",
                                                "Images (*.png *.tiff *.fits)")
        if not chemin:
            return
        ext = os.path.splitext(chemin)[1].lower()
        if ext in (".fit", ".fits"):
            ecrire_fits(chemin, self.image_traitee, {"OBJECT": self.cb_cible.currentText()})
        else:
            out = cv2.cvtColor(self.image_traitee, cv2.COLOR_RGB2BGR) if self.image_traitee.ndim == 3 else self.image_traitee
            cv2.imwrite(chemin, out)

    def _assigner_bande(self, cle: str, charger_fichier: bool = False):
        if charger_fichier:
            chemin, _ = QFileDialog.getOpenFileName(self, f"Charger bande {cle.upper()}", "captures", "Images (*.fits *.fit *.png *.tiff *.tif)")
            if not chemin:
                return
            ext = os.path.splitext(chemin)[1].lower()
            if ext in (".fit", ".fits"):
                im, _ = lire_fits(chemin)
            else:
                brut = cv2.imread(chemin, cv2.IMREAD_UNCHANGED)
                if brut is None:
                    return
                im = cv2.cvtColor(brut, cv2.COLOR_BGR2RGB) if brut.ndim == 3 else brut
            nom = os.path.basename(chemin)
        else:
            im = self.image_traitee if self.image_traitee is not None else self.image_empilee
            if im is None:
                self.l_mb.setText("Aucune image empilée à assigner pour l'instant.")
                return
            nom = "pile active"

        self.bandes_mb[cle] = im.astype(np.float32)
        etiquette = {"rgb": "UV/IR-Cut", "ir": "IR685", "ch4": "CH4"}[cle]
        btn = {"rgb": self.bt_mb_rgb, "ir": self.bt_mb_ir, "ch4": self.bt_mb_ch4}[cle]
        btn.setText(f"{etiquette} : OK ({nom})")
        self.l_mb.setText(f"Bande {etiquette} assignée ({im.shape[1]}×{im.shape[0]}).")

    def _fusionner_multibandes_ui(self):
        if not any(v is not None for v in self.bandes_mb.values()):
            self.l_mb.setText("Assigne au moins une image UV/IR-Cut, IR685 ou CH4.")
            return
        modes = ["ir_rgb", "ch4_rehausse", "ch4_ir_rgb", "altitude_ch4", "tomo_3d_couleur", "tomo_3d_altitude"]
        mode = modes[self.cb_mode_mb.currentIndex()]
        dt_ir = self.sp_dt_ir.value()
        dt_ch4 = self.sp_dt_ch4.value()
        fused = fusionner_multibandes(
            img_rgb=self.bandes_mb["rgb"],
            img_ir=self.bandes_mb["ir"],
            img_ch4=self.bandes_mb["ch4"],
            mode=mode,
            poids_ir=self.sl_poids_ir.value() / 100.0,
            poids_ch4=self.sl_poids_ch4.value() / 100.0,
            dt_ir_min=dt_ir,
            dt_ch4_min=dt_ch4,
            periode_rot_h=self.sp_rot_h.value(),
            super_res=self.chk_super_res.isChecked(),
            relief_3d=self.sl_relief_3d.value() / 10.0,
            azimut_soleil=float(self.sp_azimut_3d.value()),
        )
        self.image_empilee = fused
        self.bt_bascule_vue.setEnabled(True)
        self.bt_bascule_vue.setChecked(True)
        self.voir_resultat = True
        self._maj_traitement()
        derot = f" · dérotation IR {dt_ir:+.1f}m / CH4 {dt_ch4:+.1f}m" if (abs(dt_ir) > 0.05 or abs(dt_ch4) > 0.05) else ""
        sr_txt = " · Super-Rés CH4" if (self.chk_super_res.isChecked() and self.bandes_mb["ch4"] is not None) else ""
        self.l_mb.setText(f"Fusion Multi-Bandes ({mode}) appliquée (FFT{sr_txt}{derot}).")

    # ---------- Affichage & Boucles ----------

    def _afficher(self, img, zone, score, m_adc):
        if self._mode_ciel_profond():
            zone = None
        if m_adc is not None:
            self.widget_adc.definir(m_adc)
        # Suivi sur le disque de la planète (caméra principale : modes 0 et 2)
        if self.bt_suivi_actif.isChecked() and self.cb_mode_suivi.currentIndex() in (0, 2) and self.monture and not self._monture_en_mouvement_cache():
            now = time.monotonic()
            if now - self.dernier_guide_t > 0.40:
                # Disque planétaire, ou champ d'étoiles en ciel profond.
                if self.guidage_ref is None:
                    self._centre_principal = CentreChamp(self._mode_ciel_profond())
                c = centroide_planete(img, zone) if zone is not None else self._centre_principal(img)
                if c is not None:
                    if self.guidage_ref is None:
                        self.guidage_ref = c
                    else:
                        self._traiter_echantillon_guidage(c[0] - self.guidage_ref[0], c[1] - self.guidage_ref[1])
                    self.dernier_guide_t = now
        if not self.voir_resultat:
            self._dessiner_frame(img, zone, score)
        if not self.tache:
            self.historique.append((time.monotonic() - self.t0, score))
            self.g_direct.definir(self.historique)

    def _dessiner_frame(self, img: np.ndarray, zone, score: float):
        brute = img
        if getattr(self, "cb_etirement", None) is not None and self.cb_etirement.currentIndex() == 1:
            img = etirer_auto(img)
        if getattr(self, "histogramme", None) is not None:
            self.histogramme.definir(img)
        etoiles_vues = None
        if getattr(self, "chk_etoiles", None) is not None and self.chk_etoiles.isChecked() and zone is None:
            etoiles_vues = detecter_etoiles(brute, 6.0, 40)
        if img.ndim == 3:
            h, w, _ = img.shape
            buf = np.ascontiguousarray(img)
            qimg = QImage(buf.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        else:
            h, w = img.shape
            buf = np.ascontiguousarray(img)
            qimg = QImage(buf.data, w, h, w, QImage.Format_Grayscale8).copy()

        zoom = self.cb_zoom.currentIndex() if hasattr(self, "cb_zoom") else 0
        if zoom == 0:
            pix = QPixmap.fromImage(qimg).scaled(self.vue.contentsRect().size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        else:
            # 100 % ou 200 % : on garde le centre de l'image (mise au point, guidage).
            k = 1 if zoom == 1 else 2
            cw, ch = self.vue.contentsRect().width() // k, self.vue.contentsRect().height() // k
            x0, y0 = max(0, (w - cw) // 2), max(0, (h - ch) // 2)
            pix = QPixmap.fromImage(qimg.copy(x0, y0, min(cw, w), min(ch, h))).scaled(
                min(cw, w) * k, min(ch, h) * k, Qt.KeepAspectRatio, Qt.FastTransformation)
            zone = None
        f = pix.width() / w if zoom == 0 else (1 if zoom == 1 else 2)
        p = QPainter(pix)
        if zone:
            p.setPen(QPen(QColor("#ffb347"), 1.2))
            x, y, zw, zh = zone
            p.drawRect(QRectF(x * f, y * f, zw * f, zh * f))
        if etoiles_vues and zoom == 0:
            p.setPen(QPen(QColor("#4ff2e0"), 1))
            for ex, ey, _ in etoiles_vues:
                p.drawEllipse(QPointF(ex * f, ey * f), 6, 6)
        p.setPen(QPen(QColor(255, 179, 71, 70), 1, Qt.DashLine))
        p.drawLine(QPointF(pix.width() / 2.0, 0), QPointF(pix.width() / 2.0, pix.height()))
        p.drawLine(QPointF(0, pix.height() / 2.0), QPointF(pix.width(), pix.height() / 2.0))
        p.end()
        self.vue.setPixmap(pix)
        self.l_nettete.setText(f"Netteté : {score:.2f}")
        if self.journal is not None and time.monotonic() - self._t_journal_img > 0.25:
            self._t_journal_img = time.monotonic()
            p = self.profils[self.cb_profil.currentIndex()]
            q = qualite_etoiles(brute) if p.mode == "ciel_profond" else {}
            hfr = hfr_etoiles(brute)[0] if p.mode == "ciel_profond" else None
            pos_f = self._position_focuser_cache()
            self.journal.image(self.cb_cible.currentText(), p.mode, self.expo.value(), self.gain.value(),
                               self._filtre_actuel(), pos_f, score, q.get("etoiles"),
                               q.get("fwhm_px"), p.echelle_arcsec_px, hfr, q.get("allongement"))
        if etoiles_vues is not None:
            q = qualite_etoiles(brute)
            if q["etoiles"]:
                echelle = self.profils[self.cb_profil.currentIndex()].echelle_arcsec_px
                self.l_etat_guidage.setText(f"Étoiles : {q['etoiles']} · FWHM {q['fwhm_px']:.1f} px "
                                            f"({q['fwhm_px'] * echelle:.1f}\") · allongement {q['allongement']:.2f}")

    def _appliquer_etat_materiel(self, etat: dict):
        """Reçoit l'état matériel depuis InterrogateurMateriel dans le fil Qt (0 appel série)."""
        if not isinstance(etat, dict):
            return
        self._etat_materiel = dict(etat)
        self._maj_etat()

    def _maj_etat(self):
        """Met à jour l'interface uniquement depuis le cache matériel (jamais d'appel série bloquant)."""
        etat = self._etat_materiel
        foc_muet = bool(etat.get("focuser_muet")) or (self.focuser is None and self._focuser_muet_connexion)
        mnt_muette = bool(etat.get("monture_muette"))

        if hasattr(self, "raquette"):
            self.raquette.actualiser(etat)
            self.voyants["Caméra"].definir(self.camera is not None, type(self.camera).__name__.replace("Camera", "") if self.camera else "")
            self.voyants["Monture"].definir(self.monture is not None and not mnt_muette, "muette" if mnt_muette else "")
            self.voyants["Focuser"].definir(self.focuser is not None and not foc_muet, "muet" if foc_muet else "")
            self.voyants["Roue"].definir(getattr(self, "roue", None) is not None)
            if foc_muet:
                self.l_focus_rapide.setText("Focuser muet")
            elif self.focuser is not None and etat.get("focuser_pos") is not None:
                self.l_focus_rapide.setText(f"Focuser : {int(etat['focuser_pos']):,}".replace(",", " "))
            if self.camera is not None:
                self.l_camera_rapide.setText(f"Pose {self.expo.value():g} ms · gain {self.gain.value()}")

        if foc_muet:
            self.l_etat.setText("Focuser muet")
        elif self.focuser is not None and etat.get("focuser_pos") is not None:
            pos = int(etat["focuser_pos"])
            bouge = bool(etat.get("focuser_en_mouvement", False))
            self.l_position.setText(f"{pos:,}".replace(",", " "))
            self.l_etat.setText("en mouvement" if bouge else "à l'arrêt")
            if etat.get("demande_af") and not self.tache:
                self._etat_materiel["demande_af"] = False
                self._autofocus()

        if self.monture is not None:
            if mnt_muette:
                self.l_coord_monture.setText("Monture muette")
            elif etat.get("ra_deg") is not None and etat.get("dec_deg") is not None:
                ra = float(etat["ra_deg"])
                dec = float(etat["dec_deg"])
                self.l_coord_monture.setText(f"Monture : RA {ra / 15.0:.3f}h  DEC {dec:+.2f}°")
                # Met à jour le taux :Tc# selon la courbe apprise uniquement s'il varie d'au moins 0,005"/s
                if self.bt_suivi_actif.isChecked() and self.cb_mode_suivi.currentIndex() == 2 and self.guideur.loi_suivi:
                    cra, cdec = self.guideur.predire_compensation_a()
                    ancien = getattr(self, "_dernier_tc", None)
                    if ancien is None or abs(cra - ancien[0]) >= 0.005 or abs(cdec - ancien[1]) >= 0.005:
                        self._dernier_tc = (cra, cdec)
                        self._commander_monture(
                            lambda mnt, r=cra, d=cdec: mnt.definir_compensation(r, d),
                            cle_fusion="compensation_tc",
                        )

    def changeEvent(self, e):
        # Fenêtre qui perd le focus (autre fenêtre, boîte de dialogue) pendant qu'on tient un bouton de la
        # raquette : on arrête le mouvement, son relâché risque de ne jamais arriver.
        if e.type() == QEvent.ActivationChange and not self.isActiveWindow() and hasattr(self, "raquette"):
            self.raquette.relacher_si_appuye()
        super().changeEvent(e)

    def closeEvent(self, e):
        self._deconnecter()
        if self.journal is not None:
            self.journal.fermer()
            self.journal = None
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    # Langue choisie au dernier lancement, dès l'animation de démarrage.
    langue.installer()
    if reglages_ui.lire().get("cb_langue") == "English":
        langue.definir_langue("en")
    app.setApplicationName("Graviton")
    icone = os.path.join(RESSOURCES, "icone.ico")
    if os.path.isfile(icone):
        app.setWindowIcon(QIcon(icone))
    # La fenêtre principale est préparée, cachée, avant l'animation : à la fin de celle-ci elle n'a plus
    # qu'à s'afficher, l'animation s'efface en fondu par-dessus au lieu de rester figée pendant la construction.
    f = Fenetre()
    # Réglages du dernier lancement (ports, profil, pose, nuit…), réécrits à la fermeture.
    reglages_ui.restaurer(f)
    langue.appliquer(f)
    app.aboutToQuit.connect(lambda: reglages_ui.sauver(f))
    if "--labo" in sys.argv:
        f.chk_journal.setChecked(True)

    if "--sans-intro" in sys.argv:
        f.showMaximized()
    else:
        intro = EcranDemarrage()
        intro.avant_fondu.connect(f.showMaximized)
        intro.lancer()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
