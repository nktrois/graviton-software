"""Graviton Lab : logiciel dédié d'essais modulaires, télémétrie moteur (:GS#/:GP#/:Tc#) et export rédaction."""

import json
import os
import sys
import threading

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QComboBox, QDoubleSpinBox, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter, QTabWidget,
    QVBoxLayout, QWidget,
)
import serial.tools.list_ports

from graviton_planetaire.app import Flux, Graphe, STYLE, TacheTravail
from graviton_planetaire.astrometrie import calculer_echantillonnage_et_fov
from graviton_planetaire.banc_essais import ConfigBanc, executer_banc_essais
from graviton_planetaire.camera import CameraSimulee, CameraZWO, generer_catalogue_local
from graviton_planetaire.ephemerides import coordonnees_cible
from graviton_planetaire.focuser import FocuserMoonlite, FocuserSimule
from graviton_planetaire.campagne import inventaire, rapport_rejeu, rejouer_mesures
from graviton_planetaire.monture import PERIODE_VIS_EQ5_S, Autoguideur, MontureLX200, MontureSimulee
from graviton_planetaire.roue_filtres import (
    CHEMIN_FILTRES_DEFAUT, GestFiltres, RoueFiltresManuelle, RoueFiltresSimulee,
    charger_profils_filtres,
)


def _img_vers_pixmap(img: np.ndarray, w_max: int, h_max: int) -> QPixmap:
    if img.ndim == 2:
        q = QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format_Grayscale8)
    else:
        rgb = np.ascontiguousarray(img)
        q = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(q).scaled(max(100, w_max), max(100, h_max), Qt.KeepAspectRatio, Qt.SmoothTransformation)


class FenetreLabo(QMainWindow):
    """Interface dédiée aux 5 bancs de validation matérielle et algorithmique Graviton."""

    _signal_filtre = Signal(str, object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Graviton Lab — Banc d'Essais Hardware, Télémétrie Moteurs & Lois Auto")
        self.resize(1540, 920)
        self.setStyleSheet(STYLE)

        self.focuser = None
        self.monture = None
        self.camera = None
        self.gest_filtres = None
        self.guideur = Autoguideur()
        self.flux = None
        self.tache = None
        self._dernier_res = None
        self._serie_tc = []
        self._serie_foc = []
        self._t0_live = None

        self._signal_filtre.connect(self._dialogue_filtre)
        self._construire_ui()
        self._maj_etat_boutons()
        self._maj_inventaire()

        self._timer_tel = QTimer(self)
        self._timer_tel.setInterval(300)
        self._timer_tel.timeout.connect(self._tic_telemetrie)

    def _construire_ui(self):
        racine = QWidget()
        self.setCentralWidget(racine)
        lay = QHBoxLayout(racine)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(470)
        panneau = QWidget()
        vp = QVBoxLayout(panneau)
        vp.setSpacing(8)
        scroll.setWidget(panneau)
        lay.addWidget(scroll)

        # ---- 0. Ce qu'il reste à mesurer pour les deux articles ----
        b_art = QGroupBox("0. Données pour les articles")
        va = QVBoxLayout(b_art)
        self.l_inventaire = QLabel("")
        self.l_inventaire.setTextFormat(Qt.RichText)
        self.l_inventaire.setWordWrap(True)
        va.addWidget(self.l_inventaire)
        self.bt_art_mat = QPushButton("Campagne article Matériel (focuser + monture)")
        self.bt_art_meth = QPushButton("Campagne article Méthode (suivi 2 tours + imagerie, ~1 h)")
        self.bt_rejeu = QPushButton("Rejouer des mesures enregistrées…")
        self.bt_art_mat.clicked.connect(lambda: self._lancer(["focuser", "cinematique"], article=True))
        self.bt_art_meth.clicked.connect(lambda: self._lancer(["pec", "multibandes"], article=True))
        self.bt_rejeu.clicked.connect(self._rejouer)
        for bt in (self.bt_art_mat, self.bt_art_meth, self.bt_rejeu):
            va.addWidget(bt)
        vp.addWidget(b_art)

        # ---- 1. Connexion modulaire par périphérique ----
        b_mat = QGroupBox("1. Connexion Matérielle Indépendante (Bureau ou Terrain)")
        gm = QGridLayout(b_mat)
        self.cb_foc_mode = QComboBox()
        self.cb_foc_mode.addItems(["Simulation Focuser", "ESP32 Moonlite (USB)", "Aucun"])
        self.cb_mnt_mode = QComboBox()
        self.cb_mnt_mode.addItems(["Simulation EQ5", "ESP32 LX200 (:GS#)", "Aucune"])
        self.cb_cam_mode = QComboBox()
        self.cb_cam_mode.addItems(["Simulation Caméra", "Caméra ZWO (ASI)", "Aucune"])
        self.cb_cible = QComboBox()
        self.cb_cible.addItems(["Jupiter", "Sirius", "Lune", "Saturne"])

        self.cb_port_foc = QComboBox()
        self.cb_port_mnt = QComboBox()
        self.ed_dll = QLineEdit("ASICamera2.dll")
        bt_ports = QPushButton("Ports")
        bt_ports.setFixedWidth(56)
        bt_ports.clicked.connect(self._rafraichir_ports)
        self._rafraichir_ports()

        self.sp_focale = QDoubleSpinBox(); self.sp_focale.setRange(100, 8000); self.sp_focale.setValue(1800); self.sp_focale.setSuffix(" mm")
        self.sp_pixel = QDoubleSpinBox(); self.sp_pixel.setRange(1.0, 15.0); self.sp_pixel.setValue(2.90); self.sp_pixel.setSuffix(" µm")
        self.sp_pvis = QDoubleSpinBox(); self.sp_pvis.setRange(12, 1200); self.sp_pvis.setValue(60.0); self.sp_pvis.setSuffix(" s")
        self.sp_pl_s = QSpinBox(); self.sp_pl_s.setRange(5, 360); self.sp_pl_s.setValue(12); self.sp_pl_s.setSuffix(" s")
        self.sp_passes_af = QSpinBox(); self.sp_passes_af.setRange(2, 6); self.sp_passes_af.setValue(3)
        self.sp_nb_ser = QSpinBox(); self.sp_nb_ser.setRange(10, 5000); self.sp_nb_ser.setValue(60); self.sp_nb_ser.setSuffix(" img")
        self.sp_nb_ch4 = QSpinBox(); self.sp_nb_ch4.setRange(5, 500); self.sp_nb_ch4.setValue(15); self.sp_nb_ch4.setSuffix(" img")
        self.chk_rapide = QCheckBox("Simu rapide"); self.chk_rapide.setChecked(True)
        self.chk_pl = QCheckBox("Inclure pose longue A/B"); self.chk_pl.setChecked(True)
        self.chk_refocus_filtre = QCheckBox("Refocus après filtre"); self.chk_refocus_filtre.setChecked(True)
        self.chk_confirm_filtres = QCheckBox("Popup filtre manuel"); self.chk_confirm_filtres.setChecked(True)

        self.cb_mnt_mode.currentIndexChanged.connect(self._sync_profil_temps)
        self.bt_co = QPushButton("Connecter le Banc")
        self.bt_co.setObjectName("principal")
        self.bt_co.clicked.connect(self._connecter)
        self.l_statut_co = QLabel("Hors ligne — Banc 5 (Algorithme pur) reste accessible.")
        self.l_statut_co.setObjectName("discret")
        self.l_statut_co.setWordWrap(True)

        gm.addWidget(QLabel("Focuser"), 0, 0); gm.addWidget(self.cb_foc_mode, 0, 1); gm.addWidget(self.cb_port_foc, 0, 2)
        gm.addWidget(QLabel("Monture"), 1, 0); gm.addWidget(self.cb_mnt_mode, 1, 1); gm.addWidget(self.cb_port_mnt, 1, 2)
        gm.addWidget(QLabel("Caméra"), 2, 0); gm.addWidget(self.cb_cam_mode, 2, 1); gm.addWidget(bt_ports, 2, 2)
        gm.addWidget(QLabel("Cible"), 3, 0); gm.addWidget(self.cb_cible, 3, 1); gm.addWidget(self.ed_dll, 3, 2)
        gm.addWidget(QLabel("Focale / Px"), 4, 0); gm.addWidget(self.sp_focale, 4, 1); gm.addWidget(self.sp_pixel, 4, 2)
        gm.addWidget(QLabel("Vis / PL (s)"), 5, 0); gm.addWidget(self.sp_pvis, 5, 1); gm.addWidget(self.sp_pl_s, 5, 2)
        gm.addWidget(QLabel("AF / Rapide"), 6, 0); gm.addWidget(self.sp_passes_af, 6, 1); gm.addWidget(self.chk_rapide, 6, 2)
        gm.addWidget(QLabel("SER / CH4"), 7, 0); gm.addWidget(self.sp_nb_ser, 7, 1); gm.addWidget(self.sp_nb_ch4, 7, 2)
        gm.addWidget(self.chk_refocus_filtre, 8, 0, 1, 2); gm.addWidget(self.chk_confirm_filtres, 8, 2)
        gm.addWidget(self.chk_pl, 9, 0, 1, 3)
        # Les réglages fins restent repliés : les campagnes « article » choisissent les bonnes durées.
        self.chk_avance = QCheckBox("Afficher les réglages avancés")
        gm.addWidget(self.chk_avance, 12, 0, 1, 3)
        self._avances = [self.sp_focale, self.sp_pixel, self.sp_pvis, self.sp_pl_s, self.sp_passes_af,
                         self.chk_rapide, self.sp_nb_ser, self.sp_nb_ch4, self.chk_refocus_filtre,
                         self.chk_confirm_filtres, self.chk_pl]
        for i in range(gm.count()):
            w = gm.itemAt(i).widget()
            r, _, _, _ = gm.getItemPosition(i)
            if isinstance(w, QLabel) and 4 <= r <= 7:
                self._avances.append(w)
        self.chk_avance.toggled.connect(lambda v: [w.setVisible(v) for w in self._avances])
        self.chk_avance.setChecked(False)
        for w in self._avances:
            w.setVisible(False)
        gm.addWidget(self.bt_co, 10, 0, 1, 3)
        gm.addWidget(self.l_statut_co, 11, 0, 1, 3)
        vp.addWidget(b_mat)

        # ---- 2. Protocoles modulaires ----
        b_proto = QGroupBox("2. Bancs Expérimentaux (Par Partie ou Tout Enchaîner)")
        vpr = QVBoxLayout(b_proto)
        self.bt_banc1 = QPushButton("Banc 1 · Focuser : Rampe + Jeu + Autofocus ×K")
        self.bt_banc2 = QPushButton("Banc 2 · Monture : Bus :GS# + Paliers :Tc# + Backlash")
        self.bt_banc3 = QPushButton("Banc 3 · Suivi : ReseauPEC + Re-sync + Pose Longue")
        self.bt_banc4 = QPushButton("Banc 4 · Imagerie : UV/IR + IR685 + CH4 → SR & Tomo3D")
        self.bt_banc5 = QPushButton("Banc 5 · Algorithme : Généralisation 3 Régimes (Hors-Astro)")
        self.bt_tout = QPushButton("Lancer Campagne Complète (1 → 5 + Dossier Article)")
        self.bt_tout.setObjectName("principal")
        self.bt_stop = QPushButton("Arrêter l'essai en cours")
        self.bt_stop.setObjectName("danger")
        self.bt_stop.setEnabled(False)
        self.bt_ouvrir = QPushButton("Ouvrir Dossier Campagne (CSV / JSON / LaTeX)")
        self.bt_ouvrir.setEnabled(False)

        self.bt_banc1.clicked.connect(lambda: self._lancer(["focuser"]))
        self.bt_banc2.clicked.connect(lambda: self._lancer(["cinematique"]))
        self.bt_banc3.clicked.connect(lambda: self._lancer(["pec"]))
        self.bt_banc4.clicked.connect(lambda: self._lancer(["multibandes"]))
        self.bt_banc5.clicked.connect(lambda: self._lancer(["generalisation"]))
        self.bt_tout.clicked.connect(lambda: self._lancer(["focuser", "cinematique", "pec", "multibandes", "generalisation"]))
        self.bt_stop.clicked.connect(self._arreter_tache)
        self.bt_ouvrir.clicked.connect(self._ouvrir_dossier)

        for bt in (self.bt_banc1, self.bt_banc2, self.bt_banc3, self.bt_banc4, self.bt_banc5,
                   self.bt_tout, self.bt_stop, self.bt_ouvrir):
            vpr.addWidget(bt)
        self.prog = QProgressBar()
        self.l_prog = QLabel("Prêt.")
        self.l_prog.setObjectName("discret")
        self.l_prog.setWordWrap(True)
        vpr.addWidget(self.prog)
        vpr.addWidget(self.l_prog)
        vp.addWidget(b_proto)

        # ---- 3. Boîte noire télémétrie en direct ----
        b_tel = QGroupBox("3. Boîte Noire Moteurs en Direct (:GS# / :Tc# / :GP#)")
        gt = QGridLayout(b_tel)
        self.l_tel_mnt = QLabel("Monture : —")
        self.l_tel_tc = QLabel("Loi :Tc# : —")
        self.l_tel_foc = QLabel("Focuser : —")
        self.l_tel_rtt = QLabel("Latence bus : —")
        for i, lb in enumerate((self.l_tel_mnt, self.l_tel_tc, self.l_tel_foc, self.l_tel_rtt)):
            lb.setFont(QFont("Consolas", 9))
            gt.addWidget(lb, i, 0)
        vp.addWidget(b_tel)
        vp.addStretch(1)

        # ---- Zone droite à 4 onglets scientifiques ----
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(lambda i: i == 1 and self._afficher_figure(self.cb_figures.currentIndex()))
        lay.addWidget(self.tabs, 1)

        # Onglet 1 : Live caméra + 2 courbes moteurs
        t_live = QWidget()
        vl = QVBoxLayout(t_live)
        self.vue_cam = QLabel("Connecte une caméra ou lance directement un banc hardware / algo")
        self.vue_cam.setAlignment(Qt.AlignCenter)
        self.vue_cam.setMinimumHeight(420)
        self.vue_cam.setStyleSheet("background: #05070a; border: 1px solid #242934; border-radius: 6px; color: #64748b;")
        vl.addWidget(self.vue_cam, 1)
        hg = QHBoxLayout()
        self.g_tc = Graphe("Compensation :Tc# RA (\"/s)")
        self.g_foc = Graphe("Position Focuser (pas)")
        hg.addWidget(self.g_tc, 1)
        hg.addWidget(self.g_foc, 1)
        vl.addLayout(hg)
        self.tabs.addTab(t_live, "Télémétrie & Live")

        # Onglet 2 : Planches & Figures article
        t_fig = QWidget()
        vf = QVBoxLayout(t_fig)
        hb_f = QHBoxLayout()
        self.cb_figures = QComboBox()
        self.cb_figures.currentIndexChanged.connect(self._afficher_figure)
        hb_f.addWidget(QLabel("Figure :"))
        hb_f.addWidget(self.cb_figures, 1)
        vf.addLayout(hb_f)
        self.l_figure = QLabel("Aucune figure générée pour l'instant.")
        self.l_figure.setAlignment(Qt.AlignCenter)
        self.l_figure.setStyleSheet("background: #080b10; border: 1px solid #242934; border-radius: 6px;")
        vf.addWidget(self.l_figure, 1)
        self.tabs.addTab(t_fig, "Planches & Figures")

        # Onglet 3 : Lois automatiques JSON + poids NN
        t_lois = QWidget()
        vlo = QVBoxLayout(t_lois)
        self.txt_lois = QPlainTextEdit()
        self.txt_lois.setReadOnly(True)
        self.txt_lois.setFont(QFont("Consolas", 9))
        vlo.addWidget(self.txt_lois)
        self.tabs.addTab(t_lois, "Lois Auto & Poids MLP")

        # Onglet 4 : Rapport Rédaction MD + Tableaux LaTeX
        t_red = QWidget()
        vr = QVBoxLayout(t_red)
        split = QSplitter(Qt.Vertical)
        self.txt_md = QPlainTextEdit(); self.txt_md.setReadOnly(True); self.txt_md.setFont(QFont("Consolas", 9))
        self.txt_tex = QPlainTextEdit(); self.txt_tex.setReadOnly(True); self.txt_tex.setFont(QFont("Consolas", 9))
        split.addWidget(self.txt_md)
        split.addWidget(self.txt_tex)
        vr.addWidget(split, 1)
        bt_cp = QPushButton("Copier Tableaux LaTeX dans le Presse-papiers")
        bt_cp.clicked.connect(lambda: QApplication.clipboard().setText(self.txt_tex.toPlainText()))
        vr.addWidget(bt_cp)
        self.tabs.addTab(t_red, "Rapport Rédaction & LaTeX")

    def _rafraichir_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()] or ["aucun port"]
        self.cb_port_foc.clear(); self.cb_port_foc.addItems(ports)
        self.cb_port_mnt.clear(); self.cb_port_mnt.addItems(ports)

    def _sync_profil_temps(self, idx: int):
        reel = idx == 1
        self.sp_pvis.setValue(PERIODE_VIS_EQ5_S if reel else 60.0)
        self.sp_pl_s.setValue(240 if reel else 12)
        self.sp_nb_ser.setValue(1000 if reel else 60)
        self.sp_nb_ch4.setValue(40 if reel else 15)
        self.chk_rapide.setChecked(not reel)

    def _dialogue_filtre(self, nom_filtre: str, ev: threading.Event):
        nb = self.sp_nb_ch4.value() if "CH4" in nom_filtre.upper() else self.sp_nb_ser.value()
        raf = " + refocus auto" if self.chk_refocus_filtre.isChecked() else ""
        QMessageBox.information(
            self,
            f"Filtre requis : {nom_filtre}",
            f"Place (ou vérifie) le filtre {nom_filtre} dans ton porte-filtre manuel.\n\n"
            f"Action suivante après OK : décalage focus{raf} + acquisition de {nb} images.",
        )
        ev.set()

    def _prompt_filtre(self, nom_filtre: str):
        if not self.chk_confirm_filtres.isChecked():
            return
        ev = threading.Event()
        self._signal_filtre.emit(nom_filtre, ev)
        ev.wait()

    def _connecter(self):
        if self.focuser or self.monture or self.camera:
            self._deconnecter()
            return
        try:
            m_foc = self.cb_foc_mode.currentIndex()
            m_mnt = self.cb_mnt_mode.currentIndex()
            m_cam = self.cb_cam_mode.currentIndex()
            cible = self.cb_cible.currentText()
            ra_c, dec_c = coordonnees_cible(cible)

            if m_foc == 0:
                self.focuser = FocuserSimule(20200)
            elif m_foc == 1:
                self.focuser = FocuserMoonlite(self.cb_port_foc.currentText())

            if m_mnt == 0:
                self.monture = MontureSimulee(
                    ra_deg=ra_c, dec_deg=dec_c, amplitude_ep_arcsec=5.5,
                    harmoniques_ep=((2.0, 1.4, 0.4), (3.0, 0.7, -0.3)),
                    periode_vis_s=self.sp_pvis.value(), derive_ra_arcsec_s=0.65, derive_dec_arcsec_s=-0.18,
                )
            elif m_mnt == 1:
                self.monture = MontureLX200(self.cb_port_mnt.currentText())
                if m_cam == 0:
                    self.monture.synchroniser(ra_c, dec_c)

            profils = charger_profils_filtres(CHEMIN_FILTRES_DEFAUT)
            if m_cam == 0:
                cat = generer_catalogue_local(ra_c, dec_c, rayon_deg=0.45, nb_etoiles=280, graine=42)
                foc_ref = self.focuser or FocuserSimule(21350)
                self.camera = CameraSimulee(
                    foc_ref, meilleur=21350, seeing=0.55, graine=7, couleur=True,
                    monture=self.monture, cible_ra_deg=ra_c, cible_dec_deg=dec_c,
                    echelle_arcsec_px=0.8, angle_cam_deg=18.0, catalogue_etoiles=cat, cible=cible,
                )
                roue = RoueFiltresSimulee(
                    list(profils.keys()), camera=self.camera,
                    offsets={n: p.offset_pas for n, p in profils.items()},
                    demander_callback=self._prompt_filtre,
                )
                self.gest_filtres = GestFiltres(roue, profils, CHEMIN_FILTRES_DEFAUT)
            elif m_cam == 1:
                self.camera = CameraZWO(self.ed_dll.text(), couleur=True)
                roue = RoueFiltresManuelle(noms=list(profils.keys()), demander_callback=self._prompt_filtre)
                self.gest_filtres = GestFiltres(roue, profils, CHEMIN_FILTRES_DEFAUT)

            ech_txt = ""
            if self.camera is not None:
                ech, _ = calculer_echantillonnage_et_fov(640, 480, self.sp_focale.value(), self.sp_pixel.value())
                ech_txt = f" · {ech:.2f}\"/px"
                self.flux = Flux(self.camera)
                self.flux.image_prete.connect(self._maj_live_image)
                self.flux.start()
            self.l_statut_co.setText(
                f"Connecté{ech_txt} · Foc={type(self.focuser).__name__ if self.focuser else 'Non'} · "
                f"Mnt={type(self.monture).__name__ if self.monture else 'Non'} · "
                f"Cam={type(self.camera).__name__ if self.camera else 'Non'}"
            )
            self.bt_co.setText("Déconnecter le Banc")
            self._t0_live = None
            self._serie_tc.clear()
            self._serie_foc.clear()
            self._timer_tel.start()
        except Exception as e:
            self._deconnecter()
            QMessageBox.warning(self, "Connexion impossible", str(e))
        self._maj_etat_boutons()

    def _deconnecter(self):
        self._timer_tel.stop()
        if self.flux:
            self.flux.actif = False
            self.flux.wait(1500)
            self.flux = None
        for dev in (self.camera, self.monture, self.focuser):
            if dev is not None:
                try:
                    dev.fermer()
                except Exception:
                    pass
        self.camera = self.monture = self.focuser = self.gest_filtres = None
        self.bt_co.setText("Connecter le Banc")
        self.l_statut_co.setText("Hors ligne — Banc 5 (Algorithme pur) reste accessible.")
        self._maj_etat_boutons()

    def _maj_etat_boutons(self):
        occupe = self.tache is not None
        self.bt_banc1.setEnabled(not occupe and self.focuser is not None)
        self.bt_banc2.setEnabled(not occupe and self.monture is not None)
        self.bt_banc3.setEnabled(not occupe and self.monture is not None and self.camera is not None)
        self.bt_banc4.setEnabled(not occupe and self.camera is not None)
        self.bt_banc5.setEnabled(not occupe)
        self.bt_tout.setEnabled(not occupe and (self.focuser is not None or self.monture is not None or self.camera is not None))
        self.bt_stop.setEnabled(occupe)
        self.bt_art_mat.setEnabled(not occupe and (self.focuser is not None or self.monture is not None))
        self.bt_art_meth.setEnabled(not occupe and self.monture is not None and self.camera is not None)
        self.bt_rejeu.setEnabled(not occupe)

    def _maj_live_image(self, img, zone, score, _adc):
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
        if zone:
            x0, y0, x1, y1 = zone
            cv2.rectangle(vis, (x0, y0), (x1, y1), (78, 180, 240), 1)
        self.vue_cam.setPixmap(_img_vers_pixmap(vis, self.vue_cam.width(), self.vue_cam.height()))

    def _tic_telemetrie(self):
        import time as _t
        if self._t0_live is None:
            self._t0_live = _t.monotonic()
        t_rel = round(_t.monotonic() - self._t0_live, 2)
        if self.monture is not None:
            try:
                tm = self.monture.telemetrie()
                self.l_tel_mnt.setText(f"Monture : stepRA={tm['step_ra']}  stepDEC={tm['step_dec']}")
                self.l_tel_tc.setText(f"Loi :Tc# : RA={tm['comp_ra_as']:+.3f}\"/s  DEC={tm['comp_dec_as']:+.3f}\"/s")
                self.l_tel_rtt.setText(f"Latence bus : :GS#={tm['rtt_ms']:.2f} ms")
                self._serie_tc.append((t_rel, float(tm["comp_ra_as"])))
                self._serie_tc = self._serie_tc[-240:]
                self.g_tc.definir(self._serie_tc)
            except Exception:
                pass
        if self.focuser is not None:
            try:
                tf = self.focuser.telemetrie()
                self.l_tel_foc.setText(f"Focuser : pos={tf['pos']}  cible={tf['cible']}  rtt={tf['rtt_ms']:.1f}ms")
                self._serie_foc.append((t_rel, float(tf["pos"])))
                self._serie_foc = self._serie_foc[-240:]
                self.g_foc.definir(self._serie_foc)
            except Exception:
                pass

    def _maj_inventaire(self):
        couleurs = {"materiel": ("#5fe182", "mesuré sur le matériel"), "simulation": ("#ffb347", "simulation seulement"),
                    "manquant": ("#64748b", "à faire")}
        lignes = []
        for article in ("Matériel", "Méthode"):
            lignes.append(f"<b>Article {article}</b>")
            for b in inventaire("captures"):
                if b["article"] != article:
                    continue
                c, txt = couleurs[b["statut"]]
                lignes.append(f"&nbsp;&nbsp;<span style='color:{c}'>●</span> {b['titre']} — <i>{txt}</i>")
        self.l_inventaire.setText("<br>".join(lignes))

    def _rejouer(self):
        chemin, _ = QFileDialog.getOpenFileName(self, "Mesures d'apprentissage enregistrées", "captures",
                                                "Mesures (mesures_apprentissage.csv *.csv)")
        if not chemin:
            return
        try:
            res = rejouer_mesures(chemin)
        except Exception as e:
            self.l_prog.setText(f"Rejeu impossible : {e}")
            return
        self.txt_md.setPlainText(rapport_rejeu(res))
        self.tabs.setCurrentIndex(3)
        self.l_prog.setText(f"Rejeu de {os.path.basename(os.path.dirname(chemin))} terminé.")

    def _lancer(self, parties: list[str], article: bool = False):
        if self.tache:
            return
        if self.flux:
            self.flux.pause.set()
        cfg = ConfigBanc(
            cible=self.cb_cible.currentText(),
            mode_rapide=self.chk_rapide.isChecked(),
            periode_vis_s=float(self.sp_pvis.value()),
            nb_passes_af=int(self.sp_passes_af.value()),
            faire_pose_longue=self.chk_pl.isChecked(),
            duree_pose_longue_s=float(self.sp_pl_s.value()),
            nb_frames_ser=int(self.sp_nb_ser.value()),
            nb_frames_ir=int(self.sp_nb_ser.value()),
            nb_poses_ch4=int(self.sp_nb_ch4.value()),
            refocus_par_filtre=self.chk_refocus_filtre.isChecked(),
            confirmer_filtres_manuels=self.chk_confirm_filtres.isChecked(),
            dossier_sortie="captures",
            protocole_article=article,
        )

        def job(stop, emit):
            return executer_banc_essais(
                parties, camera=self.camera, focuser=self.focuser, monture=self.monture,
                guideur=self.guideur, gest_filtres=self.gest_filtres, cfg=cfg,
                rappel=lambda p, m: emit((p, m)), stop=stop,
            )

        self.prog.setValue(0)
        self.l_prog.setText(f"Exécution banc(s) : {', '.join(parties)}…")
        self.tache = TacheTravail(job)
        self.tache.progression.connect(lambda u: (self.prog.setValue(max(0, min(100, int(u[0])))), self.l_prog.setText(u[1])))
        self.tache.fini.connect(self._fin_tache)
        self.tache.start()
        self._maj_etat_boutons()

    def _arreter_tache(self):
        if self.tache:
            self.tache.stop.set()

    def _fin_tache(self, res):
        self.tache = None
        if self.flux:
            self.flux.pause.clear()
        self._maj_etat_boutons()
        if isinstance(res, Exception):
            self.l_prog.setText(f"Erreur : {res}")
            return
        self._dernier_res = res
        self._maj_inventaire()
        self.bt_ouvrir.setEnabled(True)
        self.prog.setValue(100 if not res.annulee else 0)
        self.l_prog.setText(f"{'Interrompu' if res.annulee else 'Terminé'} → {res.dossier}")

        self.cb_figures.clear()
        for cle, p in res.figures_png.items():
            if os.path.isfile(p):
                self.cb_figures.addItem(f"{cle} ({os.path.basename(p)})", p)
        if self.cb_figures.count() > 0:
            if not res.annulee:
                self.tabs.setCurrentIndex(1)
            self._afficher_figure(0)

        if res.lois_json and os.path.isfile(res.lois_json):
            with open(res.lois_json, "r", encoding="utf-8") as f:
                self.txt_lois.setPlainText(json.dumps(json.load(f), indent=2, ensure_ascii=False))
        if res.rapport_redaction_md and os.path.isfile(res.rapport_redaction_md):
            with open(res.rapport_redaction_md, "r", encoding="utf-8") as f:
                self.txt_md.setPlainText(f.read())
        if res.tableaux_tex and os.path.isfile(res.tableaux_tex):
            with open(res.tableaux_tex, "r", encoding="utf-8") as f:
                self.txt_tex.setPlainText(f.read())

    def _afficher_figure(self, idx: int):
        p = self.cb_figures.itemData(idx)
        if p and os.path.isfile(p):
            pix = QPixmap(p)
            self.l_figure.setPixmap(pix.scaled(max(200, self.l_figure.width()), max(200, self.l_figure.height()),
                                               Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _ouvrir_dossier(self):
        if self._dernier_res and os.path.isdir(self._dernier_res.dossier):
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(self._dernier_res.dossier)))

    def closeEvent(self, ev):
        if self.tache:
            self.tache.stop.set()
            self.tache.wait(2000)
        self._deconnecter()
        super().closeEvent(ev)


def lancer_labo():
    app = QApplication.instance() or QApplication(sys.argv)
    fen = FenetreLabo()
    fen.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    lancer_labo()
