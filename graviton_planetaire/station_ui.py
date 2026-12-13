"""Éléments d'interface de la station : écran de démarrage, profils optiques, raquette de monture,
histogramme, étirement de l'image et barre d'état."""

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget)

RESSOURCES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ressources")
CHEMIN_PROFILS = os.path.join(os.path.expanduser("~"), ".graviton_profils.json")


# ---------------------------------------------------------------- écran de démarrage

class EcranDemarrage(QWidget):
    """Animation de lancement dessinée : la boule Graviton tombe dans la grille de l'espace, qui se
    creuse sous son poids, puis ouvre les yeux. Un clic ou une touche la passe."""

    termine = Signal()
    avant_fondu = Signal()          # la fenêtre principale s'affiche dessous, puis l'animation s'efface

    FOND = QColor("#07060f")
    VERT = QColor("#2F9461")
    VERT_CLAIR = QColor("#3CCB78")
    VISIERE = QColor("#0B0D10")
    YEUX = QColor("#A9D6F5")
    DUREE_S = 3.9
    CONTACT_S = 0.8          # la boule touche la grille

    def __init__(self, duree_max_ms: int = 6000):
        super().__init__(None, Qt.SplashScreen | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setFixedSize(QSize(960, 540))
        self.t = 0.0
        self._t0 = None
        self._minuterie = QTimer(self)
        self._minuterie.setTimerType(Qt.PreciseTimer)   # la minuterie par défaut de Windows saccade (±15 ms)
        self._minuterie.timeout.connect(self._avancer)
        self._garde = QTimer(self)
        self._garde.setSingleShot(True)
        self._garde.timeout.connect(self._fin)
        self._duree_max_ms = duree_max_ms
        self._fini = False
        # Petites étoiles qui tombent doucement derrière la mascotte : position de départ, vitesse,
        # taille, rythme du scintillement et teinte, tirés une fois pour toutes.
        rng = np.random.default_rng(7)
        n = 110
        self._etoiles = np.column_stack([
            rng.uniform(0.0, 1.0, n),            # x (fraction de la largeur)
            rng.uniform(-1.0, 1.0, n),           # y de départ
            rng.uniform(0.04, 0.16, n),          # vitesse de chute (hauteurs par seconde)
            rng.uniform(0.6, 2.4, n),            # rayon (pour une hauteur de 540 px)
            rng.uniform(1.5, 4.5, n),            # fréquence du scintillement
            rng.uniform(0.0, 2 * math.pi, n),    # phase
            rng.integers(0, 3, n),               # teinte : blanc, bleu pâle, vert Graviton
        ])
        # Étoiles qui sautent de la grille quand la mascotte rebondit dessus, comme sur un trampoline :
        # une grande gerbe à l'impact, une petite quand la grille la renvoie. En unités du logo.
        gerbes = []
        for t0, nb, force in ((self.CONTACT_S, 60, 1.0),):
            gerbes.append(np.column_stack([
                np.full(nb, t0),
                rng.uniform(30.0, 226.0, nb),                    # point de départ sur la grille
                rng.normal(0.0, 1.0, nb),                        # écart horizontal (sens et force)
                rng.uniform(300.0, 520.0, nb) * force,           # vitesse vers le haut
                rng.uniform(2.6, 5.8, nb),                       # taille
                rng.uniform(0.0, 2 * math.pi, nb),
                rng.integers(0, 3, nb),
            ]))
        self._sauts = np.vstack(gerbes)

    def lancer(self, part_ecran: float = 0.75):
        ecran = self.screen().availableGeometry() if self.screen() else None
        if ecran is not None:
            f = min(part_ecran * ecran.width() / 16.0, part_ecran * ecran.height() / 9.0)
            self.setFixedSize(QSize(int(16 * f), int(9 * f)))
            self.move(ecran.center() - self.rect().center())
        self.show()
        self._t0 = time.monotonic()
        self._minuterie.start(16)
        self._garde.start(self._duree_max_ms)

    def _avancer(self):
        self.t = time.monotonic() - self._t0
        self.update()
        if self.t >= self.DUREE_S + 0.5:
            self._fin()

    # -- courbes du mouvement (t en secondes), toutes continues en position et en vitesse

    @staticmethod
    def _entre(t, a, b):
        return min(1.0, max(0.0, (t - a) / (b - a)))

    @staticmethod
    def _lisse(u):
        return u * u * (3.0 - 2.0 * u)

    @staticmethod
    def _sortie(u):
        return 1.0 - (1.0 - u) ** 3

    def _creux(self, t):
        """Profondeur de la grille (1 = puits du logo). Après le contact, ressort amorti qui part avec la
        vitesse de la boule : pas d'à-coup entre la chute et l'enfoncement."""
        s_ = t - self.CONTACT_S
        if s_ <= 0.0:
            return 0.0
        a, w = 6.5, 7.0
        v0 = (2.0 * 182.0 / 0.7) / 42.0           # vitesse de chute au contact, en profondeurs par seconde
        c = (a - v0) / w
        d = 1.0 - math.exp(-a * s_) * (math.cos(w * s_) + c * math.sin(w * s_))
        respire = 0.025 * math.sin(2.0 * math.pi * (t - 2.2) / 1.8) * self._lisse(self._entre(t, 2.0, 2.6))
        return d + respire

    def _chute(self, t):
        """Hauteur de la boule (112 = posée au fond du puits) et écrasement."""
        if t < self.CONTACT_S:
            u = self._entre(t, 0.1, self.CONTACT_S)
            return -112.0 + 182.0 * u * u, 1.0     # chute libre jusqu'au haut de la grille (70)
        d = self._creux(t)
        ecrase = 1.0 - 0.2 * max(-0.25, min(0.35, d - 1.0))
        return 112.0 - 42.0 * (1.0 - d), ecrase

    def _yeux(self, t):
        """(ouverture 0..1, sourire 0..1)."""
        ouv = self._sortie(self._entre(t, 1.45, 1.85))
        if 2.2 < t < 2.44:
            ouv *= 1.0 - math.sin(math.pi * (t - 2.2) / 0.24)
        return ouv, self._lisse(self._entre(t, 2.75, 3.05))

    # -- dessin

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), self.FOND)
        self._peindre_etoiles(p)
        W, H = self.width(), self.height()
        # Le logo (carré de 256 unités) occupe les deux tiers de la hauteur, le nom dessous.
        e = 0.62 * H / 256.0
        t = self.t
        s_imp = t - self.CONTACT_S
        # Secousse brève à l'impact : quelques pixels, vite amortie.
        secousse = 0.012 * H * math.exp(-11.0 * s_imp) * math.sin(55.0 * s_imp) if s_imp > 0 else 0.0
        p.translate(W / 2.0 - 128.0 * e, 0.06 * H + secousse)
        p.scale(e, e)
        d = self._creux(t)
        # Onde de choc : anneau de lumière qui part du point d'impact et s'élargit en s'éteignant.
        if 0.0 < s_imp < 0.9:
            u = s_imp / 0.9
            rayon = 40.0 + 300.0 * self._sortie(u)
            onde = QPen(QColor(self.VERT_CLAIR.red(), self.VERT_CLAIR.green(), self.VERT_CLAIR.blue(),
                               int(200 * (1.0 - u) ** 1.5)), 6.0 * (1.0 - u) + 1.0)
            p.setPen(onde)
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(128, 205), rayon, rayon * 0.32)
        stylo = QPen(self.VERT_CLAIR, 7)
        stylo.setCapStyle(Qt.RoundCap)
        p.setPen(stylo)
        p.setBrush(Qt.NoBrush)
        for i, (x0, y0, x1, yc) in enumerate(((12, 150, 244, 262), (18, 188, 238, 270), (34, 222, 222, 268))):
            # vague qui descend d'une ligne de la grille à la suivante après l'impact
            vague = 9.0 * math.exp(-4.5 * s_imp) * math.sin(16.0 * s_imp - 1.1 * i) if s_imp > 0 else 0.0
            chemin = QPainterPath(QPointF(x0, y0 - 0.4 * vague))
            chemin.quadTo(QPointF(128, y0 + d * (yc - y0) + vague), QPointF(x1, y0 - 0.4 * vague))
            p.drawPath(chemin)
        if d > 0.05:
            stylo.setColor(QColor(self.VERT_CLAIR.red(), self.VERT_CLAIR.green(), self.VERT_CLAIR.blue(),
                                  int(255 * min(1.0, d))))
            p.setPen(stylo)
            for xa, xb, xc in ((78, 96, 112), (178, 160, 144)):
                chemin = QPainterPath(QPointF(xa, 196))
                chemin.quadTo(QPointF(xb, 196 + d * 34), QPointF(xc, 196 + d * 50))
                p.drawPath(chemin)
        cy, ecrase = self._chute(t)
        p.save()
        p.translate(128, cy + 82)
        p.scale(1.0 / ecrase ** 0.5, ecrase)
        p.translate(-128, -(cy + 82))
        p.setPen(Qt.NoPen)
        p.setBrush(self.VERT)
        p.drawEllipse(QPointF(128, cy), 82, 82)
        p.setBrush(self.VISIERE)
        visiere = QPainterPath()
        visiere.addRoundedRect(QRectF(66, cy - 34, 124, 76), 26, 26)
        p.drawPath(visiere)
        p.setClipPath(visiere)            # la découpe des yeux heureux ne déborde pas de la visière
        ouv, sourire = self._yeux(t)
        p.setBrush(self.YEUX)
        for x in (91, 135):
            h = max(6.0, 46.0 * ouv)
            haut = cy - 19 + (46.0 - h) / 2.0
            p.drawRoundedRect(QRectF(x, haut, 30, h), min(10.0, h / 2), min(10.0, h / 2))
            if sourire > 0.0:
                # la découpe monte doucement du bas : les yeux passent au sourire de Gluon
                p.setBrush(self.VISIERE)
                p.drawEllipse(QPointF(x + 15, cy + 31 + 20.0 * (1.0 - sourire)), 24, 14)
                p.setBrush(self.YEUX)
        p.restore()
        self._peindre_sauts(p)
        p.resetTransform()
        a = self._sortie(self._entre(t, 2.5, 3.3))
        if a > 0:
            p.translate(0, 0.03 * H * (1.0 - a))   # le nom monte en apparaissant
            police = QFont(["Segoe UI", "Helvetica Neue", "Arial"])
            police.setPixelSize(int(0.085 * H))
            police.setLetterSpacing(QFont.AbsoluteSpacing, 0.018 * H)
            police.setWeight(QFont.DemiBold)
            p.setFont(police)
            self._peindre_nom(p, police, W, H, t)
            police.setPixelSize(int(0.028 * H))
            police.setLetterSpacing(QFont.AbsoluteSpacing, 0.004 * H)
            police.setWeight(QFont.Normal)
            p.setFont(police)
            p.setPen(QColor(150, 160, 175, int(255 * a)))
            from .langue import tr
            p.drawText(QRectF(0, 0.86 * H, W, 0.06 * H), Qt.AlignCenter, tr("planétaire · ciel profond"))
            police.setPixelSize(int(0.022 * H))
            police.setLetterSpacing(QFont.AbsoluteSpacing, 0.002 * H)
            p.setFont(police)
            p.setPen(QColor(110, 120, 135, int(200 * a)))
            p.drawText(QRectF(0, 0.935 * H, W, 0.05 * H), Qt.AlignCenter, "Hugo Lefer")
        p.end()

    TEINTES = ((235, 240, 255), (169, 214, 245), (60, 203, 120))

    def _peindre_etoiles(self, p: QPainter):
        """Étoiles qui tombent en scintillant, avec une petite traîne ; elles apparaissent en fondu au début."""
        W, H = self.width(), self.height()
        t = self.t
        apparition = self._lisse(self._entre(t, 0.0, 0.6))
        e = H / 540.0
        p.save()
        for x, y0, v, r, f, ph, teinte in self._etoiles:
            y = (y0 + v * t) % 1.15 - 0.075
            scint = 0.55 + 0.45 * math.sin(f * t + ph)
            alpha = int(255 * apparition * scint * (0.45 + 0.55 * min(1.0, r / 1.6)))
            rr, gg, bb = self.TEINTES[int(teinte)]
            cx, cy, rayon = x * W, y * H, r * e
            if rayon > 1.4 * e:                 # les plus grosses laissent une traîne
                trait = QPen(QColor(rr, gg, bb, alpha // 4), max(1.0, 0.8 * rayon))
                trait.setCapStyle(Qt.RoundCap)
                p.setPen(trait)
                p.drawLine(QPointF(cx, cy - 7 * rayon - v * 60 * e), QPointF(cx, cy - rayon))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(rr, gg, bb, alpha))
            p.drawEllipse(QPointF(cx, cy), rayon, rayon)
            if rayon > 1.9 * e and scint > 0.85:  # éclat en croix sur les plus brillantes
                p.setPen(QPen(QColor(rr, gg, bb, alpha // 2), 0.8 * e))
                p.drawLine(QPointF(cx - 4 * rayon, cy), QPointF(cx + 4 * rayon, cy))
                p.drawLine(QPointF(cx, cy - 4 * rayon), QPointF(cx, cy + 4 * rayon))
        p.restore()

    def _peindre_nom(self, p: QPainter, police: QFont, W: int, H: int, t: float):
        """GRAVITON lettre par lettre : chacune arrive avec un petit « pop » (agrandie puis à sa taille)."""
        from PySide6.QtGui import QFontMetricsF
        mots = "GRAVITON"
        fm = QFontMetricsF(police)
        largeurs = [fm.horizontalAdvance(c) for c in mots]
        x = (W - sum(largeurs)) / 2.0
        base = 0.74 * H + 0.06 * H + fm.ascent() / 2.6
        for k, (c, lw) in enumerate(zip(mots, largeurs)):
            u = self._entre(t, 2.5 + 0.07 * k, 2.85 + 0.07 * k)
            if u > 0:
                pop = 1.0 + 0.45 * math.sin(math.pi * min(1.0, u * 1.4)) * (1.0 - u)
                p.save()
                p.translate(x + lw / 2.0, base - fm.ascent() / 3.0)
                p.scale(pop, pop)
                p.setPen(QColor(self.VERT_CLAIR.red(), self.VERT_CLAIR.green(), self.VERT_CLAIR.blue(),
                                int(255 * self._sortie(u))))
                p.drawText(QPointF(-lw / 2.0, fm.ascent() / 3.0), c)
                p.restore()
            x += lw

    def _peindre_sauts(self, p: QPainter):
        """Petites étoiles projetées par la grille au rebond : elles montent, retombent sous la gravité
        et s'éteignent en scintillant (dessinées dans le repère du logo)."""
        t = self.t
        g = 640.0
        p.save()
        for t0, x0, ecart, vy, taille, ph, teinte in self._sauts:
            tau = t - t0
            if tau <= 0.0 or tau > 1.9:
                continue
            # départ sur la courbe du milieu de la grille (plus haute vers les bords), éjection vers l'extérieur
            y0 = 222.0 - 0.0045 * (x0 - 128.0) ** 2
            vx = ecart * 80.0 + (x0 - 128.0) * 1.7
            x = x0 + vx * tau
            y = y0 - vy * tau + 0.5 * g * tau * tau
            vie = 1.0 - tau / 1.9
            scint = 0.6 + 0.4 * math.sin(14.0 * tau + ph)
            alpha = int(255 * min(1.0, 4.0 * tau) * vie * scint)
            rr, gg, bb = self.TEINTES[int(teinte)]
            c = QColor(rr, gg, bb, max(0, alpha))
            r = taille * (0.6 + 0.4 * vie)
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawEllipse(QPointF(x, y), r * 0.55, r * 0.55)
            p.setPen(QPen(c, max(0.8, r * 0.28)))         # petite étoile à quatre branches
            p.drawLine(QPointF(x - 1.8 * r, y), QPointF(x + 1.8 * r, y))
            p.drawLine(QPointF(x, y - 1.8 * r), QPointF(x, y + 1.8 * r))
        p.restore()

    def _fin(self):
        if self._fini:
            return
        self._fini = True
        self.avant_fondu.emit()
        self.raise_()
        # Fondu de 0,35 s : l'animation continue de tourner pendant qu'elle s'efface.
        from PySide6.QtCore import QPropertyAnimation
        self._fondu = QPropertyAnimation(self, b"windowOpacity", self)
        self._fondu.setDuration(350)
        self._fondu.setStartValue(1.0)
        self._fondu.setEndValue(0.0)
        self._fondu.finished.connect(self._fermer)
        self._fondu.start()

    def _fermer(self):
        self._minuterie.stop()
        self.termine.emit()
        self.close()

    def mousePressEvent(self, _):
        self._fin()

    def keyPressEvent(self, _):
        self._fin()


class Mascotte(QWidget):
    """La mascotte Graviton dans le bandeau : ses yeux disent l'état du logiciel, comme ceux de Gluon.

    `etat` (appelée deux fois par seconde) donne l'humeur de fond : dodo (rien de connecté), surpris
    (GOTO en cours), neutre. `signaler()` pose une humeur passagère : heureux après une réussite, fâché
    sur une erreur, fatigué à l'aube."""

    HUMEURS = {
        "neutre": "prête",
        "dodo": "rien de connecté",
        "surpris": "la monture bouge",
        "heureux": "réussi",
        "fache": "erreur",
        "fatigue": "nuit terminée",
    }

    def __init__(self, etat=None, taille: int = 40, parent=None):
        super().__init__(parent)
        self.setFixedSize(taille, taille)
        self.etat = etat or (lambda: "neutre")
        self.humeur = "dodo"
        self._passagere, self._fin_passagere = None, 0.0
        self.detail = ""
        self._cligne_jusqua = 0.0
        self._prochain_clin = time.monotonic() + 3.0
        self._minuterie = QTimer(self)
        self._minuterie.timeout.connect(self._tic)
        self._minuterie.start(120)
        self._compte = 0

    def signaler(self, humeur: str, duree_ms: int = 5000, detail: str = ""):
        self._passagere, self._fin_passagere = humeur, time.monotonic() + duree_ms / 1000.0
        self.detail = detail
        self._tic(forcer=True)

    def _tic(self, forcer: bool = False):
        maintenant = time.monotonic()
        self._compte += 1
        if forcer or self._compte % 4 == 0:      # l'état de fond, deux fois par seconde
            if self._passagere and maintenant < self._fin_passagere:
                h = self._passagere
            else:
                self._passagere = None
                try:
                    h = self.etat()
                except Exception:
                    h = "neutre"
            if h != self.humeur:
                self.humeur = h
                texte = f"Graviton : {self.HUMEURS.get(h, h)}"
                self.setToolTip(texte + (f" — {self.detail}" if self.detail and self._passagere else ""))
        if maintenant >= self._prochain_clin and self.humeur in ("neutre", "heureux", "surpris"):
            self._cligne_jusqua = maintenant + 0.14
            self._prochain_clin = maintenant + 3.0 + 4.0 * ((self._compte * 7919) % 100) / 100.0
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        e = self.width() / 180.0
        p.scale(e, e)
        p.translate(-38, -22)                  # le logo (boule de rayon 82 en 128, 112) cadré dans le carré
        p.setPen(Qt.NoPen)
        p.setBrush(EcranDemarrage.VERT)
        p.drawEllipse(QPointF(128, 112), 82, 82)
        visiere = QPainterPath()
        visiere.addRoundedRect(QRectF(66, 78, 124, 76), 26, 26)
        p.setBrush(EcranDemarrage.VISIERE)
        p.drawPath(visiere)
        p.setClipPath(visiere)
        h = self.humeur
        clin = time.monotonic() < self._cligne_jusqua
        for x in (91, 135):
            gauche = x == 91
            p.setBrush(EcranDemarrage.YEUX)
            if h == "dodo" or clin:
                p.drawRoundedRect(QRectF(x, 113, 30, 6), 3, 3)
                continue
            if h == "surpris":
                p.drawRoundedRect(QRectF(x - 3, 88, 36, 56), 12, 12)
                continue
            p.drawRoundedRect(QRectF(x, 93, 30, 46), 10, 10)
            p.setBrush(EcranDemarrage.VISIERE)
            if h == "heureux":
                p.drawEllipse(QPointF(x + 15, 143), 24, 14)
            elif h in ("fache", "fatigue"):
                vers_le_nez = (h == "fache")
                haut_interieur = gauche == vers_le_nez
                coin = QPainterPath()
                if haut_interieur:
                    coin.moveTo(x - 1, 92); coin.lineTo(x + 31, 92); coin.lineTo(x + 31, 110)
                else:
                    coin.moveTo(x - 1, 92); coin.lineTo(x + 31, 92); coin.lineTo(x - 1, 110)
                coin.closeSubpath()
                p.drawPath(coin)
        p.end()


# ---------------------------------------------------------------- profils optiques

@dataclass
class ProfilOptique:
    nom: str
    focale_mm: float
    diametre_mm: float
    pixel_um: float
    largeur_px: int
    hauteur_px: int
    mode: str = "planetaire"            # "planetaire" ou "ciel_profond"
    binning: int = 1
    reglages: dict = field(default_factory=dict)

    @property
    def rapport_f(self) -> float:
        return self.focale_mm / max(self.diametre_mm, 1e-6)

    @property
    def echelle_arcsec_px(self) -> float:
        return 206.265 * self.pixel_um * self.binning / max(self.focale_mm, 1e-6)

    @property
    def champ_deg(self) -> tuple[float, float]:
        e = self.echelle_arcsec_px / 3600.0
        return self.largeur_px / self.binning * e, self.hauteur_px / self.binning * e

    @property
    def pouvoir_separateur_arcsec(self) -> float:
        return 138.0 / max(self.diametre_mm, 1e-6)

    def resume(self) -> str:
        cx, cy = self.champ_deg
        return (f"{self.focale_mm:.0f} mm · F/{self.rapport_f:.1f} · {self.echelle_arcsec_px:.2f}\"/px · "
                f"champ {cx * 60:.1f}' × {cy * 60:.1f}' · pouvoir séparateur {self.pouvoir_separateur_arcsec:.2f}\"")


# Réglages par défaut de chaque mode : poses, empilement, guidage, mise au point.
REGLAGES_MODE = {
    "planetaire": {"pose_ms": 8.0, "apercu_ms": 8.0, "gain": 300, "empilement": "lucky imaging (meilleures images)",
                   "guidage": "disque planétaire", "mise_au_point": "contraste du disque", "etirement": "aucun"},
    # Aperçu court pour cadrer, viser et faire la mise au point ; la pose longue ne sert qu'à la capture.
    "ciel_profond": {"pose_ms": 120000.0, "apercu_ms": 2000.0, "gain": 120, "empilement": "sigma-clipping, recalage sur les étoiles",
                     "guidage": "étoiles (loi + poses, ou caméra de guidage)", "mise_au_point": "finesse des étoiles",
                     "etirement": "automatique"},
}

# Exemples de départ : chacun crée ses propres profils (gestionnaire de profils, rempli depuis la caméra
# connectée). Les profils de chacun restent dans ~/.graviton_profils.json, sur son PC.
PROFILS_DEFAUT = [
    ProfilOptique("Exemple · Maksutov 150/1800 · planétaire", 1800, 150, 2.9, 3840, 2160, "planetaire"),
    ProfilOptique("Exemple · Maksutov 150/1800 · ciel profond (bin 2)", 1800, 150, 2.9, 3840, 2160, "ciel_profond",
                  binning=2),
    ProfilOptique("Exemple · Schmidt-Cassegrain 203/2032 · planétaire", 2032, 203, 2.9, 3840, 2160, "planetaire"),
    ProfilOptique("Exemple · Newton 200/1000 · ciel profond", 1000, 200, 3.76, 6248, 4176, "ciel_profond"),
    ProfilOptique("Exemple · Lunette 80/480 · ciel profond", 480, 80, 3.76, 6248, 4176, "ciel_profond"),
]


def profil_depuis_camera(camera, focale_mm: float, diametre_mm: float, mode: str = "planetaire",
                         binning: int = 1, nom: str = None) -> "ProfilOptique":
    """Profil rempli avec ce que la caméra connectée annonce (pixels, taille du capteur)."""
    px = float(getattr(camera, "taille_pixel_um", 0.0) or 0.0)
    if px <= 0:
        raise ValueError("la caméra n'annonce pas la taille de ses pixels")
    w = int(getattr(camera, "largeur_max", 0) or getattr(camera, "largeur", 0))
    h = int(getattr(camera, "hauteur_max", 0) or getattr(camera, "hauteur", 0))
    nom_cam = str(getattr(camera, "nom", "caméra")).replace("ZWO ", "")
    genre = "planétaire" if mode == "planetaire" else "ciel profond"
    nom = nom or f"{focale_mm:g} mm · {nom_cam} · {genre}" + (f" (bin {binning})" if binning > 1 else "")
    return ProfilOptique(nom, float(focale_mm), float(diametre_mm), px, w, h, mode, binning=int(binning))


def charger_profils(chemin: str = CHEMIN_PROFILS) -> list[ProfilOptique]:
    if os.path.isfile(chemin):
        try:
            with open(chemin, encoding="utf-8") as f:
                profils = [ProfilOptique(**d) for d in json.load(f)]
            # Profils ajoutés depuis (nouvelle caméra) : on les propose sans toucher aux réglages gardés.
            noms = {p.nom for p in profils}
            return profils + [ProfilOptique(**asdict(p)) for p in PROFILS_DEFAUT if p.nom not in noms]
        except (OSError, ValueError, TypeError):
            pass
    return [ProfilOptique(**asdict(p)) for p in PROFILS_DEFAUT]


def sauver_profils(profils: list[ProfilOptique], chemin: str = CHEMIN_PROFILS) -> None:
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump([asdict(p) for p in profils], f, indent=2, ensure_ascii=False)


class DialogueProfils(QDialog):
    """Ajouter, modifier, supprimer des profils optiques ; « Remplir depuis la caméra » lit les pixels et la
    taille du capteur dans la caméra connectée, il ne reste que le télescope à saisir."""

    def __init__(self, profils: list, camera=None, parent=None, nouveau_depuis_camera: bool = False):
        from PySide6.QtWidgets import QDoubleSpinBox, QFormLayout, QHBoxLayout, QLineEdit, QListWidget, QSpinBox
        super().__init__(parent)
        self.setWindowTitle("Profils optiques")
        self.profils = [ProfilOptique(**asdict(p)) for p in profils]
        self.camera = camera
        lay = QHBoxLayout(self)
        self.liste = QListWidget()
        self.liste.currentRowChanged.connect(self._montrer)
        lay.addWidget(self.liste, 1)
        droite = QVBoxLayout()
        f = QFormLayout()
        self.e_nom = QLineEdit()
        self.e_focale = QSpinBox(); self.e_focale.setRange(50, 20000); self.e_focale.setSuffix(" mm")
        self.e_diam = QSpinBox(); self.e_diam.setRange(20, 2000); self.e_diam.setSuffix(" mm")
        self.e_pixel = QDoubleSpinBox(); self.e_pixel.setRange(0.5, 30.0); self.e_pixel.setDecimals(2)
        self.e_pixel.setSuffix(" µm")
        self.e_larg = QSpinBox(); self.e_larg.setRange(16, 20000); self.e_larg.setSuffix(" px")
        self.e_haut = QSpinBox(); self.e_haut.setRange(16, 20000); self.e_haut.setSuffix(" px")
        self.e_bin = QSpinBox(); self.e_bin.setRange(1, 4)
        self.e_mode = QComboBox(); self.e_mode.addItems(["planétaire", "ciel profond"])
        for lib, w in (("Nom", self.e_nom), ("Focale", self.e_focale), ("Diamètre", self.e_diam),
                       ("Pixel", self.e_pixel), ("Largeur capteur", self.e_larg), ("Hauteur capteur", self.e_haut),
                       ("Binning", self.e_bin), ("Usage", self.e_mode)):
            f.addRow(lib, w)
        droite.addLayout(f)
        self.l_calcul = QLabel("")
        self.l_calcul.setWordWrap(True)
        self.l_calcul.setObjectName("discret")
        droite.addWidget(self.l_calcul)
        for w in (self.e_focale, self.e_diam, self.e_pixel, self.e_larg, self.e_haut, self.e_bin):
            w.valueChanged.connect(self._calculer)
        boutons = QGridLayout()
        self.bt_camera = QPushButton("Remplir depuis la caméra connectée")
        self.bt_camera.setEnabled(camera is not None and getattr(camera, "taille_pixel_um", None) is not None)
        self.bt_camera.clicked.connect(self._depuis_camera)
        bt_nouveau = QPushButton("Nouveau"); bt_nouveau.clicked.connect(self._nouveau)
        bt_garder = QPushButton("Enregistrer ce profil"); bt_garder.clicked.connect(self._garder)
        bt_suppr = QPushButton("Supprimer"); bt_suppr.clicked.connect(self._supprimer)
        boutons.addWidget(self.bt_camera, 0, 0, 1, 3)
        boutons.addWidget(bt_nouveau, 1, 0); boutons.addWidget(bt_garder, 1, 1); boutons.addWidget(bt_suppr, 1, 2)
        droite.addLayout(boutons)
        fin = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        fin.button(QDialogButtonBox.Ok).setText("Fermer et garder")
        fin.button(QDialogButtonBox.Cancel).setText("Annuler")
        fin.accepted.connect(self.accept)
        fin.rejected.connect(self.reject)
        droite.addWidget(fin)
        lay.addLayout(droite, 2)
        self._remplir_liste()
        if nouveau_depuis_camera and self.bt_camera.isEnabled():
            self._nouveau()
            self._depuis_camera()
        elif self.profils:
            self.liste.setCurrentRow(0)

    def _remplir_liste(self, choisir: int = None):
        self.liste.blockSignals(True)
        self.liste.clear()
        self.liste.addItems([p.nom for p in self.profils])
        self.liste.blockSignals(False)
        if choisir is not None and 0 <= choisir < len(self.profils):
            self.liste.setCurrentRow(choisir)

    def _montrer(self, i: int):
        if not 0 <= i < len(self.profils):
            return
        p = self.profils[i]
        self.e_nom.setText(p.nom); self.e_focale.setValue(int(round(p.focale_mm)))
        self.e_diam.setValue(int(round(p.diametre_mm))); self.e_pixel.setValue(p.pixel_um)
        self.e_larg.setValue(p.largeur_px); self.e_haut.setValue(p.hauteur_px); self.e_bin.setValue(p.binning)
        self.e_mode.setCurrentIndex(0 if p.mode == "planetaire" else 1)
        self._calculer()

    def _profil_saisi(self) -> "ProfilOptique":
        return ProfilOptique(self.e_nom.text().strip() or "Profil", float(self.e_focale.value()),
                             float(self.e_diam.value()), float(self.e_pixel.value()), self.e_larg.value(),
                             self.e_haut.value(), "planetaire" if self.e_mode.currentIndex() == 0 else "ciel_profond",
                             binning=self.e_bin.value())

    def _calculer(self, *_):
        p = self._profil_saisi()
        lw, lh = p.champ_deg
        self.l_calcul.setText(f"f/{p.rapport_f:.1f} · {p.echelle_arcsec_px:.2f}″/px · champ {lw * 60:.0f}′ × {lh * 60:.0f}′")

    def _depuis_camera(self):
        cam = self.camera
        self.e_pixel.setValue(float(cam.taille_pixel_um))
        self.e_larg.setValue(int(getattr(cam, "largeur_max", cam.largeur)))
        self.e_haut.setValue(int(getattr(cam, "hauteur_max", cam.hauteur)))
        if not self.e_nom.text().strip() or self.e_nom.text().startswith("Nouveau"):
            nom_cam = str(getattr(cam, "nom", "caméra")).replace("ZWO ", "")
            self.e_nom.setText(f"{self.e_focale.value()} mm · {nom_cam}")
        self._calculer()

    def _nouveau(self):
        self.liste.clearSelection()
        self.e_nom.setText("Nouveau profil")
        self.liste.setCurrentRow(-1)

    def _garder(self):
        p = self._profil_saisi()
        noms = [q.nom for q in self.profils]
        if p.nom in noms:
            self.profils[noms.index(p.nom)] = p
            i = noms.index(p.nom)
        else:
            self.profils.append(p)
            i = len(self.profils) - 1
        self._remplir_liste(i)

    def _supprimer(self):
        i = self.liste.currentRow()
        if 0 <= i < len(self.profils) and len(self.profils) > 1:
            del self.profils[i]
            self._remplir_liste(max(0, i - 1))


# ---------------------------------------------------------------- image

def etirer_auto(img: np.ndarray, fond_cible: float = 0.25, coupure_sigma: float = -2.8) -> np.ndarray:
    """Étirement automatique d'une pose de ciel profond (fonction de transfert des tons moyens) :
    le fond de ciel est amené à ~25 % de gris, les étoiles et nébuleuses ressortent. Renvoie du uint8."""
    f = img.astype(np.float32)
    lum = f.mean(axis=2) if f.ndim == 3 else f
    haut = float(np.percentile(lum, 99.98))
    if haut <= 0:
        return np.zeros_like(img, dtype=np.uint8)
    x = np.clip(f / haut, 0.0, 1.0)
    lx = x.mean(axis=2) if x.ndim == 3 else x
    med = float(np.median(lx))
    mad = float(np.median(np.abs(lx - med))) * 1.4826
    bas = float(np.clip(med + coupure_sigma * mad, 0.0, 1.0))
    x = np.clip((x - bas) / max(1.0 - bas, 1e-6), 0.0, 1.0)
    m = float(np.clip((med - bas) / max(1.0 - bas, 1e-6), 1e-4, 0.9999))
    # Fonction des tons moyens : envoie m sur fond_cible.
    mt = m * (fond_cible - 1.0) / (m * (2.0 * fond_cible - 1.0) - fond_cible)

    def mtf(v):
        return ((mt - 1.0) * v) / ((2.0 * mt - 1.0) * v - mt)

    return (np.clip(mtf(x), 0.0, 1.0) * 255.0).astype(np.uint8)


class Histogramme(QWidget):
    """Histogramme de luminosité de l'image affichée (échelle logarithmique), avec la médiane."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.valeurs = None
        self.mediane = None
        self.setMinimumHeight(56)
        self.setMaximumHeight(70)

    def definir(self, img: np.ndarray):
        lum = img.mean(axis=2) if img.ndim == 3 else img
        sous = lum[::4, ::4].ravel()
        h, _ = np.histogram(sous, bins=128, range=(0, 255))
        self.valeurs = np.log1p(h.astype(np.float64))
        self.mediane = float(np.median(sous))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#11151d"))
        if self.valeurs is None or self.valeurs.max() <= 0:
            return
        w, h = self.width(), self.height()
        v = self.valeurs / self.valeurs.max()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#4fb8e8"))
        bw = w / len(v)
        for i, a in enumerate(v):
            hh = a * (h - 6)
            p.drawRect(int(i * bw), int(h - hh), max(1, int(bw)), int(hh))
        if self.mediane is not None:
            p.setPen(QPen(QColor("#ffb347"), 1))
            x = self.mediane / 255.0 * w
            p.drawLine(QPointF(x, 0), QPointF(x, h))
            p.drawText(int(min(x + 4, w - 70)), 12, f"méd. {self.mediane:.0f}")


# ---------------------------------------------------------------- raquette de la monture

class Raquette(QGroupBox):
    """Déplacement manuel (maintenir N/S/E/O), vitesse, arrêt, mode de suivi, position et GOTO."""

    def __init__(self, fenetre, parent=None):
        super().__init__("Monture", parent)
        self.f = fenetre
        g = QGridLayout(self)
        g.setSpacing(4)
        self.l_pos = QLabel("AD —  Déc —")
        self.l_pos.setObjectName("coord")
        g.addWidget(self.l_pos, 0, 0, 1, 3)
        self.boutons = {}
        for sens, (lig, col) in {"N": (1, 1), "O": (2, 0), "E": (2, 2), "S": (3, 1)}.items():
            b = QPushButton(sens)
            b.setObjectName("raquette")
            b.setFixedSize(46, 34)
            b.pressed.connect(lambda s=sens: self._bouger(s))
            b.released.connect(self._relacher)
            g.addWidget(b, lig, col, Qt.AlignCenter)
            self.boutons[sens] = b
        self.bt_stop = QPushButton("■")
        self.bt_stop.setObjectName("danger")
        self.bt_stop.setFixedSize(46, 34)
        self.bt_stop.setToolTip("Arrêter tout mouvement")
        self.bt_stop.clicked.connect(self._stop)
        g.addWidget(self.bt_stop, 2, 1, Qt.AlignCenter)
        self.cb_vitesse = QComboBox()
        self.vitesses = []
        self.maj_vitesses((0.5, 2.0, 8.0, 16.0, 64.0, 400.0))
        g.addWidget(QLabel("Vitesse"), 4, 0)
        g.addWidget(self.cb_vitesse, 4, 1, 1, 2)
        # Vitesse max (firmware 0.3.5+) : pour chercher ce que la monture supporte avant de la plafonner.
        from PySide6.QtWidgets import QSpinBox
        self.l_vmax = QLabel("Vitesse max")
        self.sp_vmax = QSpinBox()
        self.sp_vmax.setRange(1, 360)
        self.sp_vmax.setSingleStep(16)
        self.sp_vmax.setSuffix("×")
        self.sp_vmax.setKeyboardTracking(False)
        self.sp_vmax.setToolTip(
            "Vitesse max de la monture (GOTO, parc et vitesse « rapide »), en × sidéral.\n"
            "Réglage d'essai : la carte revient à sa valeur par défaut à chaque redémarrage.\n"
            "Au-delà de ce que le moteur supporte, il perd des pas (claque, siffle ou cale).")
        self.sp_vmax.valueChanged.connect(self._vitesse_max)
        g.addWidget(self.l_vmax, 10, 0)
        g.addWidget(self.sp_vmax, 10, 1, 1, 2)
        self.l_vmax.hide(); self.sp_vmax.hide()
        self.cb_suivi = QComboBox()
        self.cb_suivi.addItems(["Sidéral", "Lunaire", "Arrêt"])
        self.cb_suivi.currentIndexChanged.connect(self._mode_suivi)
        g.addWidget(QLabel("Suivi"), 5, 0)
        g.addWidget(self.cb_suivi, 5, 1, 1, 2)
        self.bt_goto = QPushButton("GOTO cible")
        self.bt_goto.setObjectName("principal")
        self.bt_goto.clicked.connect(lambda: getattr(self.f, "_goto_cible", lambda: None)())
        self.bt_centrer = QPushButton("Résoudre et centrer")
        self.bt_centrer.setToolTip("Photo, résolution astrométrique (ASTAP ou catalogue interne), puis recentrage")
        self.bt_centrer.clicked.connect(lambda: getattr(self.f, "_resoudre_et_centrer", lambda: None)())
        g.addWidget(self.bt_goto, 6, 0, 1, 3)
        g.addWidget(self.bt_centrer, 7, 0, 1, 3)
        self.bt_depart = QPushButton("Départ")
        self.bt_depart.setToolTip("La monture est en position de départ : contrepoids en bas, tube vers le pôle")
        self.bt_depart.clicked.connect(lambda: getattr(self.f, "_position_depart", lambda: None)())
        self.bt_parquer = QPushButton("Parquer")
        self.bt_parquer.setToolTip("Retour en position de départ, puis suivi coupé")
        self.bt_parquer.clicked.connect(lambda: getattr(self.f, "_parquer", lambda: None)())
        g.addWidget(self.bt_depart, 8, 0, 1, 1)
        g.addWidget(self.bt_parquer, 8, 1, 1, 2)
        self.cb_filtre = QComboBox()
        self.cb_filtre.setToolTip("Sélection rapide du filtre sur la roue motorisée")
        self.cb_filtre.activated.connect(self._choisir_filtre)
        self.bt_filtre_suiv = QPushButton("▶")
        self.bt_filtre_suiv.setFixedSize(46, 30)
        self.bt_filtre_suiv.setToolTip("Passer au filtre suivant")
        self.bt_filtre_suiv.clicked.connect(self._filtre_suivant)
        g.addWidget(QLabel("Filtre"), 9, 0)
        g.addWidget(self.cb_filtre, 9, 1)
        g.addWidget(self.bt_filtre_suiv, 9, 2)

    def maj_vitesses(self, vitesses):
        """Propose les vitesses que la monture connectée fait vraiment (en × sidéral)."""
        vitesses = list(vitesses)
        if vitesses == self.vitesses:
            return
        ancienne = self._multiplicateur() if self.vitesses else 16.0
        self.vitesses = vitesses
        self.cb_vitesse.blockSignals(True)
        self.cb_vitesse.clear()
        for v in vitesses:
            txt = f"{v:g}×".replace(".", ",")
            if v == vitesses[0]:
                txt += " (guidage)"
            elif v == vitesses[-1]:
                txt += " (rapide)"
            self.cb_vitesse.addItem(txt)
        # la plus proche de l'ancienne vitesse
        self.cb_vitesse.setCurrentIndex(min(range(len(vitesses)), key=lambda i: abs(vitesses[i] - ancienne)))
        self.cb_vitesse.blockSignals(False)
        self.cb_vitesse.setToolTip(
            "Vitesse des boutons N/S/E/O en multiples du suivi sidéral (15″/s).\n"
            "À 1×, le bouton E annule le suivi : le moteur AD s'arrête, c'est normal.")

    def maj_vitesse_max(self, vmax):
        """Affiche le réglage de vitesse max si la monture le connaît (vmax = None sinon)."""
        visible = vmax is not None
        self.l_vmax.setVisible(visible); self.sp_vmax.setVisible(visible)
        if visible:
            self.sp_vmax.blockSignals(True)
            self.sp_vmax.setValue(int(vmax))
            self.sp_vmax.blockSignals(False)

    def _vitesse_max(self, v: int):
        if hasattr(self.f, "_regler_vitesse_max"):
            self.f._regler_vitesse_max(v)      # met aussi à jour la raquette EQ5 de l'autre onglet
            return
        m = self.f.monture
        if m is None or not hasattr(m, "regler_vitesse_max"):
            return
        cmd = getattr(self.f, "_commander_monture", None)
        if callable(cmd):
            def _appliquer(lu):
                QTimer.singleShot(0, lambda: self._apres_vitesse_max(v, lu))
            cmd(
                lambda mnt, val=v: mnt.regler_vitesse_max(val),
                cle_fusion="vitesse_max",
                rappel_ok=_appliquer,
                rappel_erreur=lambda e: QTimer.singleShot(
                    0, lambda err=e: self.f.statusBar().showMessage(f"Monture : {err}", 5000)
                ),
            )
            return
        try:
            lu = m.regler_vitesse_max(v)
            self._apres_vitesse_max(v, lu)
        except Exception as e:
            self.f.statusBar().showMessage(f"Monture : {e}", 5000)

    def _apres_vitesse_max(self, demande: int, lu: int):
        m = self.f.monture
        if m is not None:
            self.maj_vitesses(m.VITESSES_MANUELLES)
        if lu != demande:
            self.maj_vitesse_max(lu)
        self.f.statusBar().showMessage(f"Vitesse max de la monture : {lu}× sidéral", 5000)

    def _multiplicateur(self) -> float:
        return self.vitesses[self.cb_vitesse.currentIndex()]

    def _bouger(self, sens: str):
        m = self.f.monture
        if m is None or not getattr(self.f, "_moteurs_prets", lambda: True)():
            return
        v = self._multiplicateur()
        ra, dec = {"N": (0.0, v), "S": (0.0, -v), "E": (-v, 0.0), "O": (v, 0.0)}[sens]
        self._sens_appuye = sens
        cmd = getattr(self.f, "_commander_monture", None)
        if callable(cmd):
            cmd(
                lambda mnt, r=ra, d=dec: mnt.vitesse_manuelle(r, d),
                cle_fusion="raquette",
                rappel_erreur=lambda e: QTimer.singleShot(
                    0, lambda err=e: self.f.statusBar().showMessage(f"Monture : {err}", 5000)
                ),
            )
            return
        try:
            m.vitesse_manuelle(ra, dec)
        except Exception as e:
            self.f.statusBar().showMessage(f"Monture : {e}", 5000)

    def _relacher(self):
        sens, self._sens_appuye = getattr(self, "_sens_appuye", None), None
        m = self.f.monture
        if m is None:
            return
        cmd = getattr(self.f, "_commander_monture", None)
        if callable(cmd):
            cmd(lambda mnt: mnt.vitesse_manuelle(0.0, 0.0), cle_fusion="raquette", vider_file=True)
            etat = getattr(self.f, "_etat_materiel", None) or {}
            dec_cache = etat.get("dec_deg")
            if sens == "N" and dec_cache is not None and abs(float(dec_cache) - 90.0) < 0.02:
                self.f.statusBar().showMessage(
                    "Au pôle : le nord s'arrête ici. Pour passer de l'autre côté du pilier, faire un GOTO.", 8000)
            return
        try:
            m.vitesse_manuelle(0.0, 0.0)
            if sens == "N" and abs(m.position()[1] - 90.0) < 0.02:
                self.f.statusBar().showMessage(
                    "Au pôle : le nord s'arrête ici. Pour passer de l'autre côté du pilier, faire un GOTO.", 8000)
        except Exception:
            pass

    def relacher_si_appuye(self):
        """Fenêtre qui perd le focus pendant un appui : le relâché du bouton peut ne jamais arriver."""
        appuyes = [b for b in self.boutons.values() if b.isDown()]
        for b in appuyes:
            b.setDown(False)
        if appuyes or getattr(self, "_sens_appuye", None):
            self._relacher()

    def _stop(self):
        # Arrêt d'urgence : la tâche en cours (test des moteurs, GOTO enchaîné, séquence) s'arrête aussi.
        tache = getattr(self.f, "tache", None)
        if tache is not None:
            tache.stop.set()
        if self.f.monture is not None:
            cmd = getattr(self.f, "_commander_monture", None)
            if callable(cmd):
                cmd(lambda mnt: mnt.arreter(), vider_file=True)
                return
            try:
                self.f.monture.arreter()
            except Exception:
                pass

    def _mode_suivi(self, idx: int):
        if self.f.monture is not None:
            mode = ["sidereal", "lunar", "off"][idx]
            cmd = getattr(self.f, "_commander_monture", None)
            if callable(cmd):
                cmd(
                    lambda mnt, md=mode: mnt.suivi(md),
                    cle_fusion="suivi",
                    rappel_erreur=lambda e: QTimer.singleShot(
                        0, lambda err=e: self.f.statusBar().showMessage(f"Suivi : {err}", 5000)
                    ),
                )
                return
            try:
                self.f.monture.suivi(mode)
            except Exception as e:
                self.f.statusBar().showMessage(f"Suivi : {e}", 5000)

    def actualiser(self, etat: dict | None = None):
        """Met à jour l'affichage depuis le cache de l'interrogateur (aucun appel série bloquant)."""
        m = self.f.monture
        if m is None:
            self.l_pos.setText("AD —  Déc —")
            return
        if etat is None:
            etat = getattr(self.f, "_etat_materiel", None)
        if isinstance(etat, dict):
            if etat.get("monture_muette"):
                self.l_pos.setText("Monture muette")
                return
            ra = etat.get("ra_deg")
            dec = etat.get("dec_deg")
            if ra is None or dec is None:
                return
            en_mvt = bool(etat.get("monture_en_mouvement", False))
        else:
            # Repli uniquement pour un widget Raquette isolé hors Fenetre (tests unitaires)
            try:
                ra, dec = m.position()
                en_mvt = bool(m.en_mouvement())
            except Exception:
                return
        h = float(ra) / 15.0
        hh, mm = int(h), (h - int(h)) * 60
        sg = "-" if float(dec) < 0 else "+"
        dd, dm = int(abs(float(dec))), (abs(float(dec)) - int(abs(float(dec)))) * 60
        etat_txt = " · en mouvement" if en_mvt else ""
        self.l_pos.setText(f"AD {hh:02d}h{mm:04.1f}m  Déc {sg}{dd:02d}°{dm:04.1f}'{etat_txt}")

    def maj_filtres(self, noms: list[str], courant: str = ""):
        """Synchronise la liste des filtres de la raquette sans déclencher de mouvement."""
        noms = list(noms or [])
        self.cb_filtre.blockSignals(True)
        self.cb_filtre.clear()
        self.cb_filtre.addItems(noms)
        if courant and courant in noms:
            self.cb_filtre.setCurrentText(courant)
        self.cb_filtre.blockSignals(False)

    def _choisir_filtre(self, _idx: int):
        nom = self.cb_filtre.currentText()
        if nom:
            getattr(self.f, "_selectionner_filtre_raquette", lambda *_: None)(nom)

    def _filtre_suivant(self):
        n = self.cb_filtre.count()
        if n <= 0:
            return
        suiv = (self.cb_filtre.currentIndex() + 1) % n
        self.cb_filtre.setCurrentIndex(suiv)
        self._choisir_filtre(suiv)

    def activer(self, oui: bool):
        for w in list(self.boutons.values()) + [self.bt_stop, self.bt_goto, self.bt_centrer, self.cb_suivi,
                                                 self.bt_depart, self.bt_parquer, self.sp_vmax,
                                                 self.cb_filtre, self.bt_filtre_suiv]:
            w.setEnabled(oui)


class DialogueAvantMoteurs(QDialog):
    """Vérifications avant le premier mouvement de la vraie monture. « Continuer » ne s'active que
    lorsque tout est coché."""

    POINTS = (
        "Les moteurs sont alimentés (12 V) et le bouton STOP est à portée de main.",
        "Les embrayages AD et DEC sont serrés : sinon les moteurs tournent sans entraîner la monture.",
        "Rien ne gêne autour du tube et du trépied (câbles, mains, objets).",
        "La monture est en position de départ (contrepoids en bas, tube vers le pôle) "
        "ou déjà calée sur une étoile : c'est son point zéro, le premier GOTO part de là.",
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Avant de faire bouger la monture")
        lay = QVBoxLayout(self)
        intro = QLabel("Première commande moteur de la session. Vérifie ces points :")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.cases = []
        for texte in self.POINTS:
            c = QCheckBox(texte)
            c.setStyleSheet("QCheckBox { padding: 4px 0; }")
            c.toggled.connect(self._maj)
            lay.addWidget(c)
            self.cases.append(c)
        conseil = QLabel("Pour un premier essai : page Équipement, « Tester les moteurs » (petits allers-retours).")
        conseil.setObjectName("discret")
        conseil.setWordWrap(True)
        lay.addWidget(conseil)
        self.boutons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.boutons.button(QDialogButtonBox.Ok).setText("Continuer")
        self.boutons.button(QDialogButtonBox.Cancel).setText("Annuler")
        self.boutons.accepted.connect(self.accept)
        self.boutons.rejected.connect(self.reject)
        lay.addWidget(self.boutons)
        self.setMinimumWidth(520)
        self._maj()

    def _maj(self, *_):
        self.boutons.button(QDialogButtonBox.Ok).setEnabled(all(c.isChecked() for c in self.cases))


# ---------------------------------------------------------------- barre d'état

class Voyant(QLabel):
    def __init__(self, nom: str):
        super().__init__()
        self.nom = nom
        self.definir(False)

    def definir(self, ok: bool, detail: str = ""):
        couleur = "#22c55e" if ok else "#4b5160"
        from .langue import tr
        self.setText(f"<span style='color:{couleur}'>●</span> {tr(self.nom)}{(' · ' + detail) if detail else ''}")


def texte_citation() -> str:
    """Référence à citer, construite depuis la version et le DOI du paquet."""
    from . import AUTEUR, DEPOT, DOI, __version__
    nom = AUTEUR.split()
    auteur = f"{nom[-1]}, {nom[0][0]}." if len(nom) > 1 else AUTEUR
    lien = f"https://doi.org/{DOI}" if DOI else DEPOT
    return f"{auteur} (2026). Graviton : station d'astrophotographie (version {__version__}). {lien}"


class DialogueAPropos(QDialog):
    """Version, auteur, licence, DOI et référence à citer."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from . import AUTEUR, DEPOT, DOI, __version__
        from .langue import tr
        self.setWindowTitle(tr("À propos de Graviton"))
        v = QVBoxLayout(self)
        titre = QLabel(f"<h2>Graviton {__version__}</h2>")
        v.addWidget(titre)
        infos = QLabel(
            f"{tr('Station d’astrophotographie planétaire et ciel profond')}<br>"
            f"{tr('Auteur')} : {AUTEUR}<br>"
            f"{tr('Licence')} : PolyForm Noncommercial 1.0.0 ({tr('usage non commercial')})<br>"
            f"DOI : {DOI or tr('pas encore attribué (préversion)')}<br>"
            f"<a href='{DEPOT}'>{DEPOT}</a>")
        infos.setOpenExternalLinks(True)
        infos.setTextInteractionFlags(Qt.TextBrowserInteraction)
        v.addWidget(infos)
        v.addWidget(QLabel(tr("Pour citer Graviton dans une publication :")))
        self.citation = QLineEdit(texte_citation())
        self.citation.setReadOnly(True)
        self.citation.setMinimumWidth(560)
        v.addWidget(self.citation)
        boutons = QHBoxLayout()
        copier = QPushButton(tr("Copier la référence"))
        copier.clicked.connect(lambda: QApplication.clipboard().setText(self.citation.text()))
        fermer = QPushButton(tr("Fermer"))
        fermer.clicked.connect(self.accept)
        boutons.addWidget(copier)
        boutons.addStretch(1)
        boutons.addWidget(fermer)
        v.addLayout(boutons)
