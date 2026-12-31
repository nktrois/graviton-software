"""Logo Graviton : une boule verte posée dans un puits de gravité, visière noire et yeux à la Gluon.

    python outils/logo.py

Écrit dans graviton_planetaire/ressources/ : logo.svg (couleur), logo_<humeur>.svg, logo_gravure.svg
(une couleur, pour graver les pièces), icone.png (256 px) et icone.ico (16 à 256 px).
"""

import os

VERT = "#2F9461"
VERT_CLAIR = "#3CCB78"
VISIERE = "#0B0D10"
YEUX = "#A9D6F5"

DOSSIER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "graviton_planetaire", "ressources")

# Géométrie sur 256 × 256
CX, CY, R = 128, 112, 82
VIS = (66, 78, 124, 76, 26)          # x, y, largeur, hauteur, arrondi
OEIL_W, OEIL_H, OEIL_R = 30, 46, 10
OEIL_Y = 93
OEIL_X = (91, 135)


def _oeil(x, humeur):
    y, w, h, r = OEIL_Y, OEIL_W, OEIL_H, OEIL_R
    if humeur == "heureux":
        # bas découpé en arc, comme l'humeur « heureux » de Gluon
        return (f'<path d="M{x} {y + h} L{x} {y + r} Q{x} {y} {x + r} {y} L{x + w - r} {y} '
                f'Q{x + w} {y} {x + w} {y + r} L{x + w} {y + h} Q{x + w / 2} {y + h - 22} {x} {y + h} Z"/>')
    if humeur == "surpris":
        return f'<rect x="{x - 3}" y="{y - 5}" width="{w + 6}" height="{h + 10}" rx="{r + 2}"/>'
    if humeur == "dodo":
        return f'<rect x="{x}" y="{y + h / 2 - 3}" width="{w}" height="6" rx="3"/>'
    if humeur in ("fache", "fatigue"):
        gauche = x == OEIL_X[0]
        haut_bas = (gauche if humeur == "fache" else not gauche)
        # coin coupé en biais, vers le nez (fâché) ou vers l'extérieur (fatigué)
        if haut_bas:
            return (f'<path d="M{x} {y} L{x + w} {y + 16} L{x + w} {y + h - r} Q{x + w} {y + h} {x + w - r} {y + h} '
                    f'L{x + r} {y + h} Q{x} {y + h} {x} {y + h - r} Z"/>')
        return (f'<path d="M{x} {y + 16} L{x + w} {y} L{x + w} {y + h - r} Q{x + w} {y + h} {x + w - r} {y + h} '
                f'L{x + r} {y + h} Q{x} {y + h} {x} {y + h - r} Z"/>')
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}"/>'


def _puits(couleur, epaisseur=7):
    # Grille de l'espace creusée par la boule : trois lignes qui plongent sous elle et deux qui
    # convergent vers le fond, dessinées derrière la boule.
    return (f'<g fill="none" stroke="{couleur}" stroke-width="{epaisseur}" stroke-linecap="round">'
            f'<path d="M12 150 Q128 262 244 150"/>'
            f'<path d="M18 188 Q128 270 238 188"/>'
            f'<path d="M34 222 Q128 268 222 222"/>'
            f'<path d="M78 196 Q96 230 112 246"/><path d="M178 196 Q160 230 144 246"/></g>')


def svg_couleur(humeur="neutre", puits=True):
    vx, vy, vw, vh, vr = VIS
    yeux = "".join(_oeil(x, humeur) for x in OEIL_X)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256">'
            f'<title>Graviton</title>'
            + (_puits(VERT_CLAIR) if puits else "")
            + f'<circle cx="{CX}" cy="{CY}" r="{R}" fill="{VERT}"/>'
            f'<rect x="{vx}" y="{vy}" width="{vw}" height="{vh}" rx="{vr}" fill="{VISIERE}"/>'
            f'<g fill="{YEUX}">{yeux}</g></svg>')


def svg_gravure():
    """Une seule couleur : contour de la boule, visière pleine, yeux évidés, puits au trait."""
    vx, vy, vw, vh, vr = VIS
    yeux = "".join(_oeil(x, "neutre") for x in OEIL_X)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256">'
            f'<title>Graviton (gravure)</title>'
            + _puits("#000000", 8)
            + f'<circle cx="{CX}" cy="{CY}" r="{R - 4}" fill="#FFFFFF" stroke="#000000" stroke-width="8"/>'
            f'<rect x="{vx}" y="{vy}" width="{vw}" height="{vh}" rx="{vr}" fill="#000000"/>'
            f'<g fill="#FFFFFF">{yeux}</g></svg>')


HUMEURS = ("neutre", "heureux", "surpris", "dodo", "fache", "fatigue")


def ecrire_tout(dossier=DOSSIER):
    os.makedirs(dossier, exist_ok=True)
    fichiers = {"logo.svg": svg_couleur(), "logo_gravure.svg": svg_gravure()}
    for h in HUMEURS:
        fichiers[f"logo_{h}.svg"] = svg_couleur(h)
    for nom, texte in fichiers.items():
        with open(os.path.join(dossier, nom), "w", encoding="utf-8") as f:
            f.write(texte)
    _icones(dossier)
    return sorted(fichiers) + ["icone.png", "icone.ico"]


def rendre_png(svg_texte: str, taille: int):
    """Rendu Qt (sans dépendance en plus) → image PIL RGBA."""
    from PIL import Image
    from PySide6.QtCore import QByteArray
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer
    QGuiApplication.instance() or QGuiApplication([])
    img = QImage(taille, taille, QImage.Format_RGBA8888)
    img.fill(0)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(QByteArray(svg_texte.encode("utf-8"))).render(p)
    p.end()
    return Image.frombuffer("RGBA", (taille, taille), bytes(img.constBits()), "raw", "RGBA", 0, 1).copy()


def _icones(dossier):
    # En petite taille, le puits devient du bruit : l'icône garde la boule seule.
    grand = rendre_png(svg_couleur(), 256)
    grand.save(os.path.join(dossier, "icone.png"))
    petit = rendre_png(svg_couleur(puits=False), 256)
    petit.save(os.path.join(dossier, "icone.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                                                           (128, 128), (256, 256)])


if __name__ == "__main__":
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    for nom in ecrire_tout():
        print(nom)
