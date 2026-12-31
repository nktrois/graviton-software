"""Point d'entrée de Graviton.exe.

Les captures, le journal de nuit et les séquences s'écrivent dans `captures/` à partir du dossier courant :
une fois emballé, on travaille dans Documents\\Graviton plutôt que dans le dossier du programme.
Sans console, un plantage au démarrage serait invisible : sa trace va dans erreur_demarrage.txt.
"""

import os
import sys
import traceback


def dossier_de_travail():
    racine = os.path.join(os.path.expanduser("~"), "Documents", "Graviton")
    os.makedirs(os.path.join(racine, "captures"), exist_ok=True)
    return racine


def lancer():
    from graviton_planetaire.app import main
    secondes = os.environ.get("GRAVITON_QUITTER_APRES_S")
    if secondes:
        # essai automatique de l'exe : démarre, puis se ferme tout seul
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
        exec_qt = QApplication.exec

        def exec_limite(*args):
            QTimer.singleShot(int(float(secondes) * 1000), QApplication.quit)
            return exec_qt()
        QApplication.exec = exec_limite
    main()


if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        os.chdir(dossier_de_travail())
        try:
            lancer()
        except SystemExit:
            raise
        except Exception:
            with open("erreur_demarrage.txt", "w", encoding="utf-8") as f:
                f.write(traceback.format_exc())
            raise
    else:
        lancer()
