"""Focuser : le boîtier Graviton (protocole Moonlite) ou un focuser simulé."""

import threading
import time

import serial


class Focuser:
    position_max = 60000

    def position(self) -> int: ...
    def aller_a(self, position: int) -> None: ...
    def en_mouvement(self) -> bool: ...
    def arreter(self) -> None: ...
    def definir_position(self, position: int) -> None: ...
    def demande_autofocus(self) -> bool: return False
    def telemetrie(self) -> dict: return {"pos": int(self.position()), "cible": int(self.position()), "en_mouvement": bool(self.en_mouvement()), "optique": float(self.position()), "jeu": 0, "rtt_ms": 0.0}
    def fermer(self) -> None: ...

    def attendre(self, delai_max: float = 120.0, pas: float = 0.05) -> None:
        fin = time.monotonic() + delai_max
        while self.en_mouvement():
            if time.monotonic() > fin:
                raise TimeoutError("le focuser n'a pas fini son mouvement")
            time.sleep(pas)


class FocuserMoonlite(Focuser):
    """Parle au firmware Graviton par USB, comme le ferait NINA."""

    def __init__(self, port: str, vitesse: int = 9600, delai: float = 0.25, attente_boot: float = 8.0):
        self._ligne = serial.serial_for_url(port, vitesse, timeout=delai)   # COM14, /dev/ttyUSB0 ou socket://…
        self._verrou = threading.Lock()
        self._verrou_prio = threading.Lock()
        self._prioritaires = 0
        self._delai_defaut = float(delai)
        # L'ESP32 redémarre à l'ouverture du port et joue son animation (~5 s) avant d'écouter
        fin = time.monotonic() + attente_boot
        while time.monotonic() < fin:
            self._ligne.reset_input_buffer()
            try:
                self.position()
                return
            except (IOError, ValueError):
                time.sleep(0.3)
        self._ligne.close()
        raise IOError("le focuser ne répond pas après le démarrage")

    def signaler_commande_prioritaire(self) -> None:
        """Indique au polling qu'une commande prioritaire va être envoyée."""
        pass

    def _commande(
        self,
        texte: str,
        reponse: bool = False,
        *,
        prioritaire: bool = False,
        delai: float | None = None,
    ) -> str:
        verrou_prio = getattr(self, "_verrou_prio", None)
        if prioritaire and verrou_prio is not None:
            with verrou_prio:
                self._prioritaires = getattr(self, "_prioritaires", 0) + 1
        elif not prioritaire:
            # Laisse passer toute commande de mouvement prioritaire avant d'acquérir le port série
            fin_ceder = time.monotonic() + 0.05
            while getattr(self, "_prioritaires", 0) > 0 and time.monotonic() < fin_ceder:
                time.sleep(0.002)
        try:
            with self._verrou:
                ancien_timeout = getattr(self._ligne, "timeout", None)
                changer = delai is not None and ancien_timeout is not None and abs(float(delai) - float(ancien_timeout)) > 1e-4
                if changer:
                    self._ligne.timeout = float(delai)
                try:
                    if reponse and hasattr(self._ligne, "reset_input_buffer"):
                        self._ligne.reset_input_buffer()
                    self._ligne.write(f":{texte}#".encode("ascii"))
                    if not reponse:
                        return ""
                    brut = self._ligne.read_until(b"#").decode("ascii", "replace")
                finally:
                    if changer:
                        self._ligne.timeout = ancien_timeout
            if not brut.endswith("#"):
                raise IOError(f"pas de réponse du focuser à {texte}")
            return brut[:-1]
        finally:
            if prioritaire and verrou_prio is not None:
                with verrou_prio:
                    self._prioritaires = max(0, getattr(self, "_prioritaires", 1) - 1)

    def position(self, delai: float | None = None) -> int:
        return int(self._commande("GP", True, prioritaire=False, delai=delai), 16)

    def aller_a(self, position: int) -> None:
        p = max(0, min(self.position_max, int(position)))
        self._commande(f"SN{p:04X}", prioritaire=True)
        self._commande("FG", prioritaire=True)

    def en_mouvement(self, delai: float | None = None) -> bool:
        return self._commande("GI", True, prioritaire=False, delai=delai) == "01"

    def arreter(self) -> None:
        self._commande("FQ", prioritaire=True)

    def definir_position(self, position: int) -> None:
        self._commande(f"SP{int(position):04X}", prioritaire=True)

    def demande_autofocus(self, delai: float | None = None) -> bool:
        return self._commande("GA", True, prioritaire=False, delai=delai) == "01"

    def telemetrie(self, delai: float | None = None) -> dict:
        t0 = time.perf_counter()
        pos = self.position(delai=delai)
        mv = self.en_mouvement(delai=delai)
        try:
            cible = int(self._commande("GN", True, prioritaire=False, delai=delai), 16)
        except Exception:
            cible = pos
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        return {"pos": pos, "cible": cible, "en_mouvement": mv, "optique": float(pos), "jeu": 0, "rtt_ms": round(rtt_ms, 2)}

    def fermer(self) -> None:
        self._ligne.close()


class FocuserSimule(Focuser):
    """Un focuser qui se déplace à vitesse constante, avec un jeu mécanique."""

    def __init__(self, position: int = 20000, vitesse: float = 4000.0, jeu: int = 40):
        self._position = float(position)
        self._cible = float(position)
        self._vitesse = vitesse
        self._jeu = jeu
        self._optique = float(position)  # ce que voit vraiment l'optique, jeu compris
        self._dernier = time.monotonic()
        self._verrou = threading.Lock()

    def _avancer(self) -> None:
        maintenant = time.monotonic()
        dt = maintenant - self._dernier
        self._dernier = maintenant
        ecart = self._cible - self._position
        pas = max(-self._vitesse * dt, min(self._vitesse * dt, ecart))
        self._position += pas
        if self._position > self._optique:
            self._optique = self._position
        elif self._position < self._optique - self._jeu:
            self._optique = self._position + self._jeu

    def position(self) -> int:
        with self._verrou:
            self._avancer()
            return int(round(self._position))

    def position_optique(self) -> float:
        with self._verrou:
            self._avancer()
            return self._optique

    def aller_a(self, position: int) -> None:
        with self._verrou:
            self._avancer()
            self._cible = float(max(0, min(self.position_max, int(position))))

    def en_mouvement(self) -> bool:
        with self._verrou:
            self._avancer()
            return abs(self._cible - self._position) > 0.5

    def arreter(self) -> None:
        with self._verrou:
            self._avancer()
            self._cible = self._position

    def definir_position(self, position: int) -> None:
        with self._verrou:
            decalage = position - self._position
            self._position += decalage
            self._cible = self._position
            self._optique += decalage

    def telemetrie(self) -> dict:
        with self._verrou:
            self._avancer()
            return {
                "pos": int(round(self._position)),
                "cible": int(round(self._cible)),
                "en_mouvement": abs(self._cible - self._position) > 0.5,
                "optique": round(float(self._optique), 2),
                "jeu": int(self._jeu),
                "rtt_ms": 0.1,
            }

    def fermer(self) -> None:
        pass
