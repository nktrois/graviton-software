"""Le vrai firmware de la monture, compilé pour PC, branché sur Graviton comme un port série.

Le dépôt matériel `graviton-hardware` (`graviton-public` sur ce poste), ou le dépôt désigné par
GRAVITON_DEPOT_MATERIEL, contient le firmware et sa version PC (`firmware/tests/monture_pc.cpp`, port série sur stdin/stdout). On extrait la
branche voulue sans toucher à la copie de travail, on compile avec g++, et un petit relais TCP permet à
MontureLX200 de l'ouvrir par `socket://127.0.0.1:<port>`. Ainsi le logiciel et le firmware sont essayés
ensemble, comme sur la vraie carte.
"""

from collections import deque
import hashlib
import io
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tarfile
import tempfile
import threading
import time

RACINE = Path(__file__).resolve().parents[1]


def depot_materiel():
    override = os.environ.get("GRAVITON_DEPOT_MATERIEL")
    if override:
        return Path(override)
    voisins = ("graviton-public", "graviton-hardware")
    for nom in voisins:
        candidat = RACINE.parent / nom
        if (candidat / ".git").exists():
            return candidat
    try:
        # Copie de travail rangée ailleurs : chercher à côté du dépôt principal.
        git_dir = subprocess.check_output(
            ["git", "-C", str(RACINE), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            text=True, stderr=subprocess.DEVNULL).strip()
        racine_partagee = Path(git_dir).parent.parent
        for nom in voisins:
            candidat = racine_partagee / nom
            if (candidat / ".git").exists():
                return candidat
    except (OSError, subprocess.CalledProcessError):
        pass
    return RACINE.parent / voisins[0]


DEPOT = depot_materiel()
BRANCHE = os.environ.get("GRAVITON_BRANCHE_FIRMWARE", "main")
CACHE = os.path.join(tempfile.gettempdir(), "graviton_firmware_pc")


# Sans les butées de courses.h, et avec un moteur AD non inversé : la monture générique des essais du protocole.
GENERIQUE = ("-DBUTEES_MECA_QUALIFIEES=0", "-DSENS_AD_INVERSE=0", "-DMICROPAS_DEC=64")


class FirmwareIndisponible(Exception):
    pass


def compiler(*, depot=None, revision=None, options=GENERIQUE) -> str:
    """Chemin de l'exécutable du firmware PC (recompilé seulement si le commit a changé)."""
    depot = DEPOT if depot is None else Path(depot)
    revision = BRANCHE if revision is None else revision
    if not (depot / ".git").exists():
        raise FirmwareIndisponible(f"dépôt matériel introuvable : {depot}")
    gpp = shutil.which("g++")
    if not gpp:
        raise FirmwareIndisponible("g++ introuvable")
    try:
        commit = subprocess.run(["git", "-C", depot, "rev-parse", "--verify", f"{revision}^{{commit}}"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except subprocess.CalledProcessError:
        raise FirmwareIndisponible(f"révision {revision} introuvable dans {depot}") from None
    dossier = os.path.join(CACHE, commit[:12] + ("" if options == GENERIQUE else "_" + hashlib.sha1(" ".join(options).encode()).hexdigest()[:8]))
    exe = os.path.join(dossier, "monture_pc.exe" if os.name == "nt" else "monture_pc")
    if os.path.isfile(exe):
        return exe
    archive = subprocess.run(["git", "-C", depot, "archive", "--format=tar", commit, "firmware"],
                             capture_output=True, check=True).stdout
    os.makedirs(dossier, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as t:
        t.extractall(dossier)
    r = subprocess.run([gpp, "-std=c++17", "-O2", *(("-pthread",) if os.name != "nt" else ()), *options, "-o", exe, os.path.join(dossier, "firmware", "tests", "monture_pc.cpp")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise FirmwareIndisponible("compilation du firmware PC impossible :\n" + r.stderr[-2000:])
    return exe


class MonturePC:
    """Lance le firmware PC et l'expose sur un port TCP local ; `url` s'ouvre avec MontureLX200."""

    def __init__(self, acceleration: float = 1.0, *, compter_pas: bool = False, depot=None, revision=None, options=GENERIQUE):
        exe = compiler(depot=depot, revision=revision, options=options)
        env = dict(os.environ, GRAVITON_ACCELERE=str(acceleration))
        self._pas = deque(maxlen=256)
        self._verrou_pas = threading.Lock()
        self._lire_pas = None
        if compter_pas:
            env["GRAVITON_COMPTER_PAS"] = "1"
        self.proc = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE if compter_pas else None, env=env, bufsize=0)
        if compter_pas:
            self._lire_pas = threading.Thread(target=self._lire_compteurs, daemon=True)
            self._lire_pas.start()
        self.serveur = socket.socket()
        self.serveur.bind(("127.0.0.1", 0))
        self.serveur.listen(1)
        self.url = f"socket://127.0.0.1:{self.serveur.getsockname()[1]}"
        self._client = None
        threading.Thread(target=self._relayer, daemon=True).start()

    def _lire_compteurs(self):
        with io.BufferedReader(self.proc.stderr) as erreurs:
            for ligne in erreurs:
                champs = ligne.split()
                if len(champs) == 3 and champs[0] == b"PAS":
                    with self._verrou_pas:
                        self._pas.append((time.monotonic(), int(champs[1]), int(champs[2])))

    def echantillons_pas(self, depuis: float = 0.0) -> list[tuple[float, int, int]]:
        """Échantillons horodatés des fronts STEP signés (AD, DEC), distincts de :GS#."""
        with self._verrou_pas:
            return [point for point in self._pas if point[0] >= depuis]

    def _relayer(self):
        try:
            self._client, _ = self.serveur.accept()
        except OSError:
            return
        threading.Thread(target=self._vers_firmware, daemon=True).start()
        while True:
            octets = self.proc.stdout.read1(4096) if hasattr(self.proc.stdout, "read1") else self.proc.stdout.read(1)
            if not octets:
                break
            try:
                self._client.sendall(octets)
            except OSError:
                break

    def _vers_firmware(self):
        while True:
            try:
                octets = self._client.recv(4096)
            except OSError:
                break
            if not octets:
                break
            try:
                self.proc.stdin.write(octets)
                self.proc.stdin.flush()
            except OSError:
                break

    def arreter(self):
        for s in (self._client, self.serveur):
            try:
                if s is not None:
                    s.close()
            except OSError:
                pass
        self.proc.kill()
        self.proc.wait(5)
        self.proc.stdin.close()
        self.proc.stdout.close()
        if self._lire_pas is not None:
            self._lire_pas.join(5)
