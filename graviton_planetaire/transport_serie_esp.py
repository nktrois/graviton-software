"""Couche de transport série thread-safe pour les nœuds ESP32-C6 à trames `:<CMD>#`.

Compatible avec :
- Un vrai port `pyserial.Serial` (importé à la demande uniquement à l'ouverture d'un port réel),
- Tout flux binaire simulé exposant `.write(bytes)`, `.read(n)` (et optionnellement `.reset_input_buffer()`),
  ce qui permet des tests 100 % hors matériel.

Fournit également `identifier_noeud_esp(transport)` pour reconnaître automatiquement quel nœud
ESP32-C6 répond sur un port COM donné :
- `"train_optique"`   (`:XTS#` -> `OK DEF=... RF_POS=... ADC1=...#`)
- `"roue_2p_flipflat"` (`:FFS#` -> `OK ETAT=... FERME=...#`)
- `"environnement"`   (`:ENV#` -> `OK TAMB=... PWM=... CIEL=...#`)
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional

from .client_train_optique import TransportFn, parse_trame_kv


class TransportSerieTrame:
    """Adaptateur synchrone thread-safe envoyant `:<CMD>#` et lisant jusqu'au terminateur `#`."""

    def __init__(
        self,
        flux: Any,
        *,
        timeout_s: float = 2.0,
        max_octets: int = 256,
        encodage: str = "ascii",
    ):
        self._flux = flux
        self._timeout_s = max(0.05, float(timeout_s))
        self._max_octets = max(16, int(max_octets))
        self._encodage = encodage
        self._verrou = threading.Lock()

    @classmethod
    def ouvrir_port(cls, port: str, *, baudrate: int = 9600, timeout_s: float = 2.0) -> "TransportSerieTrame":
        """Ouvre un vrai port série via `pyserial` (jamais appelé dans les tests unitaires)."""
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise RuntimeError("pyserial est requis pour ouvrir un port COM réel") from exc
        flux = serial.Serial(port=port, baudrate=int(baudrate), timeout=0.05, write_timeout=float(timeout_s))
        return cls(flux, timeout_s=timeout_s)

    def fermer(self) -> None:
        if hasattr(self._flux, "close"):
            self._flux.close()

    def __call__(self, trame: str) -> str:
        return self.echanger(trame)

    def echanger(self, trame: str) -> str:
        cmd = trame.strip()
        if not cmd.startswith(":"):
            cmd = ":" + cmd
        if not cmd.endswith("#"):
            cmd = cmd + "#"
        payload = cmd.encode(self._encodage)

        with self._verrou:
            if hasattr(self._flux, "reset_input_buffer"):
                self._flux.reset_input_buffer()
            self._flux.write(payload)
            if hasattr(self._flux, "flush"):
                self._flux.flush()

            buf = bytearray()
            echeance = time.monotonic() + self._timeout_s
            while time.monotonic() <= echeance:
                chunk = self._flux.read(1)
                if not chunk:
                    continue
                buf.extend(chunk)
                if chunk == b"#":
                    return buf.decode(self._encodage, errors="replace").strip()
                if len(buf) >= self._max_octets:
                    raise IOError(f"Réponse série trop longue sans '#' ({len(buf)} octets)")

            raise TimeoutError(
                f"Délai dépassé ({self._timeout_s:.2f} s) sur la commande {cmd!r} "
                f"(reçu : {buf.decode(self._encodage, errors='replace')!r})"
            )


def identifier_noeud_esp(transport: TransportFn) -> Optional[str]:
    """Sonde sans effet de bord un port série pour identifier le firmware ESP32-C6 connecté.

    Retourne `"train_optique"`, `"roue_2p_flipflat"`, `"environnement"` ou `None` si inconnu.
    Aucune commande de mouvement ni d'allumage n'est envoyée (lecture seule uniquement).
    """
    sondes = (
        (":XTS#", ("DEF", "RF_POS", "ADC1"), "train_optique"),
        (":FFS#", ("ETAT", "FERME", "LUM"), "roue_2p_flipflat"),
        (":ENV#", ("TAMB", "TROSEE", "PWM", "CIEL"), "environnement"),
    )
    for cmd, cles_attendues, nom_noeud in sondes:
        try:
            champs = parse_trame_kv(transport(cmd))
        except Exception:
            continue
        if all(cle in champs for cle in cles_attendues):
            return nom_noeud
    return None
