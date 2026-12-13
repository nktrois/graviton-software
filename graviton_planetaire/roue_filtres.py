"""Roue à filtres (simulée, manuelle guidée ou motorisée ESP32-C3 série) et offsets focuser."""

from dataclasses import asdict, dataclass
import json
import os
import threading
import time

import serial
from serial.tools import list_ports

CHEMIN_FILTRES_DEFAUT = os.path.join(os.path.expanduser("~"), ".graviton_planetaire_filtres.json")

# 5 emplacements canoniques de la roue motorisée Graviton 1,25"
POSITIONS_ROUE_GRAVITON = ("UV/IR-Cut", "IR685", "CH4 889 nm", "Libre", "DARK")

FILTRES_DEFAUT = {
    "UV/IR-Cut": 0,
    "IR685": 120,
    "CH4 889 nm": 180,
    "Libre": 0,
    "DARK": 0,
    "CH4": 180,
    "L": 0,
    "R": 60,
    "G": 20,
    "B": -50,
    "L-Quad": 0,
    "CLS-CCD": 0,
}

REGLAGES_FILTRES_DEFAUT = {
    "UV/IR-Cut": (8.0, 280),
    "IR685": (20.0, 340),
    "CH4 889 nm": (350.0, 440),
    "Libre": (8.0, 280),
    "DARK": (20.0, 280),
    "CH4": (350.0, 440),
    "L": (8.0, 280),
    "R": (12.0, 300),
    "G": (10.0, 290),
    "B": (14.0, 310),
    # Ciel profond, filtres de 2" : nébuleuses en émission (L-Quad), ciel pollué (CLS-CCD).
    "L-Quad": (300000.0, 120),
    "CLS-CCD": (120000.0, 120),
}


@dataclass
class ProfilFiltre:
    nom: str
    offset_pas: int = 0          # décalage relatif par rapport au filtre de référence (en pas focuser)
    exposition_ms: float = 8.0
    gain: int = 300


def charger_profils_filtres(chemin: str = CHEMIN_FILTRES_DEFAUT) -> dict[str, ProfilFiltre]:
    base = {
        nom: ProfilFiltre(nom, off, *REGLAGES_FILTRES_DEFAUT.get(nom, (8.0, 300)))
        for nom, off in FILTRES_DEFAUT.items()
    }
    if not chemin or not os.path.isfile(chemin):
        return base
    try:
        with open(chemin, "r", encoding="utf-8") as f:
            brut = json.load(f)
        out = {}
        for d in brut:
            p = ProfilFiltre(
                nom=str(d["nom"]),
                offset_pas=int(d.get("offset_pas", 0)),
                exposition_ms=float(d.get("exposition_ms", 8.0)),
                gain=int(d.get("gain", 300)),
            )
            out[p.nom] = p
        # Filtres ajoutés depuis : proposés sans toucher aux réglages gardés.
        for nom, p in base.items():
            out.setdefault(nom, p)
        return out or base
    except Exception:
        return base


def sauver_profils_filtres(profils: dict[str, ProfilFiltre], chemin: str = CHEMIN_FILTRES_DEFAUT) -> None:
    if not chemin:
        return
    try:
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump([asdict(p) for p in profils.values()], f, indent=2, ensure_ascii=False)
    except Exception:
        pass


class RoueFiltres:
    slots_fixes: bool = False

    def filtres(self) -> list[str]: ...
    def courant(self) -> int: ...
    def aller_a(self, index: int) -> None: ...
    def en_mouvement(self) -> bool: return False
    def origine(self) -> bool: return True
    def arreter(self) -> None: pass
    def etat(self) -> dict:
        noms = self.filtres()
        idx = self.courant() if noms else 0
        return {
            "slot": idx + 1,
            "filtre": noms[idx] if 0 <= idx < len(noms) else "",
            "pas": idx * 2048,
            "en_mouvement": self.en_mouvement(),
            "origine_ok": True,
        }
    def ajouter(self, nom: str, offset_pas: int = 0) -> None: ...
    def supprimer(self, nom: str) -> None: ...
    def fermer(self) -> None: ...


_TRANSMISSIONS_DEFAUT = {
    "UV/IR-Cut": 1.0,
    "Libre": 1.0,
    "L": 1.0,
    "IR685": 0.45,
    "CH4 889 nm": 0.065,
    "CH4": 0.065,
    "DARK": 0.0,
    "R": 0.60,
    "G": 0.65,
    "B": 0.45,
    "L-Quad": 0.12,
    "CLS-CCD": 0.55,
}


class RoueFiltresSimulee(RoueFiltres):
    def __init__(self, noms=None, camera=None, offsets=None, demander_callback=None, slots_fixes: bool = False):
        self._noms = list(noms or list(FILTRES_DEFAUT.keys()))
        self._idx = 0
        self._camera = camera
        self._offsets = dict(offsets if offsets is not None else FILTRES_DEFAUT)
        self._demander = demander_callback
        self.slots_fixes = bool(slots_fixes)
        self._pas_par_slot = [i * 2048 for i in range(len(self._noms))]
        self._origine_ok = True
        self._en_mouvement = False

    @classmethod
    def graviton_5_positions(cls, camera=None, offsets=None, demander_callback=None) -> "RoueFiltresSimulee":
        """Instancie la roue simulée exactement sur les 5 emplacements physiques Graviton."""
        return cls(
            noms=list(POSITIONS_ROUE_GRAVITON),
            camera=camera,
            offsets=offsets,
            demander_callback=demander_callback,
            slots_fixes=True,
        )

    def filtres(self):
        return list(self._noms)

    def courant(self):
        return self._idx

    def en_mouvement(self) -> bool:
        return self._en_mouvement

    def position_pas(self) -> int:
        return self._pas_par_slot[self._idx] if 0 <= self._idx < len(self._pas_par_slot) else 0

    def est_dark(self) -> bool:
        return 0 <= self._idx < len(self._noms) and self._noms[self._idx].strip().upper() == "DARK"

    def aller_a(self, index: int, forcer_confirmation: bool = False):
        idx = int(index)
        if not 0 <= idx < len(self._noms):
            raise IndexError("index de filtre hors limites")
        nom = self._noms[idx]
        if self._demander is not None and (forcer_confirmation or idx != self._idx):
            self._demander(nom)
        self._idx = idx
        if self._camera is not None and hasattr(self._camera, "filtre_offset"):
            self._camera.filtre_offset = float(self._offsets.get(nom, 0))
        if self._camera is not None and hasattr(self._camera, "filtre_transmission"):
            self._camera.filtre_transmission = float(_TRANSMISSIONS_DEFAUT.get(nom, 0.85))

    def origine(self) -> bool:
        self.aller_a(0)
        self._origine_ok = True
        return True

    def arreter(self) -> None:
        self._en_mouvement = False

    def calibrer_pas(self, index: int, pas: int) -> int:
        idx = int(index)
        if not 0 <= idx < len(self._pas_par_slot):
            raise IndexError("index de filtre hors limites")
        val = int(pas) % 10240
        self._pas_par_slot[idx] = val
        return val

    def etat(self) -> dict:
        return {
            "slot": self._idx + 1,
            "filtre": self._noms[self._idx] if self._noms else "",
            "pas": self.position_pas(),
            "en_mouvement": self._en_mouvement,
            "origine_ok": self._origine_ok,
        }

    def ajouter(self, nom: str, offset_pas: int = 0):
        nom = nom.strip()
        if not nom:
            return
        if nom not in self._noms:
            self._noms.append(nom)
            self._pas_par_slot.append((len(self._noms) - 1) * 2048)
        self._offsets[nom] = int(offset_pas)

    def supprimer(self, nom: str):
        if len(self._noms) <= 1 or nom not in self._noms:
            return
        cur = self._noms[self._idx]
        idx_suppr = self._noms.index(nom)
        self._noms.pop(idx_suppr)
        if idx_suppr < len(self._pas_par_slot):
            self._pas_par_slot.pop(idx_suppr)
        self._offsets.pop(nom, None)
        self._idx = self._noms.index(cur) if cur in self._noms else 0

    def fermer(self):
        pass


class RoueFiltresSerie(RoueFiltres):
    """Pilote série du contrôleur unifié Graviton ESP32-C3 (9600 bauds, protocole W?/W1..W5/WH/WS/WF)."""

    slots_fixes = True

    def __init__(
        self,
        port: str = "",
        noms=None,
        vitesse: int = 9600,
        delai: float = 2.0,
        attente_boot: float = 3.0,
        ligne_serie=None,
    ):
        self._noms = list(noms or POSITIONS_ROUE_GRAVITON)
        self._delai = float(delai)
        self._verrou = threading.Lock()
        self._evenements: list[str] = []
        self._idx = 0
        self._pas = 0
        self._origine_ok = False
        self._en_mouvement = False

        if ligne_serie is not None:
            self._ligne = ligne_serie
            try:
                self.etat()
            except Exception:
                pass
            return

        if not port:
            raise ValueError("port série manquant pour la roue à filtres")
        self._ligne = serial.serial_for_url(port, vitesse, timeout=min(0.4, float(delai)))
        fin = time.monotonic() + float(attente_boot)
        while time.monotonic() < fin:
            if hasattr(self._ligne, "reset_input_buffer"):
                self._ligne.reset_input_buffer()
            try:
                self.etat()
                return
            except (IOError, OSError, ValueError, TimeoutError):
                time.sleep(0.25)
        self._ligne.close()
        raise IOError("la roue à filtres Graviton ne répond pas sur le port série")

    def _lire_ligne(self) -> str:
        brut = self._ligne.readline()
        if not brut:
            return ""
        if isinstance(brut, bytes):
            return brut.decode("ascii", errors="replace").strip()
        return str(brut).strip()

    def _extraire_evenement(self, prefixe: str) -> str | None:
        for i, ev in enumerate(self._evenements):
            if ev.startswith(prefixe):
                return self._evenements.pop(i)
        return None

    def _envoyer(self, cmd: str, delai: float = None) -> str:
        with self._verrou:
            self._ligne.write((cmd.strip() + "\n").encode("ascii"))
            if hasattr(self._ligne, "flush"):
                self._ligne.flush()
            fin = time.monotonic() + (self._delai if delai is None else float(delai))
            while time.monotonic() < fin:
                ligne = self._lire_ligne()
                if not ligne:
                    continue
                if ligne.startswith("@"):
                    self._evenements.append(ligne)
                    continue
                return ligne
            raise TimeoutError(f"pas de réponse série de la roue à {cmd!r}")

    def filtres(self) -> list[str]:
        return list(self._noms)

    def courant(self) -> int:
        try:
            self.etat()
        except Exception:
            pass
        return self._idx

    def etat(self) -> dict:
        rep = self._envoyer("W?")
        parts = rep.split()
        if len(parts) < 6 or parts[0] != "OK" or parts[1] != "W":
            raise IOError(f"réponse roue invalide : {rep!r}")
        slot = max(1, min(len(self._noms), int(parts[2])))
        self._idx = slot - 1
        self._pas = int(parts[3])
        self._en_mouvement = parts[4] == "1"
        self._origine_ok = parts[5] == "1"
        return {
            "slot": slot,
            "filtre": self._noms[self._idx],
            "pas": self._pas,
            "en_mouvement": self._en_mouvement,
            "origine_ok": self._origine_ok,
        }

    def en_mouvement(self) -> bool:
        try:
            return bool(self.etat()["en_mouvement"])
        except Exception:
            return self._en_mouvement

    def aller_a(self, index: int, forcer_confirmation: bool = False, attendre: bool = True, timeout: float = 25.0) -> None:
        idx = int(index)
        if not 0 <= idx < len(self._noms):
            raise IndexError("index de filtre hors limites")
        with self._verrou:
            self._extraire_evenement("@POS")
        rep = self._envoyer(f"W{idx + 1}")
        if not rep.startswith("OK"):
            raise IOError(f"échec déplacement roue : {rep!r}")
        self._en_mouvement = True
        if not attendre:
            return
        fin = time.monotonic() + float(timeout)
        while time.monotonic() < fin:
            with self._verrou:
                ev = self._extraire_evenement("@POS")
                ligne = ev if ev is not None else self._lire_ligne()
            if ligne.startswith("@POS"):
                parts = ligne.split()
                if len(parts) >= 3:
                    slot = max(1, min(len(self._noms), int(parts[1])))
                    self._idx = slot - 1
                    self._pas = int(parts[2])
                    self._en_mouvement = False
                    return
            elif ligne.startswith("@"):
                with self._verrou:
                    self._evenements.append(ligne)
            else:
                st = self.etat()
                if not st["en_mouvement"]:
                    return
                time.sleep(0.05)
        raise TimeoutError("la roue à filtres n'a pas terminé son déplacement")

    def origine(self, attendre: bool = True, timeout: float = 30.0) -> bool:
        with self._verrou:
            self._extraire_evenement("@HOME")
        rep = self._envoyer("WH")
        if rep.startswith("ERR"):
            self._origine_ok = False
            raise IOError(f"échec mise à l'origine Hall : {rep!r}")
        if rep == "OK HOME":
            self._idx = 0
            self._origine_ok = True
            self._en_mouvement = False
            return True
        if not attendre:
            return True
        fin = time.monotonic() + float(timeout)
        while time.monotonic() < fin:
            with self._verrou:
                ev = self._extraire_evenement("@HOME")
                ligne = ev if ev is not None else self._lire_ligne()
            if ligne.startswith("@HOME"):
                ok = "ERR" not in ligne
                self._origine_ok = ok
                self._en_mouvement = False
                if ok:
                    self._idx = 0
                    return True
                raise IOError("capteur Hall non détecté lors du homing (ERR HALL)")
            if ligne.startswith("@"):
                with self._verrou:
                    self._evenements.append(ligne)
            elif not ligne:
                st = self.etat()
                if not st["en_mouvement"]:
                    if not st["origine_ok"]:
                        raise IOError("capteur Hall non détecté lors du homing (ERR HALL)")
                    return True
                time.sleep(0.05)
        raise TimeoutError("délai dépassé lors de la mise à l'origine Hall")

    def arreter(self) -> None:
        rep = self._envoyer("WS")
        if not rep.startswith("OK"):
            raise IOError(f"échec arrêt roue : {rep!r}")
        self._en_mouvement = False

    def calibrer_pas(self, index: int, pas: int) -> int:
        idx = int(index)
        if not 0 <= idx < len(self._noms):
            raise IndexError("index de filtre hors limites")
        rep = self._envoyer(f"WF {idx + 1} {int(pas)}")
        parts = rep.split()
        if len(parts) < 4 or parts[0] != "OK":
            raise IOError(f"échec calibration pas : {rep!r}")
        return int(parts[3])

    def ajouter(self, nom: str, offset_pas: int = 0) -> None:
        pass

    def supprimer(self, nom: str) -> None:
        pass

    def fermer(self) -> None:
        try:
            self._ligne.close()
        except Exception:
            pass


def detecter_port_roue(vitesse: int = 9600, delai: float = 0.8) -> str | None:
    """Sonde les ports série USB-CDC disponibles et renvoie celui du contrôleur roue Graviton."""
    def _priorite(info) -> tuple[int, str]:
        vid = getattr(info, "vid", None)
        desc = f"{getattr(info, 'description', '')} {getattr(info, 'manufacturer', '')}".upper()
        if vid == 0x303A or "ESP" in desc or "JTAG" in desc:
            return (0, info.device)
        if any(k in desc for k in ("CH340", "CP210", "FTDI", "USB SERIAL")):
            return (1, info.device)
        return (2, info.device)

    for info in sorted(list_ports.comports(), key=_priorite):
        try:
            r = RoueFiltresSerie(info.device, vitesse=vitesse, delai=delai, attente_boot=delai)
            r.fermer()
            return info.device
        except Exception:
            pass
    return None


class RoueFiltresManuelle(RoueFiltres):
    """Demande à l'utilisateur (via un callback UI) de tourner le tiroir ou la roue manuelle."""

    def __init__(self, noms=None, demander_callback=None):
        self._noms = list(noms or list(FILTRES_DEFAUT.keys()))
        self._idx = 0
        self._demander = demander_callback

    def filtres(self):
        return list(self._noms)

    def courant(self):
        return self._idx

    def aller_a(self, index: int, forcer_confirmation: bool = False):
        idx = int(index)
        if not 0 <= idx < len(self._noms):
            raise IndexError("index de filtre hors limites")
        if idx == self._idx and not forcer_confirmation:
            return
        if self._demander is not None:
            self._demander(self._noms[idx])
        self._idx = idx

    def ajouter(self, nom: str, offset_pas: int = 0):
        nom = nom.strip()
        if nom and nom not in self._noms:
            self._noms.append(nom)

    def supprimer(self, nom: str):
        if len(self._noms) <= 1 or nom not in self._noms:
            return
        cur = self._noms[self._idx]
        self._noms.remove(nom)
        self._idx = self._noms.index(cur) if cur in self._noms else 0

    def fermer(self):
        pass


class GestFiltres:
    """Mémorise les offsets de focus par filtre (appris par autofocus) et décale le focuser au changement."""

    def __init__(
        self,
        roue: RoueFiltres,
        profils: dict[str, ProfilFiltre] = None,
        chemin_sauvegarde: str = "",
        *,
        age_max_ref_min: float = 15.0,
        ecart_temp_max_c: float = 0.5,
    ):
        self.roue = roue
        self.chemin_sauvegarde = chemin_sauvegarde
        self.age_max_ref_min: float = float(age_max_ref_min)
        self.ecart_temp_max_c: float = float(ecart_temp_max_c)
        noms = roue.filtres()
        self.profils = profils or {n: ProfilFiltre(n) for n in noms}
        if not getattr(roue, "slots_fixes", False):
            for n, p in self.profils.items():
                if n not in noms and hasattr(roue, "ajouter"):
                    roue.ajouter(n, p.offset_pas)
        else:
            for n in noms:
                if n not in self.profils:
                    self.profils[n] = ProfilFiltre(n, FILTRES_DEFAUT.get(n, 0), *REGLAGES_FILTRES_DEFAUT.get(n, (8.0, 280)))
        noms = roue.filtres()
        self._dernier_nom = noms[roue.courant()] if noms else None
        self.filtre_reference: str = "UV/IR-Cut" if "UV/IR-Cut" in noms else (noms[0] if noms else "")
        self.position_reference: int | None = None
        self.temps_reference: float | None = None
        self.temperature_reference_c: float | None = None
        self.dernier_refus_apprentissage: str | None = None
        self.dernier_avertissement_apprentissage: str | None = None

    def definir_reference(
        self,
        nom_filtre: str,
        position_focuser: int,
        *,
        temperature_c: float | None = None,
        instant_s: float | None = None,
    ) -> None:
        """Fixe le filtre de référence (0 pas) avec son horodatage et sa température."""
        self.filtre_reference = nom_filtre
        self.position_reference = int(position_focuser)
        self.temps_reference = float(time.time() if instant_s is None else instant_s)
        self.temperature_reference_c = None if temperature_c is None else float(temperature_c)
        self.dernier_refus_apprentissage = None
        self.dernier_avertissement_apprentissage = (
            "température de référence inconnue : dérive thermique non vérifiable"
            if temperature_c is None else None
        )
        self.memoriser_offset(nom_filtre, 0)

    def apprendre_autofocus(
        self,
        nom_filtre: str,
        position_focuser: int,
        *,
        temperature_c: float | None = None,
        instant_s: float | None = None,
        age_max_ref_min: float | None = None,
        ecart_temp_max_c: float | None = None,
    ) -> int | None:
        """Apprend l'offset focuser relatif depuis un autofocus réussi si la référence est fraîche et stable."""
        if not nom_filtre:
            return None
        pos = int(position_focuser)
        maintenant = float(time.time() if instant_s is None else instant_s)

        if nom_filtre == self.filtre_reference or not self.filtre_reference:
            self.definir_reference(nom_filtre, pos, temperature_c=temperature_c, instant_s=maintenant)
            return 0

        if self.position_reference is None:
            off_connu = int(self.profils.get(nom_filtre, ProfilFiltre(nom_filtre)).offset_pas)
            self.position_reference = pos - off_connu
            self.temps_reference = maintenant
            self.temperature_reference_c = None if temperature_c is None else float(temperature_c)
            self.dernier_refus_apprentissage = None
            self.dernier_avertissement_apprentissage = (
                "température de référence inconnue : dérive thermique non vérifiable"
                if temperature_c is None else None
            )
            self.memoriser_offset(nom_filtre, off_connu)
            return off_connu

        max_age = self.age_max_ref_min if age_max_ref_min is None else float(age_max_ref_min)
        if self.temps_reference is not None and max_age is not None and max_age >= 0.0:
            age_min = (maintenant - self.temps_reference) / 60.0
            if age_min > max_age:
                self.dernier_refus_apprentissage = f"référence trop ancienne ({age_min:.1f} min > {max_age:.1f} min)"
                self.dernier_avertissement_apprentissage = None
                return None

        max_dt = self.ecart_temp_max_c if ecart_temp_max_c is None else float(ecart_temp_max_c)
        avertissement = None
        if self.temperature_reference_c is None or temperature_c is None:
            avertissement = "vérification thermique non effectuée : température inconnue"
        elif max_dt is not None and max_dt >= 0.0:
            ecart_c = abs(float(temperature_c) - self.temperature_reference_c)
            if ecart_c > max_dt:
                self.dernier_refus_apprentissage = f"écart thermique trop grand ({ecart_c:.2f} °C > {max_dt:.2f} °C)"
                self.dernier_avertissement_apprentissage = None
                return None

        offset = pos - int(self.position_reference)
        self.dernier_refus_apprentissage = None
        self.dernier_avertissement_apprentissage = avertissement
        self.memoriser_offset(nom_filtre, offset)
        return offset

    def ajouter_filtre(self, nom: str, offset_pas: int = 0, exposition_ms: float = 8.0, gain: int = 300) -> None:
        nom = nom.strip()
        if not nom:
            raise ValueError("nom de filtre vide")
        self.profils[nom] = ProfilFiltre(nom, int(offset_pas), float(exposition_ms), int(gain))
        if hasattr(self.roue, "ajouter"):
            self.roue.ajouter(nom, int(offset_pas))
        if self.chemin_sauvegarde:
            sauver_profils_filtres(self.profils, self.chemin_sauvegarde)

    def supprimer_filtre(self, nom: str) -> None:
        if len(self.profils) <= 1:
            return
        self.profils.pop(nom, None)
        if hasattr(self.roue, "supprimer"):
            self.roue.supprimer(nom)
        if self._dernier_nom == nom:
            noms = self.roue.filtres()
            self._dernier_nom = noms[0] if noms else None
        if self.chemin_sauvegarde:
            sauver_profils_filtres(self.profils, self.chemin_sauvegarde)

    def changer(self, nom_filtre: str, focuser=None, forcer_confirmation: bool = False) -> int:
        """Passe au filtre demandé et applique la différence d'offset au focuser."""
        noms = self.roue.filtres()
        if nom_filtre not in noms:
            raise KeyError(f"filtre inconnu : {nom_filtre}")
        ancien_off = self.profils.get(self._dernier_nom, ProfilFiltre("")).offset_pas if self._dernier_nom else 0
        idx = noms.index(nom_filtre)
        try:
            self.roue.aller_a(idx, forcer_confirmation=forcer_confirmation)
        except TypeError:
            self.roue.aller_a(idx)
        nouvel_off = self.profils.get(nom_filtre, ProfilFiltre(nom_filtre)).offset_pas
        delta = nouvel_off - ancien_off
        if focuser is not None and delta != 0:
            focuser.aller_a(focuser.position() + delta)
            focuser.attendre()
        self._dernier_nom = nom_filtre
        return delta

    def memoriser_offset(self, nom_filtre: str, offset_pas: int):
        if nom_filtre not in self.profils:
            self.profils[nom_filtre] = ProfilFiltre(nom_filtre)
        self.profils[nom_filtre].offset_pas = int(offset_pas)
        if hasattr(self.roue, "_offsets"):
            self.roue._offsets[nom_filtre] = int(offset_pas)
        if self.chemin_sauvegarde:
            sauver_profils_filtres(self.profils, self.chemin_sauvegarde)
