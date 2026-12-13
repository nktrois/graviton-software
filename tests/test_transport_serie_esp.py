"""Tests unitaires en simulation du transport série ESP32-C6 (`transport_serie_esp.py`)."""

from collections import deque
import unittest

from graviton_planetaire.client_environnement import ClientEnvironnementSerie, StationEnvironnementSimulee
from graviton_planetaire.client_train_optique import (
    ClientRoue2PFlipFlatSerie,
    ClientTrainOptiqueSerie,
    FlipFlatMF90Simule,
    NoeudTrainOptiqueSimule,
)
from graviton_planetaire.transport_serie_esp import TransportSerieTrame, identifier_noeud_esp


class _FluxSerieSimule:
    """Flux binaire en mémoire imitant `pyserial.Serial` sans aucun port COM réel."""

    def __init__(self, handler_fn, *, tronquer_diese: bool = False, muet: bool = False):
        self._handler = handler_fn
        self._tronquer_diese = bool(tronquer_diese)
        self._muet = bool(muet)
        self._rx: deque[int] = deque()
        self._tx = bytearray()
        self.ferme = False

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def write(self, data: bytes) -> int:
        self._tx.extend(data)
        if b"#" in self._tx:
            trame = bytes(self._tx).decode("ascii")
            self._tx.clear()
            if not self._muet:
                rep = self._handler(trame)
                if self._tronquer_diese and rep.endswith("#"):
                    rep = rep[:-1]
                self._rx.extend(rep.encode("ascii"))
        return len(data)

    def read(self, n: int = 1) -> bytes:
        out = bytearray()
        for _ in range(n):
            if not self._rx:
                break
            out.append(self._rx.popleft())
        return bytes(out)

    def close(self) -> None:
        self.ferme = True


class TestTransportSerieESP(unittest.TestCase):
    def test_identification_automatique_des_trois_noeuds_esp32(self):
        t_train = TransportSerieTrame(_FluxSerieSimule(NoeudTrainOptiqueSimule().traiter_commande), timeout_s=0.2)
        t_roue = TransportSerieTrame(_FluxSerieSimule(FlipFlatMF90Simule().traiter_commande), timeout_s=0.2)
        t_env = TransportSerieTrame(_FluxSerieSimule(StationEnvironnementSimulee().traiter_commande), timeout_s=0.2)
        t_inconnu = TransportSerieTrame(_FluxSerieSimule(lambda _cmd: "ERR_CMD#"), timeout_s=0.2)

        self.assertEqual(identifier_noeud_esp(t_train), "train_optique")
        self.assertEqual(identifier_noeud_esp(t_roue), "roue_2p_flipflat")
        self.assertEqual(identifier_noeud_esp(t_env), "environnement")
        self.assertIsNone(identifier_noeud_esp(t_inconnu))

    def test_clients_haut_niveau_fonctionnent_sur_transport_flux_octets(self):
        flux_train = _FluxSerieSimule(NoeudTrainOptiqueSimule().traiter_commande)
        cli_train = ClientTrainOptiqueSerie(TransportSerieTrame(flux_train, timeout_s=0.2))
        self.assertTrue(cli_train.homing_roue_focale().homing_ok)
        self.assertEqual(cli_train.aller_position_focale(2).position, 2)

        flux_ff = _FluxSerieSimule(FlipFlatMF90Simule().traiter_commande)
        cli_ff = ClientRoue2PFlipFlatSerie(TransportSerieTrame(flux_ff, timeout_s=0.2))
        self.assertTrue(cli_ff.fermer_capot())
        self.assertTrue(cli_ff.eclairer_pour_filtre("CH4 889 nm", pwm=200))

        flux_env = _FluxSerieSimule(StationEnvironnementSimulee().traiter_commande)
        cli_env = ClientEnvironnementSerie(TransportSerieTrame(flux_env, timeout_s=0.2))
        self.assertEqual(cli_env.lire_telemetrie().etat_ciel, "CLAIR")

    def test_timeout_sur_carte_muette_ou_trame_tronquee(self):
        t_muet = TransportSerieTrame(_FluxSerieSimule(lambda _c: "OK#", muet=True), timeout_s=0.06)
        with self.assertRaises(TimeoutError):
            t_muet(":ENV#")

        t_tronque = TransportSerieTrame(
            _FluxSerieSimule(StationEnvironnementSimulee().traiter_commande, tronquer_diese=True),
            timeout_s=0.06,
        )
        with self.assertRaises(TimeoutError):
            t_tronque(":SKY#")


if __name__ == "__main__":
    unittest.main()
