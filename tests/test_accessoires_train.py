"""Tests unitaires en simulation de la roue focale (`roue_focale.py`) et du contrôleur ADC (`adc_controleur.py`)."""

import math
import unittest

import numpy as np

from graviton_planetaire.adc_controleur import ADCSimule, ControleurADC, pre_reglage_analytique
from graviton_planetaire.client_environnement import (
    ClientEnvironnementSerie,
    StationEnvironnementSimulee,
)
from graviton_planetaire.client_train_optique import (
    CANAL_LED_BLANC,
    CANAL_LED_IR740,
    CANAL_LED_IR880,
    ClientRoue2PFlipFlatSerie,
    ClientTrainOptiqueSerie,
    FlipFlatMF90Simule,
    NoeudTrainOptiqueSimule,
    canal_led_pour_filtre,
    parse_trame_kv,
)
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.roue_focale import (
    GestRoueFocale,
    RoueFocaleSimulee,
    calculer_facteur_paraxial,
    profils_focale_defaut,
)


def _image_planete_dispersive(dx_rb: float, dy_rb: float, taille: int = 128) -> np.ndarray:
    """Génère un disque planétaire RGB synthétique affecté d'une dispersion R-B `(dx_rb, dy_rb)` px."""
    yy, xx = np.mgrid[0:taille, 0:taille].astype(np.float32)
    cx = cy = taille / 2.0
    r_disque = 18.0
    img = np.zeros((taille, taille, 3), dtype=np.uint8)
    for canal, mult in ((0, +0.5), (1, 0.0), (2, -0.5)):
        dist = np.hypot(xx - (cx + mult * dx_rb), yy - (cy + mult * dy_rb))
        profil = np.clip(1.0 - (dist / r_disque) ** 6, 0.0, 1.0)
        img[..., canal] = np.clip(profil * 220.0 + 5.0, 0, 255).astype(np.uint8)
    return img


class TestRoueFocale(unittest.TestCase):
    def test_formules_paraxiales_barlow_et_reducteur(self):
        # Barlow f_B = -40 mm à d = 25 mm -> M = 1 + 25/40 = 1.625×
        m, df_b = calculer_facteur_paraxial(25.0, -40.0)
        self.assertAlmostEqual(m, 1.625, places=4)
        self.assertAlmostEqual(df_b, 25.0 * 25.0 / 65.0, places=4)

        # Réducteur f_R = 90 mm à d = 25 mm -> R = 1 - 25/90 = 0.7222×
        r, df_r = calculer_facteur_paraxial(25.0, 90.0)
        self.assertAlmostEqual(r, 1.0 - 25.0 / 90.0, places=4)
        self.assertAlmostEqual(df_r, 25.0 * 25.0 / 65.0, places=4)

        # d >= f_R interdit (divergence)
        with self.assertRaises(ValueError):
            calculer_facteur_paraxial(90.0, 90.0)

    def test_changement_echelle_focuser_garde_thermique_et_choix_auto(self):
        roue = RoueFocaleSimulee()
        profils = profils_focale_defaut()
        profils["Reducteur"].offset_pas = -1200
        profils["Barlow"].offset_pas = +900
        gest = GestRoueFocale(roue, profils, focale_native_mm=1800.0, pixel_um=2.9)
        foc = FocuserSimule(position=30000, vitesse=1e7, jeu=0)

        # Tant que non validées sur ciel, Barlow et Réducteur ne sont pas choisis automatiquement
        self.assertEqual(gest.choisir_position("planete", "UV/IR-Cut", seeing_bon=True), "Natif")
        self.assertEqual(gest.choisir_position("galaxie", "L-Quad"), "Natif")

        # Après validation sur ciel : Réducteur pour galaxies, Barlow pour planètes UV/IR-Cut si bon seeing, jamais en CH4
        profils["Reducteur"].valide_sur_ciel = True
        profils["Barlow"].valide_sur_ciel = True
        self.assertEqual(gest.choisir_position("galaxie", "L-Quad"), "Reducteur")
        self.assertEqual(gest.choisir_position("planete", "UV/IR-Cut", seeing_bon=True), "Barlow")
        self.assertEqual(gest.choisir_position("planete", "CH4 889 nm", seeing_bon=True), "Natif")

        # Bascule vers Barlow déplace le focuser de +900 pas et met à jour l'échelle arcsec/px
        ech_natif = gest.echelle_arcsec_px()
        gest.changer("Barlow", focuser=foc)
        self.assertEqual(foc.position(), 30900)
        self.assertAlmostEqual(gest.echelle_arcsec_px(), ech_natif / 1.6, places=4)

        # Garde thermique : refuse un écart > 0,5 °C, accepte <= 0,5 °C
        ok_ko, msg_ko = gest.apprendre_offset("Barlow", 31000, 30000, temperature_c=8.9, temp_ref_c=8.0)
        self.assertFalse(ok_ko)
        self.assertIn("thermique", msg_ko.lower())
        ok_ok, _ = gest.apprendre_offset("Barlow", 31050, 30000, temperature_c=8.3, temp_ref_c=8.0)
        self.assertTrue(ok_ok)
        self.assertEqual(profils["Barlow"].offset_pas, 1050)


class TestControleurADC(unittest.TestCase):
    def test_neutre_automatique_en_cp_et_proche_ir(self):
        adc = ADCSimule()
        adc.positionner(30.0, -30.0)
        ctrl = ControleurADC(adc)
        self.assertTrue(ctrl.doit_etre_neutre("galaxie", "UV/IR-Cut"))
        self.assertTrue(ctrl.doit_etre_neutre("planete", "IR685"))
        self.assertTrue(ctrl.doit_etre_neutre("planete", "CH4 889 nm"))
        self.assertFalse(ctrl.doit_etre_neutre("planete", "UV/IR-Cut"))

        res = ctrl.preparer_pour_cible("planete", "CH4", hauteur_deg=35.0, angle_parallactique_deg=20.0)
        self.assertEqual(res.statut, "neutre")
        self.assertTrue(res.cible_autorisee)
        self.assertTrue(adc.neutre_confirme)

    def test_boucle_fermee_converge_vers_optimal_avec_mesurer_dispersion(self):
        adc = ADCSimule(amplitude_prisme_px=2.5)
        ctrl = ControleurADC(adc, seuil_optimal_px=0.35, max_iterations=8, gain_boucle=0.8)
        # Dispersion atmosphérique réelle simulée : (+2.4, -1.5) px
        disp_atmo = (2.4, -1.5)

        def capture_sim():
            px, py = adc.vecteur_prisme_px()
            return _image_planete_dispersive(disp_atmo[0] + px, disp_atmo[1] + py)

        res = ctrl.preparer_pour_cible(
            "planete", "UV/IR-Cut", hauteur_deg=30.0, angle_parallactique_deg=15.0, capture_fn=capture_sim
        )
        self.assertEqual(res.statut, "optimal")
        self.assertTrue(res.cible_autorisee)
        self.assertIsNotNone(res.dispersion_finale_px)
        self.assertLess(res.dispersion_finale_px, 0.35)

    def test_panne_adc_repli_neutre_sans_arreter_la_nuit(self):
        adc = ADCSimule(en_panne=True, panne_neutre=False)
        ctrl = ControleurADC(adc)
        # En planétaire couleur : panne moteur -> repli neutre confirmé -> cible sautée proprement
        res_pl = ctrl.preparer_pour_cible("planete", "UV/IR-Cut", hauteur_deg=30.0, angle_parallactique_deg=10.0)
        self.assertEqual(res_pl.statut, "repli_neutre")
        self.assertFalse(res_pl.cible_autorisee)
        self.assertTrue(adc.neutre_confirme)

        # En ciel profond / IR685 juste après : neutre déjà confirmé -> cible autorisée !
        res_ir = ctrl.preparer_pour_cible("planete", "IR685", hauteur_deg=30.0, angle_parallactique_deg=10.0)
        self.assertEqual(res_ir.statut, "neutre")
        self.assertTrue(res_ir.cible_autorisee)

    def test_pre_reglage_analytique_suit_hauteur_et_parallactique(self):
        t1_bas, t2_bas = pre_reglage_analytique(20.0, 25.0)
        t1_haut, t2_haut = pre_reglage_analytique(75.0, 25.0)
        # À basse hauteur, l'ouverture est plus forte (|cos alpha| plus grand) qu'au zénith
        c_bas = abs(math.cos(math.radians((t1_bas - t2_bas) / 2.0)))
        c_haut = abs(math.cos(math.radians((t1_haut - t2_haut) / 2.0)))
        self.assertGreater(c_bas, c_haut)
        self.assertAlmostEqual((t1_bas + t2_bas) / 2.0, 25.0, places=4)


class TestClientsSerieTrainOptique(unittest.TestCase):
    def test_parse_trame_et_selection_canal_led(self):
        self.assertEqual(parse_trame_kv("OK#"), {})
        self.assertEqual(parse_trame_kv("OK POS=2 PAS=5120 MVT=0 HOM=1 ERR=0#")["PAS"], 5120)
        with self.assertRaises(IOError):
            parse_trame_kv("ERR_OUVERT#")
        with self.assertRaises(IOError):
            parse_trame_kv("OK POS=1")  # '#' manquant

        self.assertEqual(canal_led_pour_filtre("UV/IR-Cut"), CANAL_LED_BLANC)
        self.assertEqual(canal_led_pour_filtre("L-Quad"), CANAL_LED_BLANC)
        self.assertEqual(canal_led_pour_filtre("IR685"), CANAL_LED_IR740)
        self.assertEqual(canal_led_pour_filtre("CH4 889 nm"), CANAL_LED_IR880)

    def test_client_train_optique_homing_deplacement_et_defaut_electrique(self):
        sim = NoeudTrainOptiqueSimule()
        cli = ClientTrainOptiqueSerie(sim.traiter_commande)

        # Déplacement interdit avant homing Hall
        with self.assertRaises(IOError):
            cli.aller_position_focale(1)
        with self.assertRaises(IOError):
            cli.positionner_adc_deg(15.0, -15.0)

        # Homing + déplacements nominaux
        st_rf = cli.homing_roue_focale()
        self.assertTrue(st_rf.homing_ok)
        st_rf = cli.aller_position_focale(2)
        self.assertEqual(st_rf.position, 2)

        st_adc = cli.homing_adc()
        self.assertTrue(st_adc.neutre_confirme)
        st_adc = cli.positionner_adc_deg(22.5, -18.5)
        self.assertAlmostEqual(st_adc.theta1_deg, 22.5, places=1)
        self.assertAlmostEqual(st_adc.theta2_deg, -18.5, places=1)
        self.assertFalse(st_adc.neutre_confirme)

        # Verrouillage défaut électrique -> refuse tout mouvement jusqu'à réarmement avec alim saine
        sim.defaut_electrique = True
        sim.alim_saine = False
        self.assertTrue(cli.statut_global().defaut_electrique)
        with self.assertRaises(IOError):
            cli.aller_position_focale(0)
        with self.assertRaises(IOError):
            cli.rearmer()

        sim.alim_saine = True
        self.assertTrue(cli.rearmer())
        self.assertFalse(cli.statut_global().defaut_electrique)
        self.assertEqual(cli.aller_position_focale(0).position, 0)

    def test_client_roue_2p_et_verrouillages_flip_flat(self):
        sim = FlipFlatMF90Simule()
        cli = ClientRoue2PFlipFlatSerie(sim.traiter_commande)

        # Roue 2" : homing requis, puis position 6 (DARK) accessible
        with self.assertRaises(IOError):
            cli.aller_filtre(6)
        self.assertTrue(cli.homing_roue_filtres().homing_ok)
        self.assertEqual(cli.aller_filtre(6).position, 6)

        # Flip-Flat : LEDs interdites tant que capot ouvert (côté client ET côté firmware)
        self.assertFalse(cli.est_ferme())
        with self.assertRaises(IOError):
            cli.eclairer_pour_filtre("UV/IR-Cut", pwm=180)
        with self.assertRaises(IOError):
            cli.envoyer(":FFL0,180#")  # ERR_OUVERT# direct firmware

        # Fermeture confirmée Reed -> éclairage IR685 (canal 1) puis CH4 (canal 2) confirmé par photorésistance
        self.assertTrue(cli.fermer_capot())
        self.assertTrue(cli.est_ferme())
        self.assertTrue(cli.eclairer_pour_filtre("IR685", pwm=160))
        self.assertTrue(cli.lumiere_confirmee())
        self.assertEqual(cli.etat_flip_flat().led_canal, CANAL_LED_IR740)

        self.assertTrue(cli.eclairer_pour_filtre("CH4 889 nm", pwm=210))
        self.assertEqual(cli.etat_flip_flat().led_canal, CANAL_LED_IR880)

        # Ouverture coupe automatiquement les LEDs
        self.assertTrue(cli.ouvrir_capot())
        self.assertFalse(cli.est_ferme())
        self.assertFalse(cli.lumiere_confirmee())
        self.assertEqual(cli.etat_flip_flat().led_pwm, 0)

    def test_flip_flat_pannes_reed_et_photoresistance(self):
        # Panne capteur Reed : fermer_capot retourne False et les LEDs restent strictement interdites
        ff_reed_ko = FlipFlatMF90Simule(panne_reed=True)
        self.assertFalse(ff_reed_ko.fermer_capot())
        self.assertFalse(ff_reed_ko.est_ferme())
        with self.assertRaises(IOError):
            ff_reed_ko.eclairer_pour_filtre("UV/IR-Cut", pwm=150)

        # Panne photorésistance : LED commandée mais non confirmée -> IOError
        ff_lum_ko = FlipFlatMF90Simule(panne_photores=True)
        self.assertTrue(ff_lum_ko.fermer_capot())
        with self.assertRaises(IOError):
            ff_lum_ko.eclairer_pour_filtre("L-Quad", pwm=150)


class TestClientEnvironnement(unittest.TestCase):
    def test_telemetrie_repli_20pct_coupure_35c_pluie_et_defaut(self):
        sim = StationEnvironnementSimulee()
        cli = ClientEnvironnementSerie(sim.traiter_commande)

        # Régime nominal : ciel CLAIR, PWM proportionnel ~50 %
        tel = cli.lire_telemetrie()
        self.assertEqual(tel.etat_ciel, "CLAIR")
        self.assertTrue(cli.ciel_exploitable())
        self.assertFalse(tel.mode_repli_sonde)
        self.assertGreaterEqual(tel.pwm_pct, 45)
        self.assertLessEqual(tel.pwm_pct, 55)

        # Perte sonde tube DS18B20 -> repli sûr 20 %
        sim.ds18b20_ok = False
        tel = cli.lire_telemetrie()
        self.assertTrue(tel.mode_repli_sonde)
        self.assertEqual(tel.pwm_pct, 20)

        # Coupure dure à 35 °C même en mode manuel 100 %
        sim.ds18b20_ok = True
        sim.t_tube_c = 35.5
        cli.regler_pwm_manuel(100)
        tel = cli.lire_telemetrie()
        self.assertTrue(tel.coupure_surchauffe)
        self.assertEqual(tel.pwm_pct, 0)
        cli.mode_auto()

        # Pluie -> CIEL=PLUIE, ciel non exploitable et chauffage 0 %
        sim.t_tube_c = 7.7
        sim.pluie = True
        self.assertTrue(cli.pluie_detectee())
        self.assertFalse(cli.ciel_exploitable())
        self.assertEqual(cli.lire_telemetrie().pwm_pct, 0)

        # Surintensité INA219 -> verrouillage défaut jusqu'à réarmement avec courant sain
        sim.pluie = False
        sim.courant_chauff_ma = 2600.0
        self.assertTrue(cli.lire_telemetrie().defaut_electrique)
        with self.assertRaises(IOError):
            cli.rearmer()
        sim.courant_chauff_ma = 700.0
        self.assertTrue(cli.rearmer())
        self.assertFalse(cli.lire_telemetrie().defaut_electrique)
        self.assertGreater(cli.lire_telemetrie().pwm_pct, 0)


if __name__ == "__main__":
    unittest.main()
