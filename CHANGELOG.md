# Journal des versions

Les numéros suivent [SemVer](https://semver.org/lang/fr/). La version 1.0.0 viendra après la validation sur
le vrai ciel.

## Non publié

- **Premier essai terrain** : autofocus complet sur le vrai matériel (Maksutov 150/1800,
  ASI585MC, focuser Graviton en USB), de jour sur des branches d'arbre. Deux autofocus à 14 et 46 pas du
  foyer de référence (largeur de la courbe : 363 pas). Limite observée : la mesure de netteté planétaire
  est instable sur une cible sombre sur fond clair. Détails, chiffres et images : `docs/ESSAIS_TERRAIN.md`.
- **Deuxième essai terrain** : jeu du focuser mesuré à 257 ± 20 pas (5 + 5 balayages
  alternés, dérive du foyer retirée par l'ajustement). L'approche finale de l'autofocus passe de 120 à
  400 pas. Sur une scène qui remplit le champ, la mesure planétaire échoue même sur l'image inversée (sa
  zone couvre toute l'image) : nouvelle case **« Cible terrestre de jour »** qui mesure la netteté sur toute
  l'image (Tenengrad), la mesure de référence des deux séances. L'affichage en négatif reste disponible.
- **Butées de la monture** : outil de relevé aux moteurs `outils/releve_butees.py` (mouvement seulement
  touche tenue). Premier relevé : AD de −80,8° à +65,0° au pôle, et une zone où le moteur DEC
  touche le moteur AD. Détails dans `docs/ESSAIS_TERRAIN.md`. Relevé assisté `outils/explorer_zones.py` :
  l'outil choisit les combinaisons (AD, DEC), l'opérateur tient une touche pour avancer et marque les contacts. Les butées ne sont pas appliquées par
  le firmware : **pas de GOTO sans surveillance.**
- **Interface** : l'indicateur d'humeur lit l'état de la monture dans le cache de l'interrogateur au lieu
  d'une lecture série supplémentaire.

## 0.9.0 — novembre 2026 (préversion, non publiée)

Tout est vérifié en simulation complète et par 212 tests automatiques. Sur du vrai matériel : caméra
ZWO ASI585MC (vidéo, SER brut, fenêtre matérielle) et monture ESP32 (firmware v0.3, axes testés à vide).
Rien n'est encore validé sur le ciel.

- **Matériel** : focuser Moonlite, monture LX200 (firmware Graviton v0.3 ou OnStep), caméras ZWO
  (vidéo 8 bits, poses 16 bits brutes, fenêtre matérielle, refroidissement des ASI Pro), roues à filtres ;
  **ASCOM Alpaca** pour le matériel des autres marques.
- **Planétaire** : autofocus au contraste avec maintien du centrage, capture SER, qualité de chaque image,
  seeing, ADC, filtres et décalages de mise au point, suivi prédictif, empilement, cartographie des brumes
  par la rotation (bande du méthane).
- **Ciel profond** : autofocus sur étoiles (HFR), GOTO et résolution astrométrique, mise en station,
  retournement au méridien, nuit complète avec file de cibles et parcage, darks, flats et darks de flat,
  empilement depuis le disque et en direct, mise au point qui suit la température.
- **Interface** : profils optiques, pages planétaire et ciel profond, ciel du soir avec la Lune, raquette,
  mascotte, français et anglais, plugins (Muon Planétaire et Muon Ciel profond fournis).
- **Labo** : journal de nuit `--labo` et bancs d'essais qui produisent les tableaux de l'article.
- **Terrain** : protocole de la première nuit (`docs/PROTOCOLE_TERRAIN.md`), clé USB hors ligne qui emporte
  aussi les profils, le site et les réglages ; version du logiciel notée dans chaque journal labo.
- **Anglais** : messages composés et fenêtres de message traduits (modèles à trous dans `en.json`).
- **Monture, essayée avec le vrai firmware** : les tests branchent maintenant Graviton sur le firmware compilé
  pour PC (`tests/firmware_pc.py`). Ils ont révélé que les GOTO en AD partaient en miroir et que la position
  annoncée après un mouvement manuel était inversée (corrigé dans le firmware 0.3.2, et dans la monture
  simulée qui avait la même erreur). Bouton N arrêté au pôle (firmware 0.3.1). Homme mort : la monture arrête
  un mouvement manuel si Graviton cesse de le confirmer (plantage, USB débranché ; firmware 0.3.3), et la
  raquette s'arrête quand la fenêtre perd le focus.
