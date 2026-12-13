# Protocole de terrain : du montage à la première vraie nuit

L'ordre compte : chaque étape vérifie ce dont la suivante a besoin, et la monture ne fait un vrai GOTO qu'une
fois le sens des axes et la position de départ sûrs. Chaque étape dit quoi faire, à quoi ressemble la
réussite, et ce qui est enregistré pour les articles. Lancer Graviton en mode labo (raccourci
« Graviton (labo) », ou `--labo`) : tout est noté au fil de la nuit dans `Documents/Graviton/captures/labo_…`.

En cas de souci, garder le dossier `labo_…` de la séance et noter l'heure : le journal suffit en général
pour comprendre ce qui s'est passé.

## Avant de sortir

- [ ] Firmware de la monture **0.3.3 ou plus** flashé (les versions avant 0.3.2 envoient les GOTO en AD dans
      le mauvais sens) ; flasher l'ESP32-C6 avec `FlashMode=dio`, le mode par défaut le fait redémarrer en boucle.
- [ ] ASTAP installé avec une base d'étoiles (D80 pour les petits champs, W08 en secours) ; page
      Équipement, bouton « Tester » à côté d'ASTAP.
- [ ] Caméra planétaire sur un **port USB 3** (en USB 2, la fenêtre 640×480 plafonne vers 130 images/s au
      lieu de bien plus, et le plein capteur à 2 images/s).
- [ ] Site d'observation saisi une fois dans Graviton (il reste sur le PC, jamais dans le dépôt).
- [ ] Batterie ou secteur pour toute la nuit, câbles USB attachés à la monture (ils ne doivent pas tirer
      au retournement).

## Étape 0 — À l'intérieur, moteurs seuls

But : le sens de chaque axe, sans risque.

1. Moteurs branchés, pas encore sur la monture (ou embrayages desserrés). Page Équipement,
   « Tester les moteurs » : chaque axe tourne de quelques degrés puis revient.
2. Regarder le **sens**, une fois la monture montée (étape 1, embrayages serrés, tube pointé vers l'est
   à mi-hauteur) : avec la raquette, « ouest » doit emmener le tube vers l'ouest, comme le ciel tourne, et
   « nord » doit le rapprocher de l'étoile polaire. Sinon : `INVERSER_RA` ou `INVERSER_DEC` dans
   `firmware/monture/config.h`, puis reflasher.

Réussite : les deux axes bougent et reviennent à leur point de départ ; le sens se confirme à l'étape 1.

Les résultats de chaque séance sont notés dans [`ESSAIS_TERRAIN.md`](ESSAIS_TERRAIN.md), avec la passation
pour la séance suivante.

## Étape 1 — De jour, monture montée, sans ciel

But : position de départ, GOTO et butées sans rien qui cogne.

1. Monture mise en station grossièrement (pied vers le nord, à la boussole), contrepoids en bas, tube vers
   le pôle : c'est la **position de départ**. Connexion avec « Monture au départ : position de départ ».
2. La fenêtre avant le premier mouvement demande les vérifications (embrayages serrés, STOP à portée, rien
   autour) : les faire vraiment.
3. Vérifier le sens des axes à la raquette (étape 0, point 2).
4. GOTO vers une cible haute à l'est, puis haute à l'ouest, en gardant la main sur STOP. Vérifier qu'aucun
   câble ne tire et que le tube ne touche pas le pied, surtout près du méridien.
5. « Parquer » (raquette) : retour à la position de départ.

Réussite : les GOTO vont du bon côté et s'arrêtent seuls, le parcage revient au départ. Noter tout contact
ou câble tendu (et l'heure).

## Étape 2 — Première nuit : les bases

But : pointage, suivi, mise au point, résolution astrométrique.

1. **Mise en station** (page du même nom) : trois résolutions, puis corriger aux vis jusqu'à l'erreur
   affichée la plus faible possible.
2. **GOTO + résolution** sur trois étoiles brillantes réparties dans le ciel ; à chaque fois, noter l'écart
   avant correction (affiché après la résolution) puis synchroniser.
3. **Autofocus sur étoiles** (ciel profond) ou au contraste (planète) : la courbe en V doit être nette, et
   deux autofocus de suite doivent tomber à quelques pas l'un de l'autre.
4. **Suivi sans guidage** : une étoile pendant 10 minutes, poses de quelques secondes ; le graphe de suivi
   donne la dérive et l'erreur périodique brutes.

Pour les articles : écart de pointage avant/après résolution, erreur périodique brute (RMS en ″), courbes
d'autofocus et répétabilité.

## Étape 3 — Nuit planétaire

But : la chaîne complète sur une planète, et les mesures du banc.

1. Jupiter ou Saturne au GOTO, centrage, autofocus au contraste avec maintien du centrage.
2. Panneau **Muon Planétaire** : appliquer la fenêtre de capture conseillée.
3. Vidéos SER de 60 à 90 s dans chaque filtre (sans filtre ou UV/IR-cut, IR685, CH4), avec les décalages
   de mise au point par filtre. Regarder le compteur d'**images perdues** : il doit rester à zéro.
4. Mode labo : bancs 1 (focuser), 2 (monture) et 3 (suivi prédictif : sans correction, apprentissage, puis
   avec correction) si la nuit le permet.

Pour les articles : SER multi-filtres dont le CH4 (méthode des brumes), seeing mesuré, erreur de suivi
sans et avec la loi apprise.

## Étape 4 — Nuit ciel profond

1. File de cibles de la soirée, séquence avec autofocus périodique.
2. Darks, flats et darks de flat (cadre « Darks et flats ») à la même température et la même pose.
3. Si la cible passe le méridien : retournement (monture qui connaît le côté du pilier) ou arrêt au méridien
   (vérifier qu'il se déclenche).
4. Parcage automatique à l'aube.

## Ce qu'on rapporte

- Les dossiers `Documents/Graviton/captures/labo_…` (journal CSV, événements, autofocus, guidage) ;
- les SER et FITS de la nuit ;
- quelques lignes : conditions (seeing, vent, Lune), ce qui a marché, ce qui a cassé et à quelle heure.

C'est la matière du journal des versions (`CHANGELOG.md`) avant la 1.0.0, et des articles.
