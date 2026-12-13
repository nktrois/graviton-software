# Suivi en ciel profond

> **Chiffres de simulation** (`graviton_planetaire/ciel_profond_simulation.py`). Ils servent à choisir
> la méthode et ses réglages ; rien n'est encore mesuré sous le ciel.

Graviton n'est plus limité au planétaire : la même loi de suivi apprise (vis, dérive, filtre de Kalman,
voir [SUIVI_PREDICTIF.md](SUIVI_PREDICTIF.md)) sert aux poses longues sur galaxies et nébuleuses.

## Ce qui a été ajouté

| Brique | Fichier | Rôle |
|---|---|---|
| Mesure sur plusieurs étoiles | `ciel_profond.SuiviEtoiles` | décalage du champ par la médiane des étoiles appariées ; grand saut rattrapé par corrélation de phase sur les étoiles seules |
| Position quelle que soit la cible | `ciel_profond.CentreChamp` | disque si planète ou Lune, sinon champ d'étoiles ; utilisé pour la calibration, l'apprentissage de la loi, le recalage de phase et le guidage |
| Guidage prédictif | `ciel_profond.GuidageEtoiles` | corrections de type PHD2 (hystérésis en AD, Déc qui résiste aux changements de sens) **et** loi apprise envoyée par `:Tc#`, recalée par les mêmes mesures |
| Guidage par les poses | `ciel_profond.GuidageParPoses` | une seule caméra : chaque pose longue mesure le décalage des étoiles, recale la loi et recentre le champ |
| Tri des poses | `ciel_profond.qualite_etoiles` | FWHM et allongement médians des étoiles |
| Empilement | `stacking.empiler_poses_longues` | recalage sur les étoiles appariées (et non plus sur le « centre du disque », sans sens pour un champ d'étoiles) |
| Séquenceur | `sequenceur.py` | en poses longues sans planète dans le champ, et avec une loi apprise : guidage par les poses automatique |
| FITS | `capture.ecrire_fits` | mot-clé `ROWORDER = 'TOP-DOWN'` (voir plus bas) |
| Catalogue de cibles | `catalogue_ciel.py` | 62 objets Messier/NGC (galaxies, nébuleuses, planétaires, amas), précession J2000 → date, hauteur, passage au méridien, cadrage selon le profil |
| Autofocus sur étoiles | `autofocus.autofocus_etoiles` | HFR médian des étoiles, courbe en V (HFR² parabolique), balayage large puis fin |
| Journal labo | `journal_nuit.py` | toute la nuit en direct dans `captures/nuit_…` (voir plus bas) |
| Mise en station | `mise_en_station.py` | axe AD mesuré en trois résolutions astrométriques, réglage suivi en direct |
| Nuit complète | `app._lancer_nuit_cible`, `sequenceur.py` | GOTO, autofocus, centrage, poses, autofocus si le HFR grossit, arrêt automatique |
| Caméra ZWO | `camera.CameraZWO` | aperçu vidéo 8 bits, poses longues en pose unique 16 bits brutes, binning, température |
| Sécurité | `catalogue_ciel.verifier_pointage` | GOTO refusé près du Soleil et sous l'horizon |
| Retournement au méridien | `retournement.py` | GOTO de l'autre côté du pilier, guidage inversé, centrage, autofocus |

## Résultats en simulation

EQ5 simulée (scénario de `pec_simulation` : harmoniques de la vis ~20″ crête à crête, points durs, cycle
moteur, dérive avec courbure, seeing 0,6″ + 0,35″ corrélé). Loi apprise sur un tour de vis avant la
séance. 16 poses, 3 tirages. **Flou** : écart-type de la position de l'étoile pendant chaque pose
(médiane des poses), en secondes d'arc. **Dérive** : décalage maximal du champ entre la première et la
dernière pose.

| Pose | Sans correction | Loi seule | Loi + recalage par les poses | Guidage classique | Guidage + loi |
|---|---|---|---|---|---|
| 60 s | 0,78 · 14″ | **0,21** · 3,6″ | **0,21** · 2,2″ | 0,48 · 0,7″ | 0,27 · 0,5″ |
| 180 s | 2,70 · 58″ | 0,50 · 20″ | 0,50 · 3,9″ | 0,54 · 0,4″ | **0,31** · 0,2″ |
| 300 s | 4,86 · 117″ | 0,99 · 51″ | 0,99 · 5,8″ | 0,55 · 0,3″ | **0,35** · 0,2″ |

- **Une seule caméra** : pour des poses jusqu'à ~2 min, la loi apprise seule donne des étoiles plus fines
  que le guidage classique, et le recalage par les poses empêche le champ de dériver. Au-delà, le flou
  monte (la dérive non corrigée pendant la pose s'accumule).
- **Avec une caméra de guidage** : la loi en anticipation permet de guider plus doucement (poses de
  guidage de 4 s, correction à 30 %) sans poursuivre le seeing. Meilleur réglage trouvé sans la loi
  (2 s, 50 %) : 0,54″ à 180 s ; avec la loi : 0,31″.
- Réglages par défaut : `ReglagesGuidage.classique()` sans loi, `ReglagesGuidage.avec_loi()` avec.

Refaire le tableau :

```bash
py -3.11 -c "from graviton_planetaire.ciel_profond_simulation import comparer, Seance; print(comparer(seance=Seance(pose_s=180, nb_poses=16)))"
```

## Mode d'emploi

1. **Calibrer** les axes sur le champ d'étoiles (comme sur une planète : bouton de calibration).
2. **Apprendre la loi** sur une étoile ou un champ d'étoiles bien visible en poses courtes, au moins un
   tour de vis (10 min sur l'EQ5).
3. Choisir :
   - **une seule caméra** : lancer les poses longues ; le séquenceur recale la loi après chaque pose ;
   - **caméra de guidage** : mode « caméra de suivi » ; la loi reste active et continue d'apprendre.
4. Le dithering réinitialise la référence du guidage par les poses.

## Matériel réel : ce qui change

- **Paquet `zwoasi`** obligatoire pour une caméra ZWO (`pip install zwoasi`, il est dans `requirements.txt`). Le SDK
  `ASICamera2.dll` est trouvé tout seul s'il est installé avec ASIStudio, SharpCap, FireCapture ou NINA.
- **Poses longues en 16 bits** : en pose unique (snapshot du SDK), pas en vidéo. Sur une caméra couleur, la
  matrice de Bayer est gardée brute, comme dans NINA ; son motif est écrit dans le FITS (`BAYERPAT`) pour
  que Siril ou PixInsight dématricent. Les mesures de Graviton (étoiles, guidage, empilement) se font sur une
  moyenne 2 × 2 qui efface le damier sans changer l'échelle.
- **Fenêtre de capture matérielle en planétaire** : la caméra ne lit que la zone autour de la planète (256 × 256 par défaut), donc seule cette zone passe par l'USB et la cadence monte. Sans guidage, la fenêtre suit la planète qui dérive, sans couper la vidéo. Le capteur entier est rendu à la fin.
- **Empilement des poses longues sans remplir la mémoire** : tant que les poses tiennent dans 1,5 Go, empilement en mémoire comme avant ; au-delà, elles sont relues depuis les FITS en deux passes (moyenne et dispersion de chaque pixel, puis moyenne sans les valeurs à plus de 2,5 écarts-types : avions, satellites, pixels chauds). Les poses d'après un retournement sont remises à l'endroit grâce à `PIERSIDE`.
- **SER en brut de Bayer** sur une caméra couleur : un octet par pixel (format lu par AutoStakkert), trois
  fois moins de données que la couleur calculée ; Graviton dématrice à la lecture pour son empilement.
- **Bande passante USB au maximum** et images perdues suivies (notées dans le journal s'il y en a).
  Mesuré sur une ASI585MC branchée en USB 2 : 2 i/s en plein capteur, 132 i/s en fenêtre 640 × 480 et
  347 i/s en 320 × 240 (56 et 228 avec la bande passante à 40 %) ; en capture SER par Graviton, 116 et
  256 i/s sans image perdue. En USB 3, caméra seule en brut : 47 i/s en plein capteur, 91 en 1920 × 1080,
  134 en 1280 × 720, 193 en 640 × 480, 347 en 320 × 240 (limite du capteur), sans image perdue.
- **Empilement SER relu depuis le disque** : la netteté de chaque image en une passe, puis seules les meilleures sont chargées (budget de 1,5 Go). Une capture plein capteur ne remplit plus la mémoire.
- **L'aperçu reste en vidéo 8 bits**, en pose courte (2 s en ciel profond) pour viser et faire la mise au point.
- **Le profil pilote le matériel** : binning de la caméra, focale et pixel de l'astrométrie, en-tête FITS
  (`FOCALLEN`, `XPIXSZ`, `XBINNING`, `INSTRUME`, `TELESCOP`, `CCD-TEMP`, `HFR`, `STARS`). Un avertissement
  s'affiche si la caméra annonce une taille de pixel différente de celle du profil.
- **ASTAP rend du J2000** : la position est ramenée à la date avant de synchroniser la monture (sinon
  22′ d'erreur en 2026, deux fois le champ du Mak), et l'estimation lui est envoyée en J2000.

## Sécurité du GOTO

Avant chaque GOTO, centrage, spirale ou mosaïque : refus à moins de 10° du Soleil, confirmation entre 10°
et 20° quand il est levé (obturateur, filtre solaire, oculaire retiré), refus sous l'horizon, confirmation
sous 10° de hauteur. En simulation, seulement un avis : le vrai ciel du moment n'y a pas de sens.

## Mise en station

Page **Mise en station** : pointer une zone à 30–60° de hauteur, cliquer **Mesurer l'erreur**. Graviton
résout le champ, tourne l'axe AD de 30° (réglable), résout, recommence. Dans le repère du sol, ces trois
visées sont sur un cône autour de l'axe réel de la monture : l'axe est la normale au plan des trois
points. L'écart au pôle visible (relevé par la réfraction, ~1′ à 45° de latitude) donne l'erreur en hauteur
et en azimut, avec le sens où tourner chaque vis.

**Suivre le réglage en direct** : une résolution par seconde ou deux. Le dernier point, tourné autour de
l'ancien axe du temps écoulé, donne la position attendue ; l'écart avec la position mesurée est la
rotation que l'on vient d'appliquer avec les vis (autour de l'axe est-ouest et de la verticale), appliquée
à l'axe. Pas besoin de voir la Polaire.

Vérifié sur des visées synthétiques (axe retrouvé à 0,3′ près jusqu'à 2° d'erreur, réglage suivi à moins
de 1′) et en simulation complète (0,4′ trouvés pour une monture parfaite). Pas encore sur le vrai ciel.

## Nuit complète sur une cible

Page **Ciel ce soir**, cadre « Nuit complète » : pose, nombre maximal de poses, dithering, seuil de HFR.
Le bouton enchaîne GOTO, autofocus sur étoiles (avant le centrage : en début de nuit une mise au point
lointaine ne laisserait pas d'étoiles à résoudre), centrage astrométrique, puis les poses. Pendant les
poses :

- recentrage du champ après chaque pose (et recalage de la loi si elle est apprise) ;
- autofocus refait quand le HFR dépasse de 15 % (réglable) celui du début, deux poses de suite ;
- retournement au méridien si la monture sait dire de quel côté du pilier elle est (voir plus bas) ;
- erreur caméra (câble USB, pose qui ne revient pas) : deux nouveaux essais, caméra ZWO reconnectée entre
  les deux ; si la panne dure, arrêt avec la raison, poses déjà faites empilées, monture parquée ;
- erreur série avec la monture pendant un guidage ou un dithering : notée dans le journal, ce guidage-là
  est sauté, la nuit continue ;
- arrêt avant la pose suivante si le Soleil remonte à moins de 12° sous l'horizon, si la cible passe sous
  20°, ou, pour une monture qui ne donne pas son côté, 10 min après le passage au méridien (le tube
  viendrait toucher le trépied). Le suivi est alors coupé.

## Nuit à plusieurs cibles

Sous le cadre « Nuit complète », la **file de cibles** : « Ajouter la cible choisie » garde la cible du
tableau avec les réglages du moment (pose, nombre, dithering, seuil de HFR). « Lancer la file » fait la
première (GOTO, autofocus, centrage, poses) ; quand ses poses sont finies, qu'elle passe sous 20° ou
atteint le méridien sans retournement possible, Graviton passe à la suivante sans parquer. L'aube, une
panne caméra, un retournement refusé ou l'arrêt demandé terminent la file, et la monture est parquée.
La file sert au ciel profond ; les planètes se capturent en SER depuis la page Capture.

## Retournement au méridien

Avant le méridien, le tube est à l'ouest du pilier et regarde vers l'est. Cinq minutes après le passage
de la cible, Graviton refait un GOTO sur la même cible : la monture passe de l'autre côté. Il vérifie
ensuite qu'elle s'est bien retournée (commande LX200 `:Gm#`, que donne OnStep). L'image a tourné de
180° :

- la calibration du guidage est inversée (les impulsions restent en coordonnées du ciel, seul le capteur
  a tourné), sans recalibrer ;
- le champ est recentré par astrométrie (ASTAP rend l'angle, le recentrage marche dans les deux sens) ;
- l'autofocus est refait : sur un Maksutov, le miroir primaire bascule au retournement et la mise au
  point bouge ;
- les poses d'après le retournement sont retournées de 180° avant l'empilement. Les FITS bruts gardent
  leur sens et portent `PIERSIDE` (`WEST` puis `EAST`) pour Siril ou PixInsight.

Si la monture se retourne seule pendant le suivi (retournement automatique d'OnStep), le changement de
côté est vu avant la pose suivante et traité de la même façon. Si elle refuse ou reste du même côté
(limite de méridien trop grande), la nuit s'arrête avec la raison.

Une monture qui ne répond pas à `:Gm#` n'est jamais retournée et garde l'arrêt au méridien. Le firmware
ESP32 Graviton sait le faire depuis sa v0.3 : Graviton lui envoie la date, l'heure et le site à la
connexion (`:SC`, `:SL`, `:SG`, `:Sg`, `:St`), et la monture choisit seule le côté du pilier au GOTO ;
elle coupe aussi le suivi 15 min après le méridien si personne ne la retourne.

## Qualité des poses et empilement en direct

Chaque pose longue reçoit une note (`qualite_nuit.py`), affichée dans la liste « Qualité des poses »,
écrite dans le journal labo et dans le FITS (`QUALITE`) : nombre d'étoiles, HFR, fond du ciel. Les trois
premières bonnes poses servent de référence (de nouveau après un autofocus ou un retournement) ; une pose
qui perd la moitié de ses étoiles, ou dont les étoiles brillantes perdent la moitié de leur éclat, est
notée « nuages » ; des étoiles 30 % plus grosses donnent « floue ». Ce n'est qu'une indication : le suivi
tient sous les nuages, la séquence continue.

**Empilement en direct** : la pile se construit pose après pose (alignement sur les étoiles, rejet des
avions et satellites dès cinq poses) et se regarde avec le bouton de bascule de la vue. Les poses
« nuages » n'y entrent pas. L'empilement final de fin de nuit reste fait sur toutes les poses.

**Seeing en planétaire** : pendant une capture SER, netteté des détails du disque toutes les cinq
images, en indice sur 100 (100 = meilleure image de la capture), affichée en direct ; le résumé va dans
le journal labo.

## Profils optiques

Un profil = un télescope + une caméra (focale, diamètre, pixel, taille du capteur, binning, usage). Le
logiciel n'arrive qu'avec des exemples ; bouton **Profils…** à côté du choix du profil : ajouter,
modifier, supprimer. **Remplir depuis la caméra connectée** lit les pixels et la taille du capteur dans
le SDK : il ne reste que la focale et le diamètre à saisir, avec l'échantillonnage et le champ calculés
en direct. Quand une caméra branchée ne correspond pas au profil choisi, Graviton propose de lui en
créer un. Les profils de chacun restent dans `~/.graviton_profils.json`, sur son PC.

## Caméra refroidie (ASI Pro)

Page **Équipement**, cadre « Refroidissement » (`refroidissement.py`) : consigne (−10 °C par défaut),
**Refroidir** descend par paliers de 2 °C par minute pour que la fenêtre du capteur ne s'embue pas,
**Réchauffer puis arrêter** remonte doucement vers l'ambiante avant de couper. Le chauffage anti-buée de
la fenêtre se règle à côté. La température et la puissance du refroidissement s'affichent en continu ;
`CCD-TEMP` et `SET-TEMP` vont dans chaque FITS. Un dark n'est appliqué qu'à une pose faite à 2 °C près de
sa température. Vérifié contre un faux SDK refroidi, pas encore avec la caméra branchée.

Filtres de 2″ ajoutés : L-Quad (nébuleuses en émission, poses de 300 s par défaut) et CLS-CCD (ciel
pollué, 120 s).

## Darks et flats

Page **Séquences**, cadre « Darks et flats » (`calibration.py`) :

- **Darks** : tube bouché, même temps de pose et même gain que la nuit (ceux du cadre « Nuit complète »).
  Médiane de la série = dark maître : courant d'obscurité, pixels chauds et lueur d'ampli de la caméra
  non refroidie.
- **Flats** : écran blanc ou ciel du crépuscule devant le tube, mise au point inchangée. Le temps de pose
  se règle seul (fond vers 45 % du maximum), puis Graviton demande de reboucher le tube pour les **darks
  de flat**, au même temps de pose, qui retirent l'offset des flats. Sur une caméra couleur, le flat est
  normalisé canal par canal de la matrice de Bayer : il corrige le vignetage et les poussières sans
  toucher à la balance des couleurs.
- Correction sur le brut, avant le dématriçage : (brut − dark) / flat. Les FITS écrits restent bruts
  (comme NINA) ; la correction sert aux mesures et à l'empilement de Graviton.
- Sans bias séparé, un dark n'est appliqué qu'à une pose de même temps de pose (à 10 % près), sinon il
  est laissé de côté et c'est signalé.
- Maîtres enregistrés dans `captures/maitres` (`Documents\Graviton\captures\maitres` pour l'exe),
  rechargés au démarrage.

## Mise au point qui suit la température

Un Maksutov se contracte en refroidissant. À chaque autofocus réussi, Graviton note la température du
capteur et la position du focuser (`~/.graviton_mise_au_point.json`, hors dépôt). La pente (pas par °C)
se mesure à l'intérieur de chaque nuit, la position absolue pouvant changer d'une nuit à l'autre. Dès
qu'elle est connue (4 autofocus sur au moins 1,5 °C d'écart), la nuit complète déplace le focuser de
pente × ΔT quand la température a bougé d'un demi-degré, sans attendre que les étoiles grossissent.
L'autofocus sur le HFR reste là en secours.

## Aller sur une cible

Page **Ciel ce soir** : planètes et objets du catalogue triés par hauteur, avec le passage au méridien
(heure UTC) et le cadrage pour le profil choisi (« bien cadré », « petit », « mosaïque »). On peut aussi
taper un nom (M51, NGC 891, Hélice) ou des coordonnées J2000 (`05h35m17 -05°23'28`).
**GOTO puis résoudre et centrer** pointe la monture puis corrige l'erreur de pointage par astrométrie.
Choisir une planète passe en profil planétaire, choisir un objet du ciel profond passe en ciel profond.

Les coordonnées du catalogue sont amenées à la date (précession) : entre 2000 et 2026 un objet se décale
d'environ 22′, plus que le champ du Mak. Le calcul retombe sur l'exemple 21.b de Meeus à mieux de 2″.
Les positions J2000 du catalogue ont été saisies à la minute d'arc près ; l'astrométrie fait le reste.

Le site (latitude, longitude) se règle dans la même page et reste dans `~/.graviton_site.json`, sur le PC.

## Autofocus sur les étoiles

En profil ciel profond, le bouton Autofocus mesure le HFR (rayon contenant la moitié du flux) médian des
étoiles à chaque position. Loin du foyer les étoiles deviennent des beignets mais le HFR reste mesurable,
ce qui n'est pas le cas du contraste. Le HFR² suit une parabole de la position : son minimum donne le
foyer. Balayage large, recentrage si le minimum est au bord, puis balayage fin autour du minimum.
En simulation : foyer trouvé à moins de 10 pas (21 353 et 21 358 pour 21 350).

L'aperçu en ciel profond utilise une pose courte (2 s) pour viser et faire la mise au point ; la pose
longue du profil (120 s) ne sert qu'à la capture.

## Journal labo

Case **Journal labo** dans le bandeau (ou `python -m graviton_planetaire --labo`) : chaque nuit va dans
`captures/nuit_AAAAMMJJ_HHMMSS/`, écrit ligne par ligne pendant la nuit.

| Fichier | Contenu |
|---|---|
| `session.json` | profil optique, échantillonnage, champ, matériel, version du logiciel |
| `images.csv` | pose, gain, filtre, focuser, netteté, nombre d'étoiles, FWHM (px et ″), HFR, allongement (4 lignes/s au plus) |
| `guidage.csv` | décalage mesuré (px), erreur AD/Déc (″), impulsion envoyée (″), compensation prédite par la loi (″/s) |
| `autofocus.csv` | chaque point de chaque balayage (méthode, filtre, position, mesure) et la position retenue |
| `evenements.csv` | connexion, changement de profil, GOTO, résolution (réussie ou non), autofocus |
| `telemetrie_moteurs.csv` | positions et compensation des moteurs à 5 Hz, latences série |

Ce sont les données dont l'article a besoin pour la validation sur le ciel : RMS du guidage avec et sans
loi, FWHM au fil de la nuit, courbes d'autofocus par filtre.

## ASTAP (résolution astrométrique)

Graviton appelle ASTAP en ligne de commande (`astrometrie.resoudre_astap`) pour le GOTO précis et le
recentrage. Il le cherche dans le `PATH`, dans `C:\Program Files\astap` et dans
`%LOCALAPPDATA%\Programs\astap` (délai de résolution : 60 s).

- Programme : `astap_setup.exe` (projet officiel `sourceforge.net/projects/astap-program`).
- Bases d'étoiles : **D80** pour un champ très étroit (Mak 150/1800 + ASI715MC : ~0,18° × 0,10°),
  **D50** pour un champ moyen, **W08** pour les grands champs (chercheur, caméra de guidage).

## Orientation des fichiers FITS

La norme FITS place la ligne du **bas** en premier ; Graviton écrit celle du haut. Sans indication, les
autres logiciels (ASTAP, Siril, PixInsight) affichent les poses de Graviton en miroir, ce qui inverse
aussi les angles de résolution. Graviton écrit maintenant `ROWORDER = 'TOP-DOWN'`, le mot-clé utilisé par
NINA et les pilotes de caméras. À la lecture, un fichier déclaré `BOTTOM-UP` est remis à l'endroit ; un
fichier sans le mot-clé est lu comme avant (fichiers Graviton antérieurs).

## Limites connues

- Rien n'est mesuré sur la vraie EQ5 en poses longues.
- La simulation suppose une mesure de champ parfaite à 0,05″ près sur une pose longue ; le seeing et la
  mise au point réelle la dégraderont.
- Retournement au méridien vérifié en simulation et contre le firmware v0.3 compilé pour PC, pas
  encore sur la vraie EQ5.
- Le solveur local (simulation) rate encore environ un champ sur sept quand le catalogue est très dense
  (aucune fausse solution sur 180 essais). Sur le vrai ciel, c'est ASTAP qui résout.
- Le pilote ZWO a été vérifié contre un faux SDK qui imite `zwoasi`, pas encore avec la caméra branchée.
- La mise en station n'a pas encore été essayée sur le vrai ciel.
- La simulation de champ d'étoiles perd les étoiles très défocalisées (plus de beignet visible) : le
  balayage large de l'autofocus sur étoiles ne voit les étoiles qu'à ±800 pas du foyer environ.
- Le guidage par les poses ne corrige rien **pendant** la pose : au-delà de ~2 min, une caméra de
  guidage reste préférable.
