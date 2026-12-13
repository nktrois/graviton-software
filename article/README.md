# Reproduire les figures et tableaux de l'article

Chaque figure et chaque chiffre de l'article Graviton (méthode des brumes, suivi, imagerie Hubble) est
produit par un script de ce dossier. Les sorties (PNG et JSON) vont dans `article/sorties/` (non versionné).

| Script | Produit | Durée indicative |
|---|---|---|
| `telecharger_hubble.py` | télécharge les 44 images Hubble publiques utilisées (archive MAST, ~2,5 Go) dans `donnees_hubble/` | selon la connexion |
| `brumes_simulation_table.py` | tableau des simulations de la méthode des brumes, figure `res_haze_simulation.png` | ~1 h |
| `brumes_opal.py` | brumes sur Hubble OPAL (10/12/2023, 12/01/2024, 31/01/2024) : une figure par date, profils en latitude, résumé JSON | ~15 min |
| `hubble_images.py` | dérotation des filtres, relief relatif de Jupiter et Saturne, tableau de super-résolution | ~5 min |
| `suivi_ablation.py` | figure et tableau du suivi prédictif (EQ5 simulée, avec et sans réseau, avec et sans Kalman) | ~30 min |
| `ciel_profond_table.py` | tableau des poses longues simulées (60, 180, 300 s ; suivi seul, loi, guidage) | ~20 min |

```bash
py -3.11 article/telecharger_hubble.py
py -3.11 article/brumes_simulation_table.py
py -3.11 article/brumes_opal.py
py -3.11 article/hubble_images.py
py -3.11 article/suivi_ablation.py
py -3.11 article/ciel_profond_table.py
```

Variables d'environnement facultatives : `GRAVITON_DONNEES` (dossier des fichiers Hubble) et
`GRAVITON_FIGURES` (dossier de sortie).

## Données

Observations du télescope spatial Hubble (NASA/ESA), archive MAST du Space Telescope Science Institute :

- Jupiter, programme OPAL GO 17495 : méthane FQ889N et continuum F631N, trois séries par date ;
  composition couleur F631N, F502N, F395N et FQ727N (10/12/2023) ;
- Saturne, programme GO 18102 (16/09/2025) : F631N, F547M, F336W, F689M, FQ889N.

La liste exacte des fichiers est dans `telecharger_hubble.py`.
