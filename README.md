# Projet Arbovirus — Sénégal

Analyse de quatre investigations d'épidémies d'arboviroses au Sénégal, cartographie et modèle de prédiction du diagnostic.

| Épidémie | Lieu | Année | Patients testés | Cas confirmés |
|---|---|---|---|---|
| Dengue | Louga | 2017 | 39 | 2 |
| Dengue | Touba | 2018 | 585 | 175 |
| Chikungunya | Kédougou | 2023 | 208 | 99 |
| Fièvre de la Vallée du Rift | Saint-Louis | 2025 | 1 140 | 158 |

## Installation

```bash
pip install -r requirements.txt
```

## Ordre d'exécution

Ouvrir chaque notebook depuis le dossier du projet et faire **Exécuter tout**, dans cet ordre :

1. `01_decoupage.ipynb`: découpe `data/base_brute.xlsx` en un fichier par épidémie
2. `01_profil_Dengue.ipynb`: profils Dengue Louga 2017 et Touba 2018
3. `profil_chikungunya_2023.ipynb`: profil Chikungunya Kédougou 2023
4. `profil_rift_2025.ipynb`: profil FVR Saint-Louis 2025
5. `cartes_arbovirus.ipynb`: cartes par département et district
6. `modele1_arbovirus.ipynb`: modèle IA (entraînement, évaluation, importance des variables, sauvegarde)

Puis lancer le tableau de bord :

```bash
streamlit run dashboard.py
```

## Organisation des dossiers

```
data/       bases Excel, base fusionnée, fonds de carte (shapefiles), modèle sauvegardé
Figures/    graphiques descriptifs des profils (dengue17_*, dengue18_*, chik23_*, rift25_*)
cartes/     cartes (carte_*) et figures du modèle IA (ia_*)
```

## Remarques

- **Modèle sauvegardé** : `data/modele_arbovirus.pkl` dépend de la version de scikit-learn. Si le dashboard n'arrive pas à le charger, il ré-entraîne automatiquement le même modèle au démarrage (quelques secondes). Vous pouvez aussi ré-exécuter `modele1_arbovirus.ipynb`.
- **Base fusionnée** : `data/BASE_FUSIONNEE_ARBOVIRUS.xlsx` est utilisée telle quelle. Le code qui la construit à partir des 4 bases n'est pas dans le projet. Il serait utile de l'ajouter pour que tout soit reproductible.
- **Interprétation du modèle** : c'est un outil d'aide à l'orientation, pas un outil de diagnostic. Voir la section *Conclusion et limites* du notebook.
