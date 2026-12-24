# Corrections apportées au pipeline P01

Chaque limite relevée dans la revue critique (slide 10) a une correction dans le code.

| Limite | Correction | Fichier |
|---|---|---|
| Fichier lu en latin-1 (« Â£ » au lieu de « £ ») | Lecture en UTF-8, contrôle automatique | `preprocessing/step01_audit_and_raw.py` |
| Balise `<PHONE>` lue comme le mot « phone » par TF-IDF (5 des 7 fausses alertes) | Balises en un seul mot : `xxphone`, `xxurl`, `xxid`. Numéro collé à des lettres (« 08452810075over18 ») désormais masqué | `preprocessing/step02_mask_identifiers.py` |
| Clé de campagne = 6 premiers mots exacts (5 051 campagnes pour 5 169 messages) | Campagnes par similarité du texte entier (cosinus sur n-grammes de caractères, seuil 0,70) : 167 campagnes de 2 messages ou plus, regroupant 475 messages | `preprocessing/step03_group_and_split.py` |
| Mesure « campagnes inédites » tautologique | Retirée, remplacée par un test de robustesse sur des variantes orthographiques | `step03` et `step07` |
| File de revue fondée sur les vraies réponses (`error_votes`), 19 % de revue | Revue sur l'incertitude seule, marge choisie sur la validation pour rester sous 5 % | `training/step06_human_review_queue.py` |
| Transformers sous-entraînés (1-2 époques, CPU, 1 graine) | 5 époques (tête gelée) / 4 époques (adaptation complète), 3 graines, texte brut et masqué, GPU fp16, meilleure époque choisie sur la validation, reprise après coupure | `training/step04_transformers.py` |
| Graines sans effet sur le SVM | Les graines fixent désormais le découpage mélangé de la calibration interne | `training/step04_baselines.py` |
| Comparaison des latences sur matériels différents | Latence p95 mesurée message par message sur CPU pour toutes les familles | `step04_*` |
| Catégorie d'erreur fourre-tout | Plusieurs catégories par erreur (numéro, URL, vocabulaire financier, mot « phone », message court, majuscules) | `training/step07_final_test_eval.py` |
| Chemins absolus `C:\Users\...` dans les JSON | Chemins relatifs au projet | `common/utils.py` |
| Fichiers vides (`configs/p01_config.yaml`, `reports/dataset_card.md`) | Configuration unique remplie, fiche du jeu de données rédigée | `configs/`, `reports/` |

## Ajouts demandés par le cadrage (pages 6 à 8)
- **Indicateurs métier** : taux de fraudes manquées (fraudes manquées / fraudes annotées) et taux de
  messages légitimes bloqués (légitimes bloqués / légitimes), en %, avec les effectifs.
- **Robustesse** : Macro-F1 sur le test perturbé et dégradation relative (score propre − score perturbé) / score propre.
- **Raccourcis** : performance avec / sans URL, avec / sans numéro ; fausses alertes sur les notifications financières légitimes.
- **Niveaux N1 à N4** : `--smoke` (N1), benchmark de tous les modèles (N2), sélection des 3 meilleurs
  sur validation + baseline (N3), évaluation finale sur test fermé (N4).
- **Tableau comparatif avec incertitude** : `results/step07_comparison_table.md`.
- Les prédictions du test sont rangées dans `results/heldout/` et ne sont lues qu'à l'étape 07.

## Deuxième série (après la première exécution Kaggle)
| Constat | Correction |
|---|---|
| Seuil extrême et instable (RoBERTa graine 42 : 0,95) | Seuil pris au milieu du plateau de Macro-F1, au plus près de 0,5 (`choose_threshold`) |
| Notification bancaire légitime (« SIB… PIN ») non repérée par le filtre financier | Mots PIN, ATM, password, OTP, e-threats ajoutés |
| Fichier d'erreurs mélangeant les 3 graines | Une seule graine (la première) |
| Test sur un seul corpus (2011) | Deux nouveaux lots réels : Mishra 2022, Smishtank 2023 |
| Mishra 2022 recopie 4 920 messages d'UCI | Copies et quasi-copies retirées : seuls les messages vraiment nouveaux servent |
| Pas d'apprentissage continu | Étape 08, `mlops/update_model.py`, registre de modèles, règle champion / challenger, DAG Airflow |
