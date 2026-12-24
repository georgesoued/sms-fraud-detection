# Détection de fraude SMS (smishing) - benchmark NLP reproductible

Projet de cours TeleNLP-Bench (P01), ESMT. Réalisé par Galyam Boubacar Georges OUEDRAOGO et
Serge Brunel KOBI, sous la supervision du Dr Mohamed Kaba KEITA.

**Question** : dans quelles conditions des modèles NLP récents font-ils mieux qu'une baseline simple
pour filtrer les SMS malveillants, sans bloquer les notifications légitimes ?

## Résultats (Kaggle, GPU T4, 3 graines : 42, 100, 2026)

### Benchmark sur le test fermé UCI
| Modèle | Macro-F1 | IC 95 % | Fraudes manquées | Légitimes bloqués | Latence p95 CPU |
|---|---|---|---|---|---|
| RoBERTa (fine-tuning complet, texte brut) | 0,991 ± 0,005 | [0,979 ; 0,999] | 2,4 % | 0,10 % | 84 ms |
| RoBERTa (texte masqué) | 0,988 ± 0,005 | [0,974 ; 0,998] | 3,1 % | 0,15 % | 90 ms |
| SVM TF-IDF (baseline) | 0,980 ± 0,003 | [0,961 ; 0,995] | 3,1 % | 0,54 % | 2,3 ms |

Deux runs Kaggle indépendants donnent exactement les mêmes chiffres. Détails : `results/kaggle_v2_continual/step07_comparison_table.md`.

### Apprentissage continu sur de vraies nouvelles données
v1 = UCI, v2 = + Mishra 2022, v3 = + Smishtank 2023.

| Modèle | Version | Smishtank : fraudes détectées | Arnaques « romance » | UCI : Macro-F1 | UCI : légitimes bloqués |
|---|---|---|---|---|---|
| RoBERTa | v1 | 94,7 % | 58 % | 0,991 | 0,15 % |
| RoBERTa avec rappel (replay) | v3 | 97,6 % | 69 % | 0,992 | 0,15 % |
| RoBERTa naïf (nouvelles données seules) | v3 | 99,7 % | 96 % | 0,653 | 31 % |
| SVM (réentraînement complet) | v1 → v3 | 84,3 % → 95,6 % | 19 % → 69 % | 0,980 → 0,984 | 0,54 % → 0,35 % |

- Avec rappel, le modèle apprend les nouvelles arnaques sans oublier les anciennes.
- Sans rappel, il subit un oubli catastrophique. La règle champion / challenger
  (gain sur les nouvelles données ≥ 0, perte sur les anciennes ≤ 0,01) l'a **refusé automatiquement** sur les 3 graines.

Détails : `results/kaggle_v2_continual/step08_continual/`.

## Limites et précautions de lecture
1. **Petits tests sur les nouvelles données** : le test Mishra compte 73 SMS légitimes et 49 fraudes.
   « 100 % de rappel » = 49 sur 49, « 1,37 % bloqués » = 1 SMS.
2. **Smishtank ne contient que des fraudes** : on y mesure le rappel, pas les fausses alertes.
   À lire toujours avec la colonne « légitimes bloqués ».
3. **Données en anglais, anciennes, hors opérateur** : pas de SMS en français ni en langues locales,
   pas de trafic réel d'un opérateur d'Afrique de l'Ouest. Les scores y seraient probablement plus bas.
4. **Seuil fragile** : une graine de RoBERTa a choisi un seuil de 0,95 (5 fraudes manquées).
5. **Étiquettes imparfaites** : quelques erreurs d'étiquetage repérées dans UCI.

## Pipeline
| Étape | Script | Rôle |
|---|---|---|
| 01 | `preprocessing/step01_audit_and_raw.py` | Chargement, contrôles, empreinte SHA-256 |
| 02 | `preprocessing/step02_mask_identifiers.py` | Masquage des URL, numéros et codes |
| 03 | `preprocessing/step03_group_and_split.py` | Déduplication, campagnes par similarité, splits sans fuite, test perturbé |
| 04 | `training/step04_*.py` | Naive Bayes, SVM TF-IDF, TextCNN, BiLSTM, BERT, RoBERTa, XLM-R |
| 05 | `training/step05_calibrate_threshold.py` | Seuil optimal (Macro-F1 et coût métier) sur validation |
| 06 | `training/step06_human_review_queue.py` | File de revue humaine sur l'incertitude (≤ 5 %) |
| 07 | `training/step07_final_test_eval.py` | Évaluation finale sur test fermé, indicateurs métier, robustesse |
| 08a | `preprocessing/step08_prepare_new_data.py` | Nouveaux lots (Mishra 2022, Smishtank 2023) sans les copies de données déjà vues |
| 08b | `training/step08_continual_learning.py` | Apprentissage continu v1 → v2 → v3 : gain, oubli, champion / challenger |

## Apprentissage continu (MLOps)
- `mlops/update_model.py --new-data lot.csv` : apprend un nouveau lot étiqueté et ne met le nouveau
  modèle en production que s'il progresse sans oublier (registre versionné dans `models/registry/`).
- `mlops/airflow_dag_p01.py` : exemple d'orchestration quotidienne avec Airflow.

Tous les paramètres sont dans `configs/p01_config.yaml`.

## Lancer sur son PC (sans GPU)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_pipeline.py --smoke              # test rapide
python run_pipeline.py --skip-transformers  # benchmark sans les Transformers
```

## Lancer sur Kaggle (GPU gratuit)
1. Compresser le dossier du projet en zip et le charger comme dataset Kaggle (privé).
2. Importer `notebooks/kaggle_p01_smishing.ipynb` (*File → Import Notebook*) et ajouter le dataset en entrée.
3. *Settings* : Accelerator **GPU T4 x2**, Internet activé.
4. *Save Version → Save & Run All*. Le notebook fait un test rapide puis le benchmark complet (environ 1 h 15 sur GPU T4)
   et produit un zip avec le code et tous les résultats dans l'onglet *Output*.

## Données
- UCI SMS Spam Collection (CC BY 4.0). Voir [reports/dataset_card.md](reports/dataset_card.md).
- SMS Phishing Dataset, Mishra et Soni 2022 (CC BY 4.0) : `datasets/raw/mishra2022/`.
- Smishtank 2022-2023 : à télécharger sur https://smishtank.com/dataset, dans `datasets/raw/smishtank2023/`.

## Corrections récentes
Voir [CORRECTIONS.md](CORRECTIONS.md).
