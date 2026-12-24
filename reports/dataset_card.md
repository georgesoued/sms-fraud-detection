# Fiche du jeu de données (dataset card) - P01

| Élément | Valeur |
|---|---|
| Nom | UCI SMS Spam Collection v.1 |
| Source | https://archive.ics.uci.edu/dataset/228/sms+spam+collection |
| Licence | CC BY 4.0 (fiche UCI) |
| Langue | anglais (Royaume-Uni et Singapour principalement) |
| Taille | 5 574 SMS : 4 827 ham (normaux), 747 spam |
| Encodage | UTF-8 |
| Étiquettes | `ham` / `spam`, annotées par les auteurs du corpus |

## Ce que les étiquettes disent, et ne disent pas
Les étiquettes distinguent le spam (publicité, concours, abonnements surtaxés) des messages normaux.
Elles ne distinguent pas la fraude (smishing) du simple spam. Un bon score sur ce corpus ne prouve
donc pas qu'un modèle détecte le smishing. Un sous-corpus de smishing vérifié reste à constituer.

## Traitements appliqués
1. Déduplication (même texte, même étiquette) : 403 doublons retirés, 5 171 messages restants.
2. Masquage : URL -> `xxurl`, numéros -> `xxphone`, codes alphanumériques -> `xxid`.
3. Campagnes : messages regroupés par similarité cosinus (n-grammes de caractères 3 à 5, seuil 0,70).
4. Découpage par campagne, stratifié par étiquette : 70 % train, 15 % validation, 15 % test fermé.
5. Test perturbé : variantes orthographiques légères (lettres remplacées par des chiffres, doublées,
   supprimées, casse modifiée), qui gardent l'étiquette.

Le détail (empreintes SHA-256, effectifs, identifiants de chaque split) est dans
`datasets/audit/data_audit.json` et `datasets/splits/split_manifest.json`.

## Biais et limites connus
- Corpus ancien (2011-2012) : formats de spam et vocabulaire datés.
- Anglais uniquement : rien ne garantit les performances sur des SMS en français ou en langues locales.
- Classe spam minoritaire (environ 13 %).

## Nouveaux lots (étape 08)
| Lot | Messages | Copies ou quasi-copies retirées | Vraiment nouveaux |
|---|---|---|---|
| Mishra et Soni 2022 (CC BY 4.0) | 5 865 (après doublons internes) | 4 920 copies exactes d'UCI + 534 quasi-copies | 411 : 211 ham, 142 smishing, 58 spam |
| Smishtank 2022-2023 | 1 055 | 0 | 1 055 smishing (aucun message légitime) |

Chaque lot est découpé par campagne : 50 % apprentissage, 15 % validation, 35 % test.
Détail : `datasets/splits/step08_new_data_manifest.json`.
