"""Mise à jour continue du modèle de production (SVM TF-IDF) avec un nouveau lot de SMS étiquetés.

Usage :
    python mlops/update_model.py --new-data chemin/vers/lot.csv --name lot_2027_01
    python mlops/update_model.py --status             # affiche les versions et le champion

Le fichier CSV doit contenir une colonne de texte (text, TEXT ou message) et une colonne d'étiquette
(label ou LABEL) avec les valeurs ham / spam / smishing (ou 0 / 1).

Déroulé, identique à celui de l'étape 08 :
1. on charge le champion actuel depuis models/registry/svm_tfidf/ ;
2. on masque les nouveaux SMS, on retire ceux déjà vus (copies et quasi-copies) ;
3. on découpe le lot par campagne : 70 % pour apprendre, 30 % pour valider ;
4. le challenger est entraîné sur toutes les données du champion + la partie apprentissage du lot ;
5. champion et challenger sont comparés sur la validation (anciennes et nouvelles données) ;
6. le challenger devient champion seulement s'il respecte la règle de mise en production
   (configs/p01_config.yaml, rubrique continual.promotion). Dans tous les cas, la version est archivée.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.continual import (REGISTRY_DIR, build_svm, champion_version, evaluate, load_version,  # noqa: E402
                              promotion_decision, registry_versions, save_version)
from common.utils import choose_threshold, load_config  # noqa: E402
from preprocessing.step02_mask_identifiers import mask_text  # noqa: E402
from preprocessing.step03_group_and_split import build_campaigns  # noqa: E402
from preprocessing.step08_prepare_new_data import split_by_campaign  # noqa: E402


def read_batch(path: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    cols = {c.lower(): c for c in df.columns}
    text_col = next((cols[c] for c in ["text", "message", "sms", "maintext"] if c in cols), None)
    label_col = next((cols[c] for c in ["label", "label3", "class"] if c in cols), None)
    if text_col is None or label_col is None:
        raise ValueError(f"Colonnes texte / étiquette introuvables dans {path.name} : {list(df.columns)}")
    lab = df[label_col].astype(str).str.strip().str.lower().replace({"0": "ham", "1": "spam"})
    out = pd.DataFrame({"text_raw": df[text_col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip(),
                        "label3": lab})
    out = out[(out["text_raw"] != "") & out["label3"].isin(["ham", "spam", "smishing"])]
    out = out.drop_duplicates(subset=["label3", "text_raw"]).reset_index(drop=True)
    out["msg_id"] = [f"{name}_{i:05d}" for i in range(len(out))]
    out["text_masked"] = [mask_text(t)[0] for t in out["text_raw"]]
    out["y"] = (out["label3"] != "ham").astype(int)
    out["source"] = name
    return out


def score(df: pd.DataFrame, prob, th: float) -> float:
    if df["y"].nunique() == 2:
        return evaluate(df["y"], prob, th)["macro_f1"]
    return float(((np.asarray(prob) >= th).astype(int) == df["y"].to_numpy()).mean())


def status() -> None:
    champ = champion_version()
    print(f"Registre : {REGISTRY_DIR}")
    for v in registry_versions():
        _, meta, _ = load_version(v)
        print(f"  {'*' if v == champ else ' '} {v} | seuil {meta['threshold']:.2f} | {meta['n_training']} messages "
              f"d'entraînement | parent {meta['parent']}")
    print("  (* = champion en production)")


def update(path: Path, name: str, seed: int = 42) -> None:
    cfg = load_config()
    champ_name = champion_version()
    if champ_name is None:
        raise SystemExit("Aucun champion dans le registre : lancez d'abord training/step08_continual_learning.py.")
    champ, meta, vdir = load_version(champ_name)
    th_c = meta["threshold"]
    old_train = pd.read_parquet(vdir / "training_data.parquet")
    old_val = pd.concat([pd.read_parquet(p) for p in sorted(vdir.glob("validation_*.parquet"))], ignore_index=True)

    batch = read_batch(path, name)
    seen = pd.concat([old_train, old_val], ignore_index=True)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    vec.fit(pd.concat([seen["text_masked"], batch["text_masked"]]))
    nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(vec.transform(seen["text_masked"]))
    sim = 1 - nn.kneighbors(vec.transform(batch["text_masked"]))[0][:, 0]
    n_before = len(batch)
    batch = batch[sim < cfg["new_data"]["near_duplicate_threshold"]].reset_index(drop=True)
    print(f"Lot {name} : {n_before} messages, {len(batch)} vraiment nouveaux {batch['label3'].value_counts().to_dict()}")
    if len(batch) < 20:
        raise SystemExit("Moins de 20 messages nouveaux : pas assez pour apprendre et valider. Rien n'est changé.")

    batch["campaign_id"] = build_campaigns(batch["text_masked"], batch["msg_id"], cfg["campaign"]["cosine_threshold"],
                                           tuple(cfg["campaign"]["char_ngram"]))
    batch["split"] = split_by_campaign(batch, 0.70, 0.30, seed).replace({"new_test": "adapt_val"})
    new_train, new_val = batch[batch["split"] == "adapt_train"], batch[batch["split"] == "adapt_val"]

    train = pd.concat([old_train, new_train[old_train.columns]], ignore_index=True)
    chall = build_svm(seed).fit(train["text_masked"], train["y"])
    val_all = pd.concat([old_val, new_val[old_val.columns]], ignore_index=True)
    th_n = choose_threshold(val_all["y"], chall.predict_proba(val_all["text_masked"])[:, 1])

    p = lambda m, df: m.predict_proba(df["text_masked"])[:, 1]  # noqa: E731
    dec = promotion_decision(score(old_val, p(champ, old_val), th_c), score(old_val, p(chall, old_val), th_n),
                             score(new_val, p(champ, new_val), th_c), score(new_val, p(chall, new_val), th_n))
    val_sets = {f.stem.replace("validation_", ""): pd.read_parquet(f) for f in sorted(vdir.glob("validation_*.parquet"))}
    val_sets[name] = new_val
    v = save_version(name, chall, th_n, train, val_sets,
                     {"decision": dec, "val_new_champion": score(new_val, p(champ, new_val), th_c),
                      "val_new_challenger": score(new_val, p(chall, new_val), th_n)}, champ_name, dec["promote"])
    print(f"Champion {champ_name} : nouvelles {dec['gain_new_val']:+.4f} pour le challenger, "
          f"anciennes {-dec['drop_old_val']:+.4f}")
    print(f"Décision : {'PROMU, ' + v.name + ' est le nouveau champion' if dec['promote'] else 'REFUSÉ, ' + champ_name + ' reste en production'}"
          f" (règle : {dec['rule']})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--new-data", type=Path)
    ap.add_argument("--name", default=None)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status or a.new_data is None:
        status()
        return
    update(a.new_data, a.name or a.new_data.stem)
    status()


if __name__ == "__main__":
    main()
