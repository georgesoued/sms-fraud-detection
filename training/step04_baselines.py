"""Étape 04a - Baselines TF-IDF : Naive Bayes et SVM linéaire, texte brut et texte masqué.

Corrections :
- les graines ont maintenant un effet : elles fixent le découpage (mélangé) de la calibration
  interne en 3 plis. Avant, LinearSVC était déterministe et les 3 graines donnaient le même score ;
- les prédictions du test (propre et perturbé) sont écrites dans results/heldout/ et ne sont lues
  qu'à l'étape 07, après le choix des modèles sur la validation.
"""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.utils import (RESULTS_DIR, bootstrap_ci_f1, compute_ece, is_smoke, load_config,  # noqa: E402
                          load_splits, pred_frame, save_json, save_predictions)


def build_model(model_name: str, seed: int):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    if model_name == "naive_bayes":
        return CalibratedClassifierCV(MultinomialNB(alpha=1.0), cv=cv, method="sigmoid")
    if model_name == "svm_tfidf":
        return CalibratedClassifierCV(LinearSVC(C=1.0, random_state=seed), cv=cv, method="sigmoid")
    raise ValueError(model_name)


def p95_latency_ms(clf, vec, texts: list[str]) -> float:
    """Latence d'un message de bout en bout (vectorisation + prédiction), sur CPU."""
    lat = []
    for t in texts:
        s = time.perf_counter()
        clf.predict_proba(vec.transform([t]))
        lat.append((time.perf_counter() - s) * 1000)
    return float(np.percentile(lat, 95))


def run_step04_baselines() -> None:
    cfg = load_config()
    smoke = is_smoke()
    seeds = cfg["smoke"]["seeds"] if smoke else cfg["seeds"]
    tf = cfg["tfidf"]
    n_lat = cfg["latency"]["n_messages"]
    train, val, test = load_splits()

    rows, frames_val, frames_test = [], [], []
    for col in ["text_raw", "text_masked"]:
        for model_name in ["naive_bayes", "svm_tfidf"]:
            for seed in seeds:
                vec = TfidfVectorizer(lowercase=True, ngram_range=tuple(tf["ngram_range"]),
                                      max_features=tf["max_features"], sublinear_tf=tf["sublinear_tf"])
                X_train = vec.fit_transform(train[col])
                clf = build_model(model_name, seed)
                t0 = time.perf_counter()
                clf.fit(X_train, train["y"])
                train_time = time.perf_counter() - t0

                p_val = clf.predict_proba(vec.transform(val[col]))[:, 1]
                p_test = clf.predict_proba(vec.transform(test[col]))[:, 1]
                p_pert = clf.predict_proba(vec.transform(test[col + "_pert"]))[:, 1]
                y_pred = (p_val >= 0.5).astype(int)
                lo, hi = bootstrap_ci_f1(val["y"], y_pred, val["campaign_id"], seed=seed, n_boot=300)
                meta = {"model": model_name, "regime": "standard", "input_col": col, "seed": seed}
                rows.append({
                    **meta, "n_val": len(val),
                    "macro_f1": round(f1_score(val["y"], y_pred, average="macro"), 4),
                    "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                    "auprc": round(average_precision_score(val["y"], p_val), 4),
                    "ece": round(compute_ece(val["y"].to_numpy(), p_val), 4),
                    "p95_latency_ms_cpu": round(p95_latency_ms(clf, vec, val[col].head(n_lat).tolist()), 4),
                    "train_time_s": round(train_time, 4),
                    "n_features": len(vec.vocabulary_),
                })
                frames_val.append(pred_frame(val, p_val, meta))
                frames_test.append(pred_frame(test, p_test, meta, p_pert))
                print(f"{model_name:12s} {col:12s} seed={seed} macro_f1_val={rows[-1]['macro_f1']}")

    save_predictions(frames_val, frames_test, "baselines")
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_DIR / "step04_baselines_val_summary.csv", index=False)
    save_json({"step": "04 - Baselines (validation)", "smoke": smoke, "records": rows},
              RESULTS_DIR / "step04_baselines_val_summary.json")
    print("Étape 04a terminée.")
    print(summary.groupby(["model", "input_col"])[["macro_f1", "auprc", "ece", "p95_latency_ms_cpu"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    run_step04_baselines()
