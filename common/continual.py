"""Outils de l'apprentissage continu : modèle SVM sauvegardable, évaluation, règle de mise en
production (champion / challenger) et registre de modèles versionné."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from common.utils import PROJECT_ROOT, bootstrap_ci_f1, business_indicators, compute_sha256, load_config, save_json

REGISTRY_DIR = PROJECT_ROOT / "models" / "registry" / "svm_tfidf"


def build_svm(seed: int = 42) -> Pipeline:
    """Vectoriseur + classifieur dans un seul objet : on peut l'enregistrer et le recharger tel quel."""
    tf = load_config()["tfidf"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=tuple(tf["ngram_range"]),
                                  max_features=tf["max_features"], sublinear_tf=tf["sublinear_tf"])),
        ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=seed),
                                       cv=StratifiedKFold(3, shuffle=True, random_state=seed), method="sigmoid")),
    ])


def evaluate(y, prob, threshold: float, label3=None, groups=None, seed: int = 42, n_boot: int = 500) -> dict:
    """Métriques de qualité + indicateurs métier. label3 permet de mesurer la détection du smishing seul."""
    y = np.asarray(y)
    prob = np.asarray(prob)
    pred = (prob >= threshold).astype(int)
    out = {"n": int(len(y)), "threshold": round(float(threshold), 4),
           "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
           "auprc": round(float(average_precision_score(y, prob)), 4) if y.sum() else None,
           **business_indicators(y, pred)}
    if groups is not None and n_boot:
        lo, hi = bootstrap_ci_f1(y, pred, groups, seed=seed, n_boot=n_boot)
        out["ci95_low"], out["ci95_high"] = round(lo, 4), round(hi, 4)
    if label3 is not None:
        l3 = pd.Series(label3).fillna("").to_numpy()
        for cls in ["smishing", "spam"]:
            mask = l3 == cls
            out[f"n_{cls}"] = int(mask.sum())
            out[f"rappel_{cls}_pct"] = round(100 * float(pred[mask].mean()), 2) if mask.any() else None
    return out


def promotion_decision(champion_old: float, challenger_old: float, champion_new: float, challenger_new: float) -> dict:
    """Le challenger remplace le champion s'il fait au moins aussi bien sur les nouvelles données
    sans perdre plus de max_old_drop sur les anciennes. Décision prise sur la VALIDATION."""
    rule = load_config()["continual"]["promotion"]
    gain_new = challenger_new - champion_new
    drop_old = champion_old - challenger_old
    promote = gain_new >= rule["min_new_gain"] and drop_old <= rule["max_old_drop"]
    return {"promote": bool(promote), "gain_new_val": round(gain_new, 4), "drop_old_val": round(drop_old, 4),
            "rule": f"gain_nouvelles >= {rule['min_new_gain']} et perte_anciennes <= {rule['max_old_drop']}"}


# ----------------------------------------------------------------- registre

def registry_versions() -> list[str]:
    if not REGISTRY_DIR.exists():
        return []
    return sorted(p.name for p in REGISTRY_DIR.iterdir() if p.is_dir())


def champion_version() -> str | None:
    f = REGISTRY_DIR / "champion.json"
    return json.loads(f.read_text(encoding="utf-8"))["version"] if f.exists() else None


def save_version(name: str, model: Pipeline, threshold: float, train_df: pd.DataFrame, val_sets: dict,
                 metrics: dict, parent: str | None, make_champion: bool) -> Path:
    """Enregistre une version : modèle, seuil, données d'entraînement et de validation, métriques."""
    n = len(registry_versions()) + 1
    vdir = REGISTRY_DIR / f"v{n}_{name}"
    vdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, vdir / "model.joblib")
    train_df[["msg_id", "text_masked", "y", "source"]].to_parquet(vdir / "training_data.parquet", index=False)
    for k, v in val_sets.items():
        v[["msg_id", "text_masked", "y", "source"]].to_parquet(vdir / f"validation_{k}.parquet", index=False)
    save_json({"version": vdir.name, "created_utc": datetime.now(timezone.utc).isoformat(), "parent": parent,
               "threshold": threshold, "n_training": int(len(train_df)),
               "training_sources": train_df["source"].value_counts().to_dict(),
               "validation_sets": list(val_sets), "metrics": metrics,
               "model_sha256": compute_sha256(vdir / "model.joblib")}, vdir / "metadata.json")
    if make_champion:
        save_json({"version": vdir.name, "since_utc": datetime.now(timezone.utc).isoformat()},
                  REGISTRY_DIR / "champion.json")
    return vdir


def load_version(version: str) -> tuple[Pipeline, dict, Path]:
    vdir = REGISTRY_DIR / version
    meta = json.loads((vdir / "metadata.json").read_text(encoding="utf-8"))
    return joblib.load(vdir / "model.joblib"), meta, vdir
