"""Fonctions partagées par toutes les étapes du pipeline P01."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
HELDOUT_DIR = RESULTS_DIR / "heldout"  # prédictions test : lues uniquement par step07
DATASETS_DIR = PROJECT_ROOT / "datasets"


def load_config() -> dict:
    with (PROJECT_ROOT / "configs" / "p01_config.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def is_smoke() -> bool:
    """Mode test rapide, activé par la variable d'environnement P01_SMOKE=1."""
    return os.environ.get("P01_SMOKE", "0") == "1"


def rel(path: Path) -> str:
    """Chemin relatif au projet (évite les chemins absolus C:\\Users\\... dans les JSON)."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).name


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def update_audit(section: str, record: dict) -> None:
    audit_path = DATASETS_DIR / "audit" / "data_audit.json"
    data = {}
    if audit_path.exists():
        try:
            data = json.loads(audit_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
    data[section] = record
    save_json(data, audit_path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_splits(smoke: bool | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Charge train / validation / test. En mode smoke, ne garde qu'un petit lot."""
    df = pd.read_parquet(DATASETS_DIR / "step03_grouped_splits.parquet")
    df["y"] = (df["label"] == "spam").astype(int)
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()
    if smoke if smoke is not None else is_smoke():
        s = load_config()["smoke"]
        train = train.sample(n=min(s["n_train"], len(train)), random_state=0)
        val = val.sample(n=min(s["n_val"], len(val)), random_state=0)
        test = test.sample(n=min(s["n_test"], len(test)), random_state=0)
    return train, val, test


# ---------------------------------------------------------------- métriques

def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error : écart moyen entre probabilité annoncée et fréquence réelle."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & ((y_prob <= hi) if i == n_bins - 1 else (y_prob < hi))
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def bootstrap_ci_f1(y_true, y_pred, groups, seed: int = 42, n_boot: int = 1000) -> tuple[float, float]:
    """IC 95 % du Macro-F1 par bootstrap sur les campagnes (unité indépendante)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    scores = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([members[k] for k in pick])
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def business_indicators(y_true, y_pred) -> dict:
    """Indicateurs métier du cadrage (page 8), avec leurs effectifs."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        # fraudes manquées / fraudes annotées
        "taux_fraudes_manquees_pct": round(100 * fn / max(tp + fn, 1), 2),
        # messages légitimes bloqués / messages légitimes
        "taux_legitimes_bloques_pct": round(100 * fp / max(fp + tn, 1), 2),
    }


def relative_degradation(clean: float, perturbed: float) -> float | None:
    """(score propre - score perturbé) / score propre, si le dénominateur est non nul."""
    return None if clean == 0 else round((clean - perturbed) / clean, 4)


# ---------------------------------------------------------- perturbations

MASK_TAGS = {"xxurl", "xxphone", "xxid"}
_LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5"}


def perturb_text_orthography(text: str, rng: np.random.Generator, word_prob: float = 0.22,
                             case_prob: float = 0.25) -> str:
    """Variantes orthographiques légères qui gardent le sens (et donc le label) :
    lettre remplacée par un chiffre (free -> fr3e), lettre doublée ou supprimée, casse changée."""
    out = []
    for w in text.split(" "):
        if w.lower() in MASK_TAGS:
            out.append(w)
            continue
        if len(w) >= 4 and rng.random() < word_prob:
            chars = list(w)
            i = int(rng.integers(1, len(chars)))
            c = chars[i].lower()
            if c in _LEET and rng.random() < 0.6:
                chars[i] = _LEET[c]
            elif rng.random() < 0.5:
                chars.insert(i, chars[i])
            else:
                del chars[i]
            w = "".join(chars)
        if rng.random() < case_prob:
            w = w.upper() if rng.random() < 0.5 else w.lower()
        out.append(w)
    return " ".join(out)


# ------------------------------------------------------- prédictions

PRED_KEYS = ["model", "regime", "input_col", "seed"]


def save_predictions(frames_val: list[pd.DataFrame], frames_test: list[pd.DataFrame], family: str) -> None:
    """Validation dans results/, test dans results/heldout/ (jamais lu avant step07)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    HELDOUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(frames_val, ignore_index=True).to_parquet(
        RESULTS_DIR / f"step04_{family}_val_predictions.parquet", index=False)
    pd.concat(frames_test, ignore_index=True).to_parquet(
        HELDOUT_DIR / f"step04_{family}_test_predictions.parquet", index=False)


def pred_frame(df: pd.DataFrame, probs: np.ndarray, meta: dict, probs_pert: np.ndarray | None = None) -> pd.DataFrame:
    out = pd.DataFrame({
        "msg_id": df["msg_id"].to_numpy(),
        "campaign_id": df["campaign_id"].to_numpy(),
        "y_true": df["y"].to_numpy(),
        "y_prob_spam": np.asarray(probs, dtype=float),
    })
    if probs_pert is not None:
        out["y_prob_spam_pert"] = np.asarray(probs_pert, dtype=float)
    for k, v in meta.items():
        out[k] = v
    return out


def load_val_predictions() -> pd.DataFrame:
    frames = []
    for fam in ["baselines", "neural", "transformers"]:
        p = RESULTS_DIR / f"step04_{fam}_val_predictions.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    if not frames:
        raise FileNotFoundError("Aucune prédiction de validation dans results/. Lancez d'abord l'étape 04.")
    return pd.concat(frames, ignore_index=True)


def load_test_predictions() -> pd.DataFrame:
    frames = []
    for fam in ["baselines", "neural", "transformers"]:
        p = HELDOUT_DIR / f"step04_{fam}_test_predictions.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    return pd.concat(frames, ignore_index=True)


def select_final_configs() -> pd.DataFrame:
    """N3 : les top_k configurations sur validation (Macro-F1 au seuil optimisé, moyenne des graines)
    + la baseline simple. Le test n'intervient jamais dans ce choix."""
    cfg = load_config()["final"]
    best = pd.read_csv(RESULTS_DIR / "step05_threshold_calibration_best.csv")
    agg = (best.groupby(["model", "regime", "input_col"], as_index=False)["opt_f1_macro_f1"]
           .mean().sort_values("opt_f1_macro_f1", ascending=False))
    top = agg.head(cfg["top_k"]).copy()
    top["role"] = "top_validation"
    b = cfg["baseline"]
    is_base = (agg["model"] == b["model"]) & (agg["regime"] == b["regime"]) & (agg["input_col"] == b["input_col"])
    if not ((top["model"] == b["model"]) & (top["regime"] == b["regime"]) & (top["input_col"] == b["input_col"])).any():
        base = agg[is_base].copy()
        base["role"] = "baseline"
        top = pd.concat([top, base], ignore_index=True)
    else:
        top.loc[(top["model"] == b["model"]) & (top["regime"] == b["regime"]) & (top["input_col"] == b["input_col"]),
                "role"] = "top_validation+baseline"
    return top.reset_index(drop=True)


def choose_threshold(y_true, y_prob, grid=None, tol: float = 0.001) -> float:
    """Seuil qui maximise le Macro-F1 sur la validation.

    Quand plusieurs seuils donnent presque le même score (un « plateau »), on prend celui du plateau
    le plus proche de 0,5 au lieu du premier trouvé : cela évite les seuils extrêmes et instables
    (ex. 0,95 pour RoBERTa graine 42 lors de la première exécution Kaggle).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    grid = np.linspace(0.05, 0.95, 91) if grid is None else np.asarray(grid)
    scores = np.array([f1_score(y_true, (y_prob >= t).astype(int), average="macro", zero_division=0) for t in grid])
    ok = grid[scores >= scores.max() - tol]
    return float(ok[np.argmin(np.abs(ok - 0.5))])
