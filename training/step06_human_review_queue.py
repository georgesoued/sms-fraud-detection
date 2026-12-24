"""Étape 06 - File de revue humaine, fondée UNIQUEMENT sur l'incertitude du modèle.

Correction : l'ancienne file utilisait « error_votes », calculé avec les vraies réponses
(qu'on ne connaît pas en situation réelle), et envoyait 19 % des messages en revue.

Nouvelle règle, applicable en production :
- un message part en revue si sa probabilité est proche du seuil : |p - seuil| <= marge ;
- la marge est choisie sur la validation comme la plus grande marge qui envoie au plus
  « budget_max » (5 %) des messages en revue. Ce choix ne dépend que des probabilités ;
- les vraies réponses servent seulement à MESURER après coup combien d'erreurs la file attrape.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.utils import (DATASETS_DIR, PRED_KEYS, RESULTS_DIR, load_config, load_val_predictions,  # noqa: E402
                          save_json, select_final_configs)


def choose_margin(probs: np.ndarray, threshold: float, budget: float) -> float:
    """Plus grande marge telle que la part de messages en revue reste <= budget."""
    dist = np.sort(np.abs(probs - threshold))
    k = int(np.floor(budget * len(dist)))
    return 0.0 if k == 0 else float(dist[k - 1])


def run_step06_review_queue() -> None:
    budget = load_config()["review"]["budget_max"]
    preds = load_val_predictions()
    calib = pd.read_csv(RESULTS_DIR / "step05_threshold_calibration_best.csv")
    finals = select_final_configs()
    texts = pd.read_parquet(DATASETS_DIR / "step03_grouped_splits.parquet")[["msg_id", "label", "text_raw"]]

    rows, queues = [], []
    for _, f in finals.iterrows():
        sel = (preds["model"] == f["model"]) & (preds["regime"] == f["regime"]) & (preds["input_col"] == f["input_col"])
        for seed, grp in preds[sel].groupby("seed"):
            c = calib[(calib["model"] == f["model"]) & (calib["regime"] == f["regime"]) &
                      (calib["input_col"] == f["input_col"]) & (calib["seed"] == seed)].iloc[0]
            th = float(c["opt_f1_threshold"])
            p = grp["y_prob_spam"].to_numpy()
            y = grp["y_true"].to_numpy()
            margin = choose_margin(p, th, budget)
            in_queue = np.abs(p - th) <= margin
            errors = (p >= th).astype(int) != y
            rows.append({
                "model": f["model"], "regime": f["regime"], "input_col": f["input_col"], "seed": int(seed),
                "threshold": round(th, 4), "margin": round(margin, 4),
                "val_messages": int(len(p)), "queue_size": int(in_queue.sum()),
                "queue_share_pct": round(100 * in_queue.mean(), 2),
                "val_errors_total": int(errors.sum()),
                "val_errors_caught_by_queue": int((errors & in_queue).sum()),
            })
            if seed == grp["seed"].min():
                q = grp.loc[in_queue, PRED_KEYS + ["msg_id", "y_prob_spam"]].copy()
                q["distance_to_threshold"] = np.abs(q["y_prob_spam"] - th)
                queues.append(q.sort_values("distance_to_threshold"))

    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_DIR / "step06_review_policy.csv", index=False)
    queue = pd.concat(queues, ignore_index=True).merge(texts, on="msg_id", how="left") if queues else pd.DataFrame()
    queue["review_status"] = "pending_human_review"
    queue.to_csv(RESULTS_DIR / "step06_human_review_queue.csv", index=False, encoding="utf-8")
    save_json({"step": "06 - File de revue humaine (incertitude seule)", "budget_max": budget,
               "policy_by_config": rows}, RESULTS_DIR / "step06_human_review_summary.json")

    print("Étape 06 terminée.")
    print(summary.groupby(["model", "regime", "input_col"])[
        ["margin", "queue_share_pct", "val_errors_total", "val_errors_caught_by_queue"]].mean().round(3))


if __name__ == "__main__":
    run_step06_review_queue()
