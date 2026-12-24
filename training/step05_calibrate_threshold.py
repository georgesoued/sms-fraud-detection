"""Étape 05 - Calibration du seuil de décision sur la VALIDATION.

Pour chaque configuration et chaque graine, on cherche deux seuils :
- celui qui maximise le Macro-F1 ;
- celui qui minimise le coût métier (fausse alerte = 1, fraude manquée = 3, dans configs/p01_config.yaml).
Le test n'est jamais lu ici.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.utils import RESULTS_DIR, choose_threshold, load_config, load_val_predictions, save_json  # noqa: E402


def evaluate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    fp_cost: float = 1.0,
    fn_cost: float = 3.0,
) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    spam_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    business_cost = float(fp_cost * fp + fn_cost * fn)

    return {
        "threshold": round(float(threshold), 4),
        "macro_f1": round(macro_f1, 4),
        "spam_f1": round(spam_f1, 4),
        "precision_spam": round(precision, 4),
        "recall_spam": round(recall, 4),
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "tn": tn,
        "business_cost": round(business_cost, 2),
    }


def run_step05_calibration() -> None:
    cc = load_config()["calibration"]
    fp_cost, fn_cost = cc["fp_cost"], cc["fn_cost"]
    results_dir = RESULTS_DIR
    preds_df = load_val_predictions()

    grid = np.linspace(*cc["grid"][:2], int(cc["grid"][2]))
    calibration_rows = []
    best_configs = []

    group_cols = ["model", "regime", "input_col", "seed"]
    for keys, grp in preds_df.groupby(group_cols, dropna=False):
        y_true = grp["y_true"].to_numpy()
        y_prob = grp["y_prob_spam"].to_numpy()

        base_050 = evaluate_threshold(y_true, y_prob, 0.50, fp_cost, fn_cost)

        candidates = [evaluate_threshold(y_true, y_prob, float(t), fp_cost, fn_cost) for t in grid]
        cand_df = pd.DataFrame(candidates)

        # Meilleur seuil sur Macro-F1 (puis coût le plus faible en cas d'égalité)
        # Milieu du plateau de Macro-F1 le plus proche de 0,5 (évite les seuils extrêmes et instables)
        th_f1 = round(choose_threshold(y_true, y_prob, grid), 4)
        best_f1_row = cand_df.iloc[(cand_df["threshold"] - th_f1).abs().argmin()].to_dict()

        # Meilleur seuil sur coût métier (puis Macro-F1 le plus élevé en cas d'égalité)
        best_cost_row = cand_df.sort_values(["business_cost", "macro_f1"], ascending=[True, False]).iloc[0].to_dict()

        model_name, regime_name, input_col_name, seed_val = keys
        meta = {
            "model": model_name,
            "regime": regime_name,
            "input_col": input_col_name,
            "seed": int(seed_val),
            "fp_cost": fp_cost,
            "fn_cost": fn_cost,
        }

        best_configs.append(
            {
                **meta,
                "default_050_macro_f1": base_050["macro_f1"],
                "default_050_cost": base_050["business_cost"],
                "opt_f1_threshold": best_f1_row["threshold"],
                "opt_f1_macro_f1": best_f1_row["macro_f1"],
                "opt_f1_recall_spam": best_f1_row["recall_spam"],
                "opt_f1_precision_spam": best_f1_row["precision_spam"],
                "opt_cost_threshold": best_cost_row["threshold"],
                "opt_cost_value": best_cost_row["business_cost"],
                "opt_cost_macro_f1": best_cost_row["macro_f1"],
                "opt_cost_recall_spam": best_cost_row["recall_spam"],
                "opt_cost_precision_spam": best_cost_row["precision_spam"],
            }
        )

        for _, r in cand_df.iterrows():
            calibration_rows.append({**meta, **r.to_dict()})

    best_df = pd.DataFrame(best_configs)
    curve_df = pd.DataFrame(calibration_rows)

    best_csv = results_dir / "step05_threshold_calibration_best.csv"
    curve_parquet = results_dir / "step05_threshold_calibration_grid.parquet"
    best_json = results_dir / "step05_threshold_calibration.json"

    best_df.to_csv(best_csv, index=False)
    curve_df.to_parquet(curve_parquet, index=False)

    # Synthèse moyenne par famille (model, regime, input_col)
    agg_summary = (
        best_df.groupby(["model", "regime", "input_col"], as_index=False)[
            [
                "default_050_macro_f1",
                "opt_f1_threshold",
                "opt_f1_macro_f1",
                "opt_cost_threshold",
                "opt_cost_value",
                "opt_cost_macro_f1",
            ]
        ]
        .mean()
        .round(4)
    )

    save_json(
            {
                "project": "P01 - Fraude SMS et smishing",
                "step": "05 - Calibration du seuil sur validation",
                "fp_cost": fp_cost,
                "fn_cost": fn_cost,
                "summary_by_model": agg_summary.to_dict(orient="records"),
                "per_seed": best_configs,
            },
            best_json,
        )

    print("Étape 05 (Calibration du seuil) terminée avec succès.")
    print(agg_summary.to_string(index=False))
    print(f"Résultats enregistrés : {best_csv}")


if __name__ == "__main__":
    run_step05_calibration()