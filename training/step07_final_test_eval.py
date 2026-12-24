"""Étape 07 - Évaluation finale (N4) sur le test fermé.

On évalue les 3 meilleures configurations sur la validation + la baseline simple (SVM TF-IDF masqué).
Le seuil et la marge de revue de chaque configuration viennent de la validation (étapes 05 et 06).

Ajouts par rapport à la version précédente :
- indicateurs métier du cadrage : taux de fraudes manquées, taux de messages légitimes bloqués,
  avec les effectifs ; latence p95 CPU ;
- robustesse : Macro-F1 sur le test perturbé (variantes orthographiques) et dégradation relative
  (score propre - score perturbé) / score propre ;
- raccourcis : performance avec / sans URL, avec / sans numéro ; fausses alertes sur les notifications
  financières légitimes ;
- file de revue appliquée au test : part envoyée en revue et erreurs attrapées ;
- tableau comparatif avec incertitude (moyenne ± écart-type sur les graines, IC bootstrap) ;
- analyse d'erreurs avec plusieurs catégories par message (et non plus une catégorie fourre-tout).
La mesure « campagnes inédites » est retirée : avec un découpage par campagne, tout le test est
inédit par construction, elle répétait donc le score global.
"""
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.utils import (DATASETS_DIR, RESULTS_DIR, bootstrap_ci_f1, business_indicators,  # noqa: E402
                          compute_ece, load_config, load_test_predictions, relative_degradation, save_json,
                          select_final_configs)

FIN_WORDS = re.compile(r"\b(?:bank|account|acct|card|credit|debit|payment|paid|pay|transfer|transaction|balance|"
                       r"refund|invoice|bill|cash|money|loan|salary|pin\b|atm\b|password|otp\b|e-?threats?|£|\$)", re.I)


def subset_f1(y, pred, mask) -> float | None:
    return round(float(f1_score(y[mask], pred[mask], average="macro", zero_division=0)), 4) if mask.sum() else None


def error_categories(row) -> str:
    cats = []
    t = str(row["text_raw"])
    if row["mask_phone_count"] > 0:
        cats.append("contient un numéro")
    if row["mask_url_count"] > 0:
        cats.append("contient une URL")
    if FIN_WORDS.search(t):
        cats.append("vocabulaire financier")
    if re.search(r"\bphone\b", t, re.I):
        cats.append("mot 'phone'")
    if len(t.split()) <= 8:
        cats.append("message court (<= 8 mots)")
    if sum(ch.isupper() for ch in t) > 0.3 * max(sum(ch.isalpha() for ch in t), 1):
        cats.append("majuscules dominantes")
    return " | ".join(cats) if cats else "aucun indice lexical fort"


def run_step07_final_test_eval() -> None:
    cfg = load_config()
    n_boot = cfg["final"]["bootstrap"]
    finals = select_final_configs()
    calib = pd.read_csv(RESULTS_DIR / "step05_threshold_calibration_best.csv")
    policy = pd.read_csv(RESULTS_DIR / "step06_review_policy.csv")
    preds = load_test_predictions()
    data = pd.read_parquet(DATASETS_DIR / "step03_grouped_splits.parquet")
    test = data[data["split"] == "test"].set_index("msg_id")

    lat = []
    for fam in ["baselines", "neural", "transformers"]:
        p = RESULTS_DIR / f"step04_{fam}_val_summary.csv"
        if p.exists():
            lat.append(pd.read_csv(p))
    lat = pd.concat(lat, ignore_index=True)

    rows, error_frames = [], []
    for rank, f in finals.iterrows():
        key = (preds["model"] == f["model"]) & (preds["regime"] == f["regime"]) & (preds["input_col"] == f["input_col"])
        first_seed = preds.loc[key, "seed"].min()
        for seed, grp in preds[key].groupby("seed"):
            sel = lambda d: d[(d["model"] == f["model"]) & (d["regime"] == f["regime"]) &  # noqa: E731
                              (d["input_col"] == f["input_col"]) & (d["seed"] == seed)].iloc[0]
            c, pol, lt = sel(calib), sel(policy), sel(lat)
            th, th_cost, margin = float(c["opt_f1_threshold"]), float(c["opt_cost_threshold"]), float(pol["margin"])
            info = test.loc[grp["msg_id"]]
            y = grp["y_true"].to_numpy()
            p = grp["y_prob_spam"].to_numpy()
            pred = (p >= th).astype(int)
            pred_pert = (grp["y_prob_spam_pert"].to_numpy() >= th).astype(int)
            f1 = float(f1_score(y, pred, average="macro"))
            f1_pert = float(f1_score(y, pred_pert, average="macro"))
            lo, hi = bootstrap_ci_f1(y, pred, grp["campaign_id"].to_numpy(), seed=int(seed), n_boot=n_boot)
            has_url = info["mask_url_count"].to_numpy() > 0
            has_phone = info["mask_phone_count"].to_numpy() > 0
            fin_ham = (y == 0) & info["text_raw"].str.contains(FIN_WORDS).to_numpy()
            in_queue = np.abs(p - th) <= margin
            errors = pred != y
            bi = business_indicators(y, pred)
            bi_cost = business_indicators(y, (p >= th_cost).astype(int))
            rows.append({
                "rank_validation": rank + 1, "role": f["role"],
                "model": f["model"], "regime": f["regime"], "input_col": f["input_col"], "seed": int(seed),
                "threshold_f1": round(th, 4), "n_test": int(len(y)),
                "macro_f1": round(f1, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                "auprc": round(float(average_precision_score(y, p)), 4),
                "ece": round(compute_ece(y, p), 4),
                **bi,
                "threshold_cost": round(th_cost, 4),
                "cost_taux_fraudes_manquees_pct": bi_cost["taux_fraudes_manquees_pct"],
                "cost_taux_legitimes_bloques_pct": bi_cost["taux_legitimes_bloques_pct"],
                "p95_latency_ms_cpu": lt["p95_latency_ms_cpu"],
                "macro_f1_perturbed": round(f1_pert, 4),
                "relative_degradation": relative_degradation(f1, f1_pert),
                "macro_f1_with_url": subset_f1(y, pred, has_url), "n_with_url": int(has_url.sum()),
                "macro_f1_without_url": subset_f1(y, pred, ~has_url),
                "macro_f1_with_phone": subset_f1(y, pred, has_phone), "n_with_phone": int(has_phone.sum()),
                "macro_f1_without_phone": subset_f1(y, pred, ~has_phone),
                "financial_ham_n": int(fin_ham.sum()),
                "financial_ham_blocked": int((fin_ham & (pred == 1)).sum()),
                "review_margin": round(margin, 4),
                "review_share_pct": round(100 * in_queue.mean(), 2),
                "errors_total": int(errors.sum()),
                "errors_caught_by_review": int((errors & in_queue).sum()),
            })
            if rank == 0 and seed == first_seed:  # erreurs de la meilleure configuration, première graine
                e = info.loc[errors, ["label", "text_raw", "text_masked", "mask_url_count", "mask_phone_count"]].copy()
                e["y_prob_spam"] = np.round(p[errors], 4)
                e["error_type"] = np.where(pred[errors] == 1, "FP (normal classé spam)", "FN (spam manqué)")
                e["categories"] = e.apply(error_categories, axis=1)
                e.insert(0, "config", f"{f['model']} / {f['regime']} / {f['input_col']} / seed {seed}")
                error_frames.append(e.reset_index())

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(RESULTS_DIR / "step07_final_test_per_seed.csv", index=False)
    group = ["rank_validation", "role", "model", "regime", "input_col"]
    num = per_seed.drop(columns=group + ["seed"]).select_dtypes("number").columns
    mean = per_seed.groupby(group)[num].mean().round(4)
    std = per_seed.groupby(group)[num].std().fillna(0).round(4)
    summary = mean.join(std.add_suffix("_std")).reset_index()
    summary.to_csv(RESULTS_DIR / "step07_final_test_summary.csv", index=False)

    # Tableau comparatif lisible (moyenne ± écart-type sur les graines)
    def pm(col, digits=3):
        return [f"{m:.{digits}f} ± {s:.{digits}f}" for m, s in zip(summary[col], summary[col + "_std"])]
    table = pd.DataFrame({
        "Rang val.": summary["rank_validation"], "Modèle": summary["model"], "Régime": summary["regime"],
        "Texte": summary["input_col"], "Macro-F1 test": pm("macro_f1"),
        "IC 95 %": [f"[{a:.3f} ; {b:.3f}]" for a, b in zip(summary["ci95_low"], summary["ci95_high"])],
        "AUPRC": pm("auprc"), "ECE": pm("ece"),
        "Fraudes manquées %": pm("taux_fraudes_manquees_pct", 1),
        "Légitimes bloqués %": pm("taux_legitimes_bloques_pct", 2),
        "Latence p95 CPU (ms)": summary["p95_latency_ms_cpu"].round(2),
        "Macro-F1 perturbé": pm("macro_f1_perturbed"), "Dégradation relative": pm("relative_degradation"),
        "Revue %": pm("review_share_pct", 1),
    })
    (RESULTS_DIR / "step07_comparison_table.md").write_text(table.to_markdown(index=False), encoding="utf-8")

    errors_df = pd.concat(error_frames, ignore_index=True) if error_frames else pd.DataFrame()
    errors_df.to_csv(RESULTS_DIR / "step07_test_error_analysis.csv", index=False, encoding="utf-8")
    cat_counts = {}
    for cats in errors_df.get("categories", []):
        for c in cats.split(" | "):
            cat_counts[c] = cat_counts.get(c, 0) + 1

    save_json({"step": "07 - Évaluation finale sur test fermé", "test_messages": int(len(test)),
               "selected_configs": finals.to_dict(orient="records"),
               "summary": summary.to_dict(orient="records"),
               "error_categories_best_config": cat_counts, "per_seed": rows},
              RESULTS_DIR / "step07_final_test_summary.json")

    print("Étape 07 terminée.\n")
    print(table.to_string(index=False))
    print("\nCatégories d'erreurs (meilleure configuration, première graine) :")
    for k, v in sorted(cat_counts.items(), key=lambda kv: -kv[1]):
        print(f"  - {k} : {v}")


if __name__ == "__main__":
    run_step07_final_test_eval()
