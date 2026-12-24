"""Étape 03 - Déduplication, groupement par campagne et découpage train / validation / test.

Correction : l'ancienne clé de campagne ne lisait que les 6 premiers mots exacts
(5 051 campagnes pour 5 169 messages, presque aucun regroupement). Les campagnes sont
maintenant formées par similarité du texte masqué entier : deux SMS dont la similarité
cosinus (n-grammes de caractères) dépasse le seuil appartiennent à la même campagne,
et la relation est propagée (si A ~ B et B ~ C, alors A, B, C forment une campagne).

Cette étape crée aussi, pour le test seulement, une version perturbée de chaque message
(variantes orthographiques qui gardent le label) pour l'étude de robustesse.
"""
from pathlib import Path
import hashlib
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import radius_neighbors_graph

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.utils import (DATASETS_DIR, compute_sha256, load_config, perturb_text_orthography,  # noqa: E402
                          rel, save_json, update_audit)
from preprocessing.step02_mask_identifiers import mask_text  # noqa: E402


def build_campaigns(masked_texts: pd.Series, msg_ids: pd.Series, threshold: float,
                    ngram: tuple[int, int]) -> np.ndarray:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, lowercase=True, sublinear_tf=True)
    X = vec.fit_transform(masked_texts.astype(str))
    # distance cosinus = 1 - similarité ; on relie les messages à distance <= 1 - seuil
    graph = radius_neighbors_graph(X, radius=1.0 - threshold, metric="cosine", mode="connectivity",
                                   include_self=False)
    _, comp = connected_components(graph, directed=False)
    # identifiant stable : SHA-256 du plus petit msg_id du groupe
    first_id = pd.Series(msg_ids.to_numpy()).groupby(comp).transform("min").to_numpy()
    return np.array(["camp_" + hashlib.sha256(m.encode()).hexdigest()[:10] for m in first_id])


def assign_grouped_splits(df: pd.DataFrame, train_ratio: float, val_ratio: float, seed: int) -> pd.DataFrame:
    """Chaque campagne entière va dans un seul split (aucune fuite), stratifié par label dominant."""
    assert 0 < train_ratio and 0 < val_ratio and train_ratio + val_ratio < 1, "Ratios train/val invalides."
    rng = np.random.default_rng(seed)
    stats = df.groupby("campaign_id").agg(n_msgs=("msg_id", "count"),
                                          spam_share=("label", lambda s: (s == "spam").mean())).reset_index()
    stats["spam_dominant"] = stats["spam_share"] > 0.5
    camp_to_split = {}
    for flag in [True, False]:
        sub = stats[stats["spam_dominant"] == flag].sort_values("campaign_id").reset_index(drop=True)
        sub = sub.iloc[rng.permutation(len(sub))]
        total = sub["n_msgs"].sum()
        cum = 0
        for cid, n in zip(sub["campaign_id"], sub["n_msgs"]):
            if cum < train_ratio * total:
                camp_to_split[cid] = "train"
            elif cum < (train_ratio + val_ratio) * total:
                camp_to_split[cid] = "validation"
            else:
                camp_to_split[cid] = "test"
            cum += n
    out = df.copy()
    out["split"] = out["campaign_id"].map(camp_to_split)
    return out


def run_step03() -> None:
    cfg = load_config()
    in_parquet = DATASETS_DIR / "step02_masked_messages.parquet"
    if not in_parquet.exists():
        raise FileNotFoundError("Sortie de l'étape 02 introuvable. Lancez d'abord step02_mask_identifiers.py.")
    df = pd.read_parquet(in_parquet)

    # 1. Déduplication avant split (même texte, même label)
    n_before = len(df)
    df = df.drop_duplicates(subset=["label", "text_raw"]).reset_index(drop=True)
    conflicts = int(df.groupby("text_raw")["label"].nunique().gt(1).sum())

    # 2. Campagnes par similarité
    c = cfg["campaign"]
    df["campaign_id"] = build_campaigns(df["text_masked"], df["msg_id"], c["cosine_threshold"], tuple(c["char_ngram"]))
    sizes = df["campaign_id"].value_counts()
    purity = df.groupby("campaign_id")["label"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    mixed = int((purity < 1).sum())

    # 3. Splits par campagne
    s = cfg["split"]
    df = assign_grouped_splits(df, s["train"], s["validation"], s["seed"])
    sets = {sp: set(df.loc[df["split"] == sp, "campaign_id"]) for sp in ["train", "validation", "test"]}
    assert not (sets["train"] & sets["validation"]), "Fuite de campagne train/validation."
    assert not (sets["train"] & sets["test"]), "Fuite de campagne train/test."
    assert not (sets["validation"] & sets["test"]), "Fuite de campagne validation/test."

    # 4. Version perturbée du test (robustesse) : on perturbe le texte brut, puis on le masque
    p = cfg["perturbation"]
    rng = np.random.default_rng(p["seed"])
    df["text_raw_pert"] = None
    df["text_masked_pert"] = None
    test_idx = df.index[df["split"] == "test"]
    pert_raw = [perturb_text_orthography(t, rng, p["word_prob"], p["case_prob"]) for t in df.loc[test_idx, "text_raw"]]
    df.loc[test_idx, "text_raw_pert"] = pert_raw
    df.loc[test_idx, "text_masked_pert"] = [mask_text(t)[0] for t in pert_raw]

    out_parquet = DATASETS_DIR / "step03_grouped_splits.parquet"
    df.to_parquet(out_parquet, index=False)
    df.to_csv(DATASETS_DIR / "step03_grouped_splits.csv", index=False, encoding="utf-8")

    summary = {}
    for sp in ["train", "validation", "test"]:
        sub = df[df["split"] == sp]
        summary[sp] = {"num_messages": int(len(sub)), "num_campaigns": int(sub["campaign_id"].nunique()),
                       "label_counts": sub["label"].value_counts().to_dict(), "msg_ids": sub["msg_id"].tolist()}
    campaign_stats = {
        "method": c["method"], "cosine_threshold": c["cosine_threshold"], "char_ngram": c["char_ngram"],
        "num_campaigns": int(len(sizes)), "campaigns_with_2plus_msgs": int((sizes >= 2).sum()),
        "messages_in_multi_msg_campaigns": int(sizes[sizes >= 2].sum()), "largest_campaign": int(sizes.max()),
        "campaigns_with_mixed_labels": mixed,
    }
    save_json({
        "project": "P01 - Fraude SMS et smishing",
        "step": "03 - Groupement par campagne et splits",
        "split_seed": s["seed"],
        "deduplication": {"rows_before": n_before, "rows_after": len(df), "duplicates_removed": n_before - len(df),
                          "same_text_different_label": conflicts},
        "campaigns": campaign_stats,
        "leak_check_passed": True,
        "output_parquet": rel(out_parquet),
        "output_parquet_sha256": compute_sha256(out_parquet),
        "splits": summary,
    }, DATASETS_DIR / "splits" / "split_manifest.json")
    update_audit("step03_grouping_and_splits", {
        "duplicates_removed": n_before - len(df), "campaigns": campaign_stats,
        "split_counts": {k: v["num_messages"] for k, v in summary.items()},
        "perturbed_test_messages": len(test_idx),
    })

    print("Étape 03 terminée.")
    print(f"Doublons supprimés : {n_before - len(df)} | Messages restants : {len(df)}")
    print(f"Campagnes : {len(sizes)} | dont {campaign_stats['campaigns_with_2plus_msgs']} avec 2 messages ou plus "
          f"({campaign_stats['messages_in_multi_msg_campaigns']} messages) | plus grande : {sizes.max()} | "
          f"campagnes à labels mélangés : {mixed}")
    for sp, info in summary.items():
        print(f"  - {sp:10s} : {info['num_messages']:4d} msgs | {info['num_campaigns']:4d} campagnes | {info['label_counts']}")


if __name__ == "__main__":
    run_step03()
