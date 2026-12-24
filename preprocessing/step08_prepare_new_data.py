"""Étape 08a - Préparer les lots de nouvelles données, dans leur ordre d'arrivée.

Lot 1 : SMS Phishing Dataset (Mishra et Soni, 2022) - ham / spam / smishing.
Lot 2 : Smishtank (2022-2023) - uniquement des SMS de smishing signalés par des utilisateurs.

Pour chaque lot :
1. lecture et harmonisation des étiquettes ;
2. retrait de ce qui n'est pas vraiment nouveau : copies exactes et quasi-copies (similarité >= 0,70)
   de tout ce qui a été vu avant (UCI et lots précédents). Les garder gonflerait les scores ;
3. campagnes par similarité, puis découpage adapt_train / adapt_val / new_test par campagne.
En plus, l'étiquette « smishing » de Mishra est reportée sur les spams UCI recopiés, pour mesurer la
détection des vraies fraudes sur le test UCI.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.utils import (DATASETS_DIR, PROJECT_ROOT, compute_sha256, load_config,  # noqa: E402
                          perturb_text_orthography, rel, save_json)
from preprocessing.step02_mask_identifiers import mask_text  # noqa: E402
from preprocessing.step03_group_and_split import build_campaigns  # noqa: E402

SOURCES = {
    "mishra2022": {"title": "SMS Phishing Dataset for Machine Learning and Pattern Recognition (Mishra et Soni, 2022)",
                   "url": "https://data.mendeley.com/datasets/f45bkkt8pr/1", "license": "CC BY 4.0"},
    "smishtank2023": {"title": "Smishing Dataset I : Smishtank.com (Timko et Rahman, 2024)",
                      "url": "https://smishtank.com/dataset", "license": "voir smishtank.com (usage recherche, citation)"},
}


def norm(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)


def read_batch(name: str, path: Path) -> pd.DataFrame:
    if name == "mishra2022":
        df = pd.read_csv(path, encoding="utf-8")
        out = pd.DataFrame({"text_raw": df["TEXT"], "label3": df["LABEL"].astype(str).str.strip().str.lower()})
        out["categorie"] = None
    elif name == "smishtank2023":
        # fichier majoritairement UTF-8 avec quelques octets invalides : remplacés plutôt que de tout perdre
        df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
        out = pd.DataFrame({"text_raw": df["MainText"], "label3": "smishing", "categorie": df["Message Categories"]})
    else:
        raise ValueError(f"Lot inconnu : {name}")
    out["text_raw"] = out["text_raw"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    out = out[out["text_raw"].str.len() > 0]
    assert set(out["label3"]) <= {"ham", "spam", "smishing"}, out["label3"].unique()
    return out.drop_duplicates(subset=["label3", "text_raw"]).reset_index(drop=True)


def split_by_campaign(df: pd.DataFrame, train: float, val: float, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    dom = df.groupby("campaign_id")["label3"].agg(lambda s: s.value_counts().index[0])
    sizes = df["campaign_id"].value_counts()
    out = {}
    for lab in sorted(dom.unique()):
        camps = sorted(dom[dom == lab].index)
        camps = [camps[i] for i in rng.permutation(len(camps))]
        total, cum = sizes[camps].sum(), 0
        for c in camps:
            out[c] = "adapt_train" if cum < train * total else ("adapt_val" if cum < (train + val) * total else "new_test")
            cum += sizes[c]
    return df["campaign_id"].map(out)


def run_step08_prepare() -> None:
    cfg = load_config()
    nc = cfg["new_data"]
    uci = pd.read_parquet(DATASETS_DIR / "step03_grouped_splits.parquet")
    seen_text = uci[["text_raw", "text_masked"]].copy()           # tout ce qui a déjà été vu
    pcfg = cfg["perturbation"]
    rng = np.random.default_rng(pcfg["seed"])
    frames, report = [], {}

    for order, b in enumerate(nc["batches"], start=1):
        name, raw = b["name"], PROJECT_ROOT / b["raw_file"]
        if not raw.exists():
            print(f"Lot {name} absent ({rel(raw)}) : ignoré.")
            continue
        m = read_batch(name, raw)
        m["msg_id"] = [f"{name}_{i:05d}" for i in range(len(m))]
        masked = [mask_text(t) for t in m["text_raw"]]
        m["text_masked"] = [x[0] for x in masked]
        m["mask_url_count"] = [x[1]["url"] for x in masked]
        m["mask_phone_count"] = [x[1]["phone_or_num"] for x in masked]
        m["mask_id_count"] = [x[1]["code_id"] for x in masked]
        m["label"] = np.where(m["label3"] == "ham", "ham", "spam")  # binaire : spam + smishing = malveillant

        exact = norm(m["text_raw"]).isin(set(norm(seen_text["text_raw"])))
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        vec.fit(pd.concat([seen_text["text_masked"], m["text_masked"]]))
        nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(vec.transform(seen_text["text_masked"]))
        m["max_sim_to_seen"] = 1 - nn.kneighbors(vec.transform(m["text_masked"]))[0][:, 0]
        near = (~exact) & (m["max_sim_to_seen"] >= nc["near_duplicate_threshold"])

        if name == "mishra2022":  # report de l'étiquette smishing sur les spams UCI recopiés
            lab = m[exact].assign(k=norm(m.loc[exact, "text_raw"])).drop_duplicates("k").set_index("k")["label3"]
            uci["label3"] = norm(uci["text_raw"]).map(lab)

        new = m[~exact & ~near].copy().reset_index(drop=True)
        new["batch"], new["batch_order"] = name, order
        new["campaign_id"] = [f"{name}_{c}" for c in build_campaigns(
            new["text_masked"], new["msg_id"], cfg["campaign"]["cosine_threshold"], tuple(cfg["campaign"]["char_ngram"]))]
        new["split"] = split_by_campaign(new, nc["adapt_train"], nc["adapt_val"], nc["split_seed"])
        pert = [perturb_text_orthography(t, rng, pcfg["word_prob"], pcfg["case_prob"]) for t in new["text_raw"]]
        new["text_raw_pert"] = pert
        new["text_masked_pert"] = [mask_text(t)[0] for t in pert]
        frames.append(new)
        seen_text = pd.concat([seen_text, new[["text_raw", "text_masked"]]], ignore_index=True)

        counts = {sp: new[new["split"] == sp]["label3"].value_counts().to_dict()
                  for sp in ["adapt_train", "adapt_val", "new_test"]}
        report[name] = {**SOURCES[name], "order": order, "file": rel(raw), "sha256": compute_sha256(raw),
                        "messages_after_dedup": int(len(m)), "label_counts_all": m["label3"].value_counts().to_dict(),
                        "exact_copies_of_seen": int(exact.sum()), "near_copies_of_seen": int(near.sum()),
                        "truly_new_messages": int(len(new)), "split_label_counts": counts,
                        "split_msg_ids": {sp: new.loc[new["split"] == sp, "msg_id"].tolist() for sp in counts}}
        print(f"Lot {order} {name} : {len(m)} messages | copies exactes de messages déjà vus : {int(exact.sum())} | "
              f"quasi-copies : {int(near.sum())} | vraiment nouveaux : {len(new)} {new['label3'].value_counts().to_dict()}")
        for sp, c in counts.items():
            print(f"    - {sp:11s} : {sum(c.values()):4d} msgs | {c}")

    if "label3" not in uci:
        uci["label3"] = None
    uci.to_parquet(DATASETS_DIR / "step08_uci_with_label3.parquet", index=False)
    allnew = pd.concat(frames, ignore_index=True)
    out = DATASETS_DIR / "step08_new_data.parquet"
    allnew.to_parquet(out, index=False)
    allnew.drop(columns=["text_raw_pert", "text_masked_pert"]).to_csv(DATASETS_DIR / "step08_new_data.csv",
                                                                        index=False, encoding="utf-8")
    report["uci_smishing_labels_by_split"] = uci.groupby("split")["label3"].value_counts().unstack(fill_value=0).to_dict(orient="index")
    report["output_parquet"] = rel(out)
    save_json(report, DATASETS_DIR / "splits" / "step08_new_data_manifest.json")
    print("Étape 08a terminée.")


if __name__ == "__main__":
    run_step08_prepare()
