"""Étape 08b - Apprentissage continu sur de nouvelles données réelles, lot après lot.

v1 : modèle entraîné sur UCI (2011).
v2 : v1 + lot 1, Mishra et Soni (2022)        -> ham / spam / smishing nouveaux.
v3 : v2 + lot 2, Smishtank (2022-2023)         -> smishing récent (faux colis, fausses banques, arnaques).

À chaque version, tous les modèles sont évalués sur TOUS les tests (anciens et nouveaux) :
- progrès sur les nouvelles fraudes ;
- OUBLI éventuel sur les anciennes données ;
- fausses alertes sur les messages légitimes.
Modèles :
- SVM TF-IDF masqué : réentraîné sur toutes les données vues (0,1 s) ;
- RoBERTa : on CONTINUE l'entraînement de la version précédente, soit avec les nouvelles données
  seules (« naïf »), soit avec un rappel d'anciens messages (« replay », technique anti-oubli).
La mise en production (champion / challenger) est décidée sur la VALIDATION, jamais sur le test.
Les versions du SVM sont enregistrées dans models/registry/ (point de départ de mlops/update_model.py).
"""
from pathlib import Path
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.continual import REGISTRY_DIR, build_svm, evaluate, promotion_decision, save_version  # noqa: E402
from common.utils import (DATASETS_DIR, RESULTS_DIR, choose_threshold, is_smoke, load_config,  # noqa: E402
                          relative_degradation, save_json, set_seed)

OUT_DIR = RESULTS_DIR / "step08_continual"


# ------------------------------------------------------------------ données

def load_data(smoke: bool) -> dict:
    uci = pd.read_parquet(DATASETS_DIR / "step08_uci_with_label3.parquet")
    uci["y"] = (uci["label"] == "spam").astype(int)
    uci["source"], uci["categorie"] = "uci", None
    new = pd.read_parquet(DATASETS_DIR / "step08_new_data.parquet")
    new["y"] = (new["label"] == "spam").astype(int)
    new["source"] = new["batch"]
    d = {"uci": {"train": uci[uci["split"] == "train"], "val": uci[uci["split"] == "validation"],
                 "test": uci[uci["split"] == "test"]}}
    for name in new.sort_values("batch_order")["batch"].unique():
        b = new[new["batch"] == name]
        d[name] = {"train": b[b["split"] == "adapt_train"], "val": b[b["split"] == "adapt_val"],
                   "test": b[b["split"] == "new_test"]}
    if smoke:
        s = load_config()["smoke"]
        for k, n in [("train", s["n_train"]), ("val", s["n_val"]), ("test", s["n_test"])]:
            d["uci"][k] = d["uci"][k].sample(min(n, len(d["uci"][k])), random_state=0)
    return {src: {k: v.reset_index(drop=True).copy() for k, v in parts.items()} for src, parts in d.items()}


def union(d: dict, sources: list[str], part: str) -> pd.DataFrame:
    return pd.concat([d[s][part] for s in sources], ignore_index=True)


def new_score(df: pd.DataFrame, prob, th: float) -> float:
    """Score sur un lot de validation : Macro-F1 s'il contient les deux classes, sinon part de fraudes détectées."""
    pred = (np.asarray(prob) >= th).astype(int)
    if df["y"].nunique() == 2:
        return evaluate(df["y"], prob, th)["macro_f1"]
    return float((pred == df["y"].to_numpy()).mean())


# -------------------------------------------------------------- évaluation

def eval_all_tests(meta: dict, d: dict, predict, col: str, th: float, seed: int) -> tuple[list, list]:
    """Évalue un modèle sur le test de chaque source. predict(textes) -> probabilités."""
    rows, cats = [], []
    for src in d:
        t = d[src]["test"]
        p = predict(t[col])
        if t["y"].nunique() == 2:
            e = evaluate(t["y"], p, th, t["label3"], t["campaign_id"], seed)
            f1_pert = evaluate(t["y"], predict(t[col + "_pert"]), th)["macro_f1"] if col + "_pert" in t and \
                t[col + "_pert"].notna().all() else None
            e["macro_f1_perturbe"] = f1_pert
            e["degradation_relative"] = relative_degradation(e["macro_f1"], f1_pert) if f1_pert is not None else None
        else:  # lot sans messages légitimes (Smishtank) : on mesure le rappel
            pred = (p >= th).astype(int)
            pp = (predict(t[col + "_pert"]) >= th).astype(int)
            e = {"n": int(len(t)), "threshold": round(th, 4), "macro_f1": None,
                 "rappel_smishing_pct": round(100 * pred.mean(), 2),
                 "taux_fraudes_manquees_pct": round(100 * (1 - pred.mean()), 2),
                 "rappel_smishing_perturbe_pct": round(100 * pp.mean(), 2)}
            for c, g in t.assign(pred=pred).groupby("categorie"):
                cats.append({**meta, "source": src, "categorie": c, "n": int(len(g)),
                             "rappel_pct": round(100 * g["pred"].mean(), 1)})
        rows.append({**meta, "test": src, **e})
    return rows, cats


def errors_frame(df: pd.DataFrame, prob, th: float, tag: str) -> pd.DataFrame:
    pred = (np.asarray(prob) >= th).astype(int)
    err = pred != df["y"].to_numpy()
    e = df.loc[err, ["msg_id", "source", "label3", "categorie", "text_raw"]].copy()
    e["y_prob_malveillant"] = np.round(np.asarray(prob)[err], 4)
    e["type_erreur"] = np.where(pred[err] == 1, "FP (normal bloqué)", "FN (fraude manquée)")
    e.insert(0, "modele", tag)
    return e


# --------------------------------------------------------------------- SVM

def run_svm(d: dict, seeds: list[int]):
    rows, cats, decisions, errors = [], [], [], []
    if REGISTRY_DIR.exists():
        shutil.rmtree(REGISTRY_DIR)  # registre reconstruit à chaque exécution complète
    col = "text_masked"
    sources = list(d)
    for seed in seeds:
        versions = []  # (nom, modèle, seuil, sources vues)
        for k in range(1, len(sources) + 1):
            seen = sources[:k]
            train, val = union(d, seen, "train"), union(d, seen, "val")
            t0 = time.perf_counter()
            m = build_svm(seed).fit(train[col], train["y"])
            th = choose_threshold(val["y"], m.predict_proba(val[col])[:, 1])
            versions.append((f"v{k}", m, th, seen, time.perf_counter() - t0, train, val))

        for k, (vname, m, th, seen, tt, train, val) in enumerate(versions):
            label = f"{vname} ({' + '.join(seen)})"
            meta = {"modele": "svm_tfidf", "variante": "réentraînement complet", "version": label, "seed": seed,
                    "temps_entrainement_s": round(tt, 2)}
            r, c = eval_all_tests(meta, d, lambda x, m=m: m.predict_proba(x)[:, 1], col, th, seed)
            rows += r
            cats += c
            if seed == seeds[0]:
                for src in sources[1:]:
                    t = d[src]["test"]
                    errors.append(errors_frame(t, m.predict_proba(t[col])[:, 1], th, f"svm {label}"))
            if k > 0:  # décision champion (version précédente) / challenger (cette version)
                _, mc, thc, seen_c, *_ = versions[k - 1]
                old_val, new_val = union(d, seen_c, "val"), d[seen[-1]]["val"]
                pc = lambda df, mm, tt_: mm.predict_proba(df[col])[:, 1]  # noqa: E731
                dec = promotion_decision(
                    evaluate(old_val["y"], pc(old_val, mc, thc), thc)["macro_f1"],
                    evaluate(old_val["y"], pc(old_val, m, th), th)["macro_f1"],
                    new_score(new_val, pc(new_val, mc, thc), thc), new_score(new_val, pc(new_val, m, th), th))
                decisions.append({"modele": "svm_tfidf", "variante": "réentraînement complet",
                                  "lot": seen[-1], "seed": seed, **dec})
        if seed == seeds[0]:
            parent, champion = None, True
            for k, (vname, m, th, seen, tt, train, val) in enumerate(versions):
                promote = True if k == 0 else [x for x in decisions if x["seed"] == seed][k - 1]["promote"]
                vdir = save_version("_".join(seen), m, th, train, {s: d[s]["val"] for s in seen},
                                    {"val_macro_f1": evaluate(val["y"], m.predict_proba(val[col])[:, 1], th)["macro_f1"]},
                                    parent, promote and champion)
                champion = promote and champion
                parent = vdir.name
        print(f"SVM seed={seed} terminé.", flush=True)
    return rows, cats, decisions, errors


# ----------------------------------------------------------------- RoBERTa

def run_roberta(d: dict, seeds: list[int], smoke: bool):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    cfg = load_config()
    rc, tc = cfg["continual"]["roberta"], cfg["transformers"]
    col = rc["input_col"]
    hf = os.environ.get("P01_HF_OVERRIDE") or rc["checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tc["fp16"]) and device.type == "cuda"
    bs, max_len = tc["batch_size"], tc["max_len"]
    base_ep, adapt_ep = (1, 1) if smoke else (rc["base_epochs"], rc["adapt_epochs"])
    tok = AutoTokenizer.from_pretrained(hf)

    def enc(texts):
        return tok(list(texts), truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")

    @torch.no_grad()
    def predict(model, texts):
        model.eval()
        e = enc(texts)
        out = []
        for i in range(0, len(e["input_ids"]), bs * 2):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                lg = model(input_ids=e["input_ids"][i:i + bs * 2].to(device),
                           attention_mask=e["attention_mask"][i:i + bs * 2].to(device)).logits
            out.append(torch.softmax(lg.float(), -1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    def train(model, df, epochs, lr, seed, val):
        """Entraîne et garde l'époque qui maximise le Macro-F1 (seuil optimisé) sur la validation."""
        e = enc(df[col])
        y = torch.tensor(df["y"].to_numpy(), dtype=torch.long)
        loader = DataLoader(TensorDataset(e["input_ids"], e["attention_mask"], y), batch_size=bs, shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        n_pos, n_neg = int(y.sum()), int((1 - y).sum())
        w = torch.tensor([1.0, n_neg / n_pos], device=device) if n_pos and n_neg else None
        crit = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * len(loader)
        sch = get_linear_schedule_with_warmup(opt, int(rc["warmup_ratio"] * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best, best_state, hist = -1.0, None, []
        for _ in range(epochs):
            model.train()
            for ids, mask, yb in loader:
                opt.zero_grad()
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    lg = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
                scaler.scale(crit(lg.float(), yb.to(device))).backward()
                scaler.step(opt)
                scaler.update()
                sch.step()
            p = predict(model, val[col])
            s = evaluate(val["y"], p, choose_threshold(val["y"], p))["macro_f1"]
            hist.append(round(s, 4))
            if s > best:
                best, best_state = s, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        return model, hist

    def fresh(state):
        m = AutoModelForSequenceClassification.from_pretrained(hf, num_labels=2)
        if state is not None:
            m.load_state_dict(state)
        return m.to(device)

    rows, cats, decisions, errors = [], [], [], []
    sources = list(d)
    for seed in seeds:
        set_seed(seed)
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        base, h0 = train(fresh(None), d["uci"]["train"], base_ep, rc["base_lr"], seed, d["uci"]["val"])
        val0 = d["uci"]["val"]
        th0 = choose_threshold(val0["y"], predict(base, val0[col]))
        v1 = {"state": {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}, "th": th0,
              "hist": h0, "time": time.perf_counter() - t0}
        del base
        chains = {"naïf (nouvelles seules)": [v1], "replay (nouvelles + rappel)": [v1]}
        for variant, chain in chains.items():
            for k in range(1, len(sources)):
                seen, batch = sources[:k + 1], sources[k]
                train_df = d[batch]["train"]
                if variant.startswith("replay"):
                    pool = union(d, sources[:k], "train")
                    n = min(int(round(cfg["continual"]["replay_ratio"] * len(train_df))), len(pool))
                    train_df = pd.concat([train_df, pool.iloc[rng.choice(len(pool), n, replace=False)]], ignore_index=True)
                val = union(d, seen, "val")
                set_seed(seed)
                t1 = time.perf_counter()
                m, h = train(fresh(chain[-1]["state"]), train_df, adapt_ep, rc["adapt_lr"], seed, val)
                th = choose_threshold(val["y"], predict(m, val[col]))
                chain.append({"state": {k_: v.detach().cpu().clone() for k_, v in m.state_dict().items()},
                              "th": th, "hist": h, "time": time.perf_counter() - t1})
                del m
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        for variant, chain in chains.items():
            for k, v in enumerate(chain):
                if k == 0 and variant.startswith("replay"):
                    continue  # v1 est commun aux deux variantes : évalué une seule fois
                seen = sources[:k + 1]
                label = f"v{k + 1} ({' + '.join(seen)})"
                m = fresh(v["state"])
                meta = {"modele": "roberta", "variante": "commun" if k == 0 else variant, "version": label,
                        "seed": seed, "temps_entrainement_s": round(v["time"], 1), "f1_val_par_epoque": str(v["hist"])}
                r, c = eval_all_tests(meta, d, lambda x, m=m: predict(m, x), col, v["th"], seed)
                rows += r
                cats += c
                if seed == seeds[0] and k > 0:
                    for src in sources[1:]:
                        t = d[src]["test"]
                        errors.append(errors_frame(t, predict(m, t[col]), v["th"], f"roberta {variant} {label}"))
                if k > 0:
                    prev = fresh(chain[k - 1]["state"])
                    old_val, new_val = union(d, sources[:k], "val"), d[seen[-1]]["val"]
                    dec = promotion_decision(
                        evaluate(old_val["y"], predict(prev, old_val[col]), chain[k - 1]["th"])["macro_f1"],
                        evaluate(old_val["y"], predict(m, old_val[col]), v["th"])["macro_f1"],
                        new_score(new_val, predict(prev, new_val[col]), chain[k - 1]["th"]),
                        new_score(new_val, predict(m, new_val[col]), v["th"]))
                    decisions.append({"modele": "roberta", "variante": variant, "lot": seen[-1], "seed": seed, **dec})
                    del prev
                print(f"RoBERTa seed={seed} {meta['variante']} {label} évalué.", flush=True)
                del m
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    return rows, cats, decisions, errors


# ------------------------------------------------------------------ synthèse

def run_step08_continual() -> None:
    cfg = load_config()
    smoke = is_smoke()
    seeds = cfg["smoke"]["seeds"] if smoke else cfg["seeds"]
    d = load_data(smoke)
    print({s: {k: len(v) for k, v in parts.items()} for s, parts in d.items()})

    rows, cats, decisions, errors = run_svm(d, seeds)
    if os.environ.get("P01_SKIP_TRANSFORMERS", "0") != "1":
        r, c, dec, e = run_roberta(d, seeds, smoke)
        rows, cats, decisions, errors = rows + r, cats + c, decisions + dec, errors + e

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT_DIR / "per_seed.csv", index=False)
    pd.DataFrame(cats).to_csv(OUT_DIR / "rappel_par_categorie.csv", index=False, encoding="utf-8")
    pd.concat(errors, ignore_index=True).to_csv(OUT_DIR / "erreurs_nouvelles_donnees.csv", index=False, encoding="utf-8")
    pd.DataFrame(decisions).to_csv(OUT_DIR / "decisions_mise_en_production.csv", index=False)

    # Tableau large : une ligne par (modèle, variante, version), une colonne par test
    keys = ["modele", "variante", "version"]
    agg = per_seed.groupby(keys + ["test"]).agg(
        f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"), rappel=("rappel_smishing_pct", "mean"),
        bloques=("taux_legitimes_bloques_pct", "mean")).reset_index()
    pm = lambda m, s, k=3: "-" if pd.isna(m) else f"{m:.{k}f} ± {0 if pd.isna(s) else s:.{k}f}"  # noqa: E731
    table = []
    for key, g in agg.groupby(keys, sort=False):
        row = dict(zip(["Modèle", "Variante", "Version"], key))
        for _, r in g.iterrows():
            if pd.notna(r["f1"]):
                row[f"Macro-F1 {r['test']}"] = pm(r["f1"], r["f1_sd"])
                row[f"Rappel smishing {r['test']} %"] = "-" if pd.isna(r["rappel"]) else f"{r['rappel']:.1f}"
                row[f"Légitimes bloqués {r['test']} %"] = "-" if pd.isna(r["bloques"]) else f"{r['bloques']:.2f}"
            else:
                row[f"Rappel {r['test']} %"] = f"{r['rappel']:.1f}"
        table.append(row)
    table = pd.DataFrame(table)
    (OUT_DIR / "tableau_versions.md").write_text(table.to_markdown(index=False), encoding="utf-8")
    cat_table = (pd.DataFrame(cats).groupby(["modele", "variante", "version", "categorie"])["rappel_pct"].mean()
                 .round(1).unstack("categorie")) if cats else pd.DataFrame()
    (OUT_DIR / "rappel_par_categorie.md").write_text(cat_table.reset_index().to_markdown(index=False), encoding="utf-8")
    save_json({"step": "08b - Apprentissage continu", "smoke": smoke,
               "data_sizes": {s: {k: len(v) for k, v in p.items()} for s, p in d.items()},
               "promotion_decisions": decisions, "per_seed": rows}, OUT_DIR / "resume.json")

    print("Étape 08b terminée.\n")
    print(table.to_string(index=False))
    print("\nRappel sur Smishtank par catégorie de fraude :")
    print(cat_table.to_string())
    print("\nDécisions de mise en production (sur validation) :")
    for x in decisions:
        print(f"  - {x['modele']} {x['variante']} lot={x['lot']} seed={x['seed']} : "
              f"{'PROMU' if x['promote'] else 'REFUSÉ'} (gain nouvelles {x['gain_new_val']:+.4f}, "
              f"perte anciennes {x['drop_old_val']:+.4f})")


if __name__ == "__main__":
    run_step08_continual()
