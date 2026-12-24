"""Étape 04c - Transformers pré-entraînés : BERT, RoBERTa, XLM-R (à lancer sur GPU, ex. Kaggle).

Corrections par rapport à la version CPU :
- plusieurs époques (5 en tête gelée, 4 en adaptation complète) et 3 graines ;
- texte brut ET texte masqué, comme pour les autres familles ;
- précision mixte (fp16) sur GPU, planification du taux d'apprentissage avec échauffement ;
- l'époque retenue est la meilleure sur la VALIDATION (le test n'intervient pas) ;
- latence mesurée sur CPU, comme pour les autres familles ;
- chaque expérience est sauvegardée dès qu'elle finit : si la session Kaggle s'arrête,
  relancer le script reprend là où il s'était arrêté.

Variable d'environnement facultative : P01_HF_OVERRIDE=<dossier> remplace tous les modèles par un
modèle local (utilisé seulement pour tester le code sans internet).
"""
from pathlib import Path
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.utils import (RESULTS_DIR, bootstrap_ci_f1, compute_ece, is_smoke, load_config,  # noqa: E402
                          load_splits, pred_frame, save_json, save_predictions, set_seed)

RUNS_DIR = RESULTS_DIR / "runs_transformers"


def encode(tokenizer, texts, max_len: int) -> TensorDataset:
    enc = tokenizer(list(texts), truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
    return TensorDataset(enc["input_ids"], enc["attention_mask"])


@torch.no_grad()
def predict(model, ds: TensorDataset, device, batch_size: int, use_amp: bool) -> np.ndarray:
    model.eval()
    out = []
    for ids, mask in DataLoader(ds, batch_size=batch_size * 2):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def p95_latency_cpu(model, tokenizer, texts, max_len: int) -> float:
    model = model.to("cpu").float().eval()
    lat = []
    for t in texts:
        s = time.perf_counter()
        enc = tokenizer([t], truncation=True, max_length=max_len, return_tensors="pt")
        model(**enc)
        lat.append((time.perf_counter() - s) * 1000)
    return float(np.percentile(lat, 95))


def run_one(short, hf_name, col, regime, rc, seed, data, cfg, device, smoke):
    tc = cfg["transformers"]
    train, val, test = data
    max_len, bs = tc["max_len"], tc["batch_size"]
    use_amp = bool(tc["fp16"]) and device.type == "cuda"
    epochs = cfg["smoke"]["transformer_epochs"] if smoke else rc["epochs"]

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    model = AutoModelForSequenceClassification.from_pretrained(hf_name, num_labels=2).to(device)
    if rc["freeze"]:
        # Tête gelée : seul le classifieur final apprend, l'encodeur garde ses poids pré-entraînés
        for name, p in model.named_parameters():
            p.requires_grad = ("classifier" in name) or ("score" in name)

    tr = encode(tokenizer, train[col], max_len)
    ds_val, ds_test, ds_pert = (encode(tokenizer, val[col], max_len), encode(tokenizer, test[col], max_len),
                                encode(tokenizer, test[col + "_pert"], max_len))
    y_train = torch.tensor(train["y"].to_numpy(), dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(tr.tensors[0], tr.tensors[1], y_train), batch_size=bs, shuffle=True, generator=g)

    n_pos, n_neg = max(int(y_train.sum()), 1), max(int((1 - y_train).sum()), 1)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, n_neg / n_pos], device=device))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=rc["lr"], weight_decay=0.01)
    total_steps = epochs * len(loader)
    sched = get_linear_schedule_with_warmup(opt, int(rc.get("warmup_ratio", 0.0) * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = {"f1": -1.0}
    history = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for ids, mask, yb in loader:
            opt.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            loss = criterion(logits.float(), yb.to(device))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        p_val = predict(model, ds_val, device, bs, use_amp)
        f1_val = f1_score(val["y"], (p_val >= 0.5).astype(int), average="macro")
        history.append(round(float(f1_val), 4))
        print(f"   époque {ep}/{epochs} : macro_f1_val={f1_val:.4f}", flush=True)
        if f1_val > best["f1"]:  # choix de l'époque sur la validation uniquement
            best = {"f1": f1_val, "epoch": ep, "p_val": p_val,
                    "p_test": predict(model, ds_test, device, bs, use_amp),
                    "p_pert": predict(model, ds_pert, device, bs, use_amp)}
    train_time = time.perf_counter() - t0

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    peak_mem = round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else None
    lat = p95_latency_cpu(model, tokenizer, val[col].head(cfg["latency"]["n_messages"] // 4).tolist(), max_len)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    p_val = best["p_val"]
    y_pred = (p_val >= 0.5).astype(int)
    lo, hi = bootstrap_ci_f1(val["y"], y_pred, val["campaign_id"], seed=seed, n_boot=300)
    meta = {"model": short, "regime": regime, "input_col": col, "seed": seed}
    row = {**meta, "hf_checkpoint": hf_name, "n_val": len(val), "epochs_max": epochs, "best_epoch": best["epoch"],
           "val_f1_by_epoch": json.dumps(history),
           "macro_f1": round(float(f1_score(val["y"], y_pred, average="macro")), 4),
           "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
           "auprc": round(float(average_precision_score(val["y"], p_val)), 4),
           "ece": round(compute_ece(val["y"].to_numpy(), p_val), 4),
           "p95_latency_ms_cpu": round(lat, 2), "train_time_s": round(train_time, 1),
           "n_params": n_params, "n_trainable_params": n_trainable, "gpu_peak_mem_mb": peak_mem,
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    return row, pred_frame(val, p_val, meta), pred_frame(test, best["p_test"], meta, best["p_pert"])


def run_step04_transformers() -> None:
    cfg = load_config()
    tc = cfg["transformers"]
    smoke = is_smoke()
    seeds = cfg["smoke"]["seeds"] if smoke else cfg["seeds"]
    models = {k: v for k, v in tc["models"].items() if not smoke or k in cfg["smoke"]["transformer_models"]}
    override = os.environ.get("P01_HF_OVERRIDE")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Transformers sur : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    if device.type == "cpu" and not smoke:
        print("ATTENTION : pas de GPU détecté. Sur Kaggle, activez Settings > Accelerator > GPU.")

    data = load_splits()
    run_dir = RUNS_DIR / ("smoke" if smoke else "full")
    run_dir.mkdir(parents=True, exist_ok=True)
    rows, fv, ft = [], [], []
    plan = [(s, h, c, r, rc, seed) for s, h in models.items() for c in tc["input_cols"]
            for r, rc in tc["regimes"].items() for seed in seeds]
    for i, (short, hf_name, col, regime, rc, seed) in enumerate(plan, 1):
        tag = f"{short}__{col}__{regime}__{seed}"
        if (run_dir / f"{tag}.json").exists():  # reprise après interruption
            print(f"[{i}/{len(plan)}] {tag} : déjà fait, on passe.")
            rows.append(json.loads((run_dir / f"{tag}.json").read_text(encoding="utf-8")))
            fv.append(pd.read_parquet(run_dir / f"{tag}__val.parquet"))
            ft.append(pd.read_parquet(run_dir / f"{tag}__test.parquet"))
            continue
        print(f"[{i}/{len(plan)}] {tag}", flush=True)
        row, pv, pt = run_one(short, override or hf_name, col, regime, rc, seed, data, cfg, device, smoke)
        pv.to_parquet(run_dir / f"{tag}__val.parquet", index=False)
        pt.to_parquet(run_dir / f"{tag}__test.parquet", index=False)
        save_json(row, run_dir / f"{tag}.json")
        rows.append(row)
        fv.append(pv)
        ft.append(pt)
        print(f"   -> meilleure époque {row['best_epoch']} | macro_f1_val={row['macro_f1']} | {row['train_time_s']} s")

    save_predictions(fv, ft, "transformers")
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_DIR / "step04_transformers_val_summary.csv", index=False)
    save_json({"step": "04 - Transformers (validation)", "smoke": smoke, "records": rows},
              RESULTS_DIR / "step04_transformers_val_summary.json")
    print("Étape 04c terminée.")
    print(summary.groupby(["model", "regime", "input_col"])[["macro_f1", "auprc", "ece"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    run_step04_transformers()
