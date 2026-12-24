"""Étape 04b - Réseaux neuronaux entraînés de zéro : TextCNN et BiLSTM.

Corrections : tokenisation adaptée aux balises xxurl / xxphone / xxid, latence mesurée
sur CPU comme pour les autres familles, prédictions du test écrites dans results/heldout/.
"""
from collections import Counter
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.utils import (RESULTS_DIR, bootstrap_ci_f1, compute_ece, is_smoke, load_config,  # noqa: E402
                          load_splits, pred_frame, save_json, save_predictions, set_seed)


def tokenize(text: str) -> list[str]:
    # Les balises xxurl, xxphone, xxid sont des mots ordinaires : un seul jeton chacune.
    tokens = re.findall(r"[a-z0-9']+|[!?.,£$]", text.lower())
    return tokens if tokens else ["<unk>"]


def build_vocab(texts: list[str], min_freq: int = 2, max_size: int = 20000) -> dict[str, int]:
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, freq in counter.most_common(max_size):
        if freq >= min_freq and tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int = 128) -> list[int]:
    ids = [vocab.get(tok, 1) for tok in tokenize(text)][:max_len]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


class SmsSequenceDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray, vocab: dict[str, int], max_len: int = 128):
        self.X = np.array([encode_text(t, vocab, max_len) for t in texts], dtype=np.int64)
        self.y = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return torch.tensor(self.X[idx], dtype=torch.long), torch.tensor(self.y[idx], dtype=torch.float32)


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, num_filters: int = 100, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, num_filters, kernel_size=k) for k in (2, 3, 4)])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x).transpose(1, 2)  # (B, E, L)
        pooled = [torch.max(torch.relu(conv(emb)), dim=2).values for conv in self.convs]
        feat = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(feat).squeeze(-1)


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        out, _ = self.lstm(emb)
        # Max pooling temporel sur la séquence
        feat = torch.max(out, dim=1).values
        return self.fc(self.dropout(feat)).squeeze(-1)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i:i + batch_size], dtype=torch.long, device=device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


@torch.no_grad()
def p95_latency_cpu(model: nn.Module, texts: list[str], vocab: dict, max_len: int) -> float:
    """Latence d'un message (encodage + prédiction) sur CPU, pour comparer à matériel identique."""
    model = model.to("cpu").eval()
    lat = []
    for t in texts:
        s = time.perf_counter()
        x = torch.tensor([encode_text(t, vocab, max_len)], dtype=torch.long)
        torch.sigmoid(model(x))
        lat.append((time.perf_counter() - s) * 1000)
    return float(np.percentile(lat, 95))


def run_step04_neural() -> None:
    cfg = load_config()
    smoke = is_smoke()
    nc = cfg["neural"]
    seeds = cfg["smoke"]["seeds"] if smoke else cfg["seeds"]
    epochs = cfg["smoke"]["neural_epochs"] if smoke else nc["epochs"]
    max_len = nc["max_len"]
    train, val, test = load_splits()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entraînement neuronal sur : {device}")

    y_train = train["y"].to_numpy()
    n_pos, n_neg = max(y_train.sum(), 1), max((1 - y_train).sum(), 1)
    rows, frames_val, frames_test = [], [], []

    for col in ["text_raw", "text_masked"]:
        for model_name in ["textcnn", "bilstm"]:
            for seed in seeds:
                set_seed(seed)
                vocab = build_vocab(train[col].tolist())
                train_ds = SmsSequenceDataset(train[col].tolist(), y_train, vocab, max_len)
                g = torch.Generator().manual_seed(seed)
                loader = DataLoader(train_ds, batch_size=nc["batch_size"], shuffle=True, generator=g)
                model = (TextCNN(len(vocab)) if model_name == "textcnn" else BiLSTMClassifier(len(vocab))).to(device)
                # Entropie croisée pondérée (cadrage) : la classe spam, minoritaire, pèse plus
                criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device))
                opt = torch.optim.AdamW(model.parameters(), lr=nc["lr"], weight_decay=1e-4)

                t0 = time.perf_counter()
                for _ in range(epochs):
                    model.train()
                    for xb, yb in loader:
                        xb, yb = xb.to(device), yb.to(device)
                        opt.zero_grad()
                        loss = criterion(model(xb), yb)
                        loss.backward()
                        opt.step()
                train_time = time.perf_counter() - t0

                enc = lambda texts: np.array([encode_text(t, vocab, max_len) for t in texts], dtype=np.int64)  # noqa: E731
                p_val = predict(model, enc(val[col]), device)
                p_test = predict(model, enc(test[col]), device)
                p_pert = predict(model, enc(test[col + "_pert"]), device)
                lat = p95_latency_cpu(model, val[col].head(cfg["latency"]["n_messages"]).tolist(), vocab, max_len)

                y_pred = (p_val >= 0.5).astype(int)
                lo, hi = bootstrap_ci_f1(val["y"], y_pred, val["campaign_id"], seed=seed, n_boot=300)
                meta = {"model": model_name, "regime": "standard", "input_col": col, "seed": seed}
                rows.append({
                    **meta, "n_val": len(val), "epochs": epochs,
                    "macro_f1": round(f1_score(val["y"], y_pred, average="macro"), 4),
                    "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                    "auprc": round(average_precision_score(val["y"], p_val), 4),
                    "ece": round(compute_ece(val["y"].to_numpy(), p_val), 4),
                    "p95_latency_ms_cpu": round(lat, 4),
                    "train_time_s": round(train_time, 2),
                    "n_params": int(sum(p.numel() for p in model.parameters())),
                    "device": str(device),
                })
                frames_val.append(pred_frame(val, p_val, meta))
                frames_test.append(pred_frame(test, p_test, meta, p_pert))
                print(f"{model_name:8s} {col:12s} seed={seed} macro_f1_val={rows[-1]['macro_f1']}")

    save_predictions(frames_val, frames_test, "neural")
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_DIR / "step04_neural_val_summary.csv", index=False)
    save_json({"step": "04 - TextCNN / BiLSTM (validation)", "smoke": smoke, "records": rows},
              RESULTS_DIR / "step04_neural_val_summary.json")
    print("Étape 04b terminée.")
    print(summary.groupby(["model", "input_col"])[["macro_f1", "auprc", "ece"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    run_step04_neural()
