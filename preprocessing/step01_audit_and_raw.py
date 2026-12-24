"""Étape 01 - Messages bruts : chargement, contrôles de conformité, empreinte SHA-256, audit."""
from datetime import datetime, timezone
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.utils import DATASETS_DIR, PROJECT_ROOT, compute_sha256, load_config, rel, save_json  # noqa: E402


def run_step01() -> None:
    cfg = load_config()["data"]
    raw_file = PROJECT_ROOT / cfg["raw_file"]
    if not raw_file.exists():
        raise FileNotFoundError(f"Fichier introuvable : {rel(raw_file)}")

    # Le fichier UCI est encodé en UTF-8. L'ancienne lecture en latin-1 transformait "£" en "Â£".
    df = pd.read_csv(raw_file, sep="\t", header=None, names=["label", "text"],
                     encoding=cfg["encoding"], quoting=3)

    total_rows = len(df)
    missing_label = int(df["label"].isna().sum())
    missing_text = int(df["text"].isna().sum())
    empty_text = int((df["text"].fillna("").astype(str).str.strip() == "").sum())

    df["label"] = df["label"].astype(str).str.strip()
    df["text"] = df["text"].astype(str)
    df["msg_id"] = [f"msg_{i:05d}" for i in range(total_rows)]
    df["char_len"] = df["text"].str.len()
    df["word_len"] = df["text"].str.split().str.len()
    label_counts = df["label"].value_counts().to_dict()

    assert total_rows > 0, "Le corpus chargé est vide."
    assert missing_label == 0, "Des labels sont manquants."
    assert missing_text == 0 and empty_text == 0, "Des textes sont vides ou manquants."
    assert set(df["label"].unique()) <= {"ham", "spam"}, f"Classes inattendues : {df['label'].unique()}"
    assert not df["text"].str.contains("Â£").any(), "Problème d'encodage : 'Â£' présent."

    out_parquet = DATASETS_DIR / "step01_raw_messages.parquet"
    df.to_parquet(out_parquet, index=False)
    df.to_csv(DATASETS_DIR / "step01_raw_messages.csv", index=False, encoding="utf-8")

    save_json({
        "project": "P01 - Fraude SMS et smishing",
        "step01_raw": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source": {
                "name": "UCI SMS Spam Collection",
                "url": "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
                "local_file": rel(raw_file),
                "license": "CC BY 4.0 (fiche UCI)",
                "language": "en",
                "encoding": cfg["encoding"],
            },
            "file_integrity": {"size_bytes": raw_file.stat().st_size, "sha256": compute_sha256(raw_file)},
            "num_messages": total_rows,
            "classes_counts": label_counts,
            "missing_label": missing_label,
            "missing_text": missing_text,
            "empty_text": empty_text,
            "smishing_note": "Le spam ne prouve pas la fraude ; un sous-corpus de smishing vérifié reste à constituer.",
            "output_parquet": rel(out_parquet),
            "output_parquet_sha256": compute_sha256(out_parquet),
        },
    }, DATASETS_DIR / "audit" / "data_audit.json")

    print("Étape 01 terminée.")
    print(f"Messages : {total_rows} | Répartition : {label_counts}")


if __name__ == "__main__":
    run_step01()
