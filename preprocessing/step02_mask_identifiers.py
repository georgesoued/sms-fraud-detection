"""Étape 02 - Masquage contrôlé des identifiants (URL, numéros, codes).

Correction : les balises sont maintenant des mots uniques (xxurl, xxphone, xxid).
Avant, la balise <PHONE> était découpée par TF-IDF en mot « phone », confondu avec le vrai
mot anglais « phone » (5 des 7 fausses alertes du test contenaient ce mot).
"""
from pathlib import Path
import re
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.utils import DATASETS_DIR, compute_sha256, load_config, rel, update_audit  # noqa: E402

URL_PATTERN = re.compile(
    r"(?i)\b(?:https?://|www\.)\S+|\b[a-z0-9.-]+\.(?:com|net|org|co|uk|io|info|biz|me|ly|bit)\b(?:/\S*)?")
# (?<!\d) / (?!\d) au lieu de \w : « 08452810075over18 » est aussi masqué.
PHONE_PATTERN = re.compile(r"(?<![\w\d])(?:\+?\d[\d\s\-().]{6,}\d|\d{5,})(?!\d)")
CODE_ID_PATTERN = re.compile(r"\b(?=[A-Z0-9_-]*\d)(?=[A-Z0-9_-]*[A-Z])[A-Z0-9_-]{5,}\b")

_TAGS = load_config()["masking"]


def mask_text(text: str) -> tuple[str, dict[str, int]]:
    """Remplace URL, codes alphanumériques et numéros par des balises en un seul mot."""
    counts = {"url": 0, "phone_or_num": 0, "code_id": 0}

    def _sub(kind: str, tag: str):
        def f(_m: re.Match) -> str:
            counts[kind] += 1
            return f" {tag} "
        return f

    masked = URL_PATTERN.sub(_sub("url", _TAGS["url"]), text)
    masked = CODE_ID_PATTERN.sub(_sub("code_id", _TAGS["id"]), masked)
    masked = PHONE_PATTERN.sub(_sub("phone_or_num", _TAGS["phone"]), masked)
    return re.sub(r"\s+", " ", masked).strip(), counts


def run_step02() -> None:
    in_parquet = DATASETS_DIR / "step01_raw_messages.parquet"
    if not in_parquet.exists():
        raise FileNotFoundError("Sortie de l'étape 01 introuvable. Lancez d'abord step01_audit_and_raw.py.")
    df = pd.read_parquet(in_parquet)

    results = [mask_text(t) for t in df["text"].astype(str)]
    df["text_raw"] = df["text"].astype(str)
    df["text_masked"] = [r[0] for r in results]
    df["mask_url_count"] = [r[1]["url"] for r in results]
    df["mask_phone_count"] = [r[1]["phone_or_num"] for r in results]
    df["mask_id_count"] = [r[1]["code_id"] for r in results]

    assert (df["text_masked"].str.strip() != "").all(), "Des messages sont devenus vides après masquage."
    # Les balises ne doivent pas exister dans le texte d'origine (sinon ambiguïté).
    for tag in _TAGS.values():
        assert not df["text_raw"].str.lower().str.contains(tag).any(), f"La balise {tag} existe déjà dans le corpus."

    out_parquet = DATASETS_DIR / "step02_masked_messages.parquet"
    df.to_parquet(out_parquet, index=False)
    df.to_csv(DATASETS_DIR / "step02_masked_messages.csv", index=False, encoding="utf-8")

    totals = {"url": int(df["mask_url_count"].sum()), "phone_or_num": int(df["mask_phone_count"].sum()),
              "code_id": int(df["mask_id_count"].sum())}
    touched = int(((df["mask_url_count"] + df["mask_phone_count"] + df["mask_id_count"]) > 0).sum())
    update_audit("step02_masking", {
        "tags": _TAGS,
        "masked_tokens_total": totals,
        "messages_with_any_mask": touched,
        "output_parquet": rel(out_parquet),
        "output_parquet_sha256": compute_sha256(out_parquet),
    })
    print("Étape 02 terminée.")
    print(f"Jetons masqués : {totals} | Messages touchés : {touched} / {len(df)}")


if __name__ == "__main__":
    run_step02()
