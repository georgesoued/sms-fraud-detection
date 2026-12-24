"""Lance tout le pipeline P01 dans l'ordre (étapes 01 à 07).

    python run_pipeline.py                      # benchmark complet
    python run_pipeline.py --smoke              # test rapide sur un petit lot (N1)
    python run_pipeline.py --skip-transformers  # sans BERT / RoBERTa / XLM-R (ordinateur sans GPU)
    python run_pipeline.py --from 5             # reprendre à partir de l'étape 05
    python run_pipeline.py --from 8             # seulement l'apprentissage sur nouvelles données
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    (1, "preprocessing/step01_audit_and_raw.py"),
    (2, "preprocessing/step02_mask_identifiers.py"),
    (3, "preprocessing/step03_group_and_split.py"),
    (4, "training/step04_baselines.py"),
    (4, "training/step04_neural.py"),
    (4, "training/step04_transformers.py"),
    (5, "training/step05_calibrate_threshold.py"),
    (6, "training/step06_human_review_queue.py"),
    (7, "training/step07_final_test_eval.py"),
    (8, "preprocessing/step08_prepare_new_data.py"),
    (8, "training/step08_continual_learning.py"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-transformers", action="store_true")
    ap.add_argument("--from", dest="start", type=int, default=1)
    args = ap.parse_args()

    env = dict(os.environ, P01_SMOKE="1" if args.smoke else "0", PYTHONUNBUFFERED="1")
    for num, script in STEPS:
        if num < args.start or (args.skip_transformers and "transformers" in script):
            continue
        env["P01_SKIP_TRANSFORMERS"] = "1" if args.skip_transformers else "0"
        print(f"\n===== Étape {num:02d} : {script} =====", flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, env=env, check=True)
        print(f"(durée : {time.time() - t0:.0f} s)", flush=True)
    print("\nPipeline terminé. Résultats dans le dossier results/.")


if __name__ == "__main__":
    main()
