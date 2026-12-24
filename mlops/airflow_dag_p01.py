"""DAG Airflow : entraînement continu quotidien du filtre anti-smishing (P01).

Ce fichier n'est pas exécuté sur Kaggle : il montre comment industrialiser mlops/update_model.py.
Placé dans le dossier dags/ d'un serveur Airflow, il lance chaque nuit :
  1. la détection d'un nouveau lot de SMS étiquetés (déposé par l'équipe antifraude dans inbox/) ;
  2. la mise à jour du modèle (challenger) et la décision champion / challenger ;
  3. l'archivage du lot traité.
Si aucun lot n'est arrivé, le DAG s'arrête proprement sans rien changer.
"""
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator

PROJECT = Path("/opt/p01/sms-fraud-detection")   # emplacement du projet sur le serveur
INBOX = PROJECT / "datasets" / "inbox"            # nouveaux lots étiquetés (CSV : text, label)
ARCHIVE = PROJECT / "datasets" / "inbox_done"


def new_batch_available(**context) -> bool:
    files = sorted(INBOX.glob("*.csv"))
    if files:
        context["ti"].xcom_push(key="batch", value=str(files[0]))
    return bool(files)


with DAG(
    dag_id="p01_smishing_continual_training",
    description="Apprentissage continu du filtre anti-smishing (SVM TF-IDF, champion / challenger)",
    start_date=datetime(2027, 1, 1),
    schedule="0 2 * * *",           # chaque nuit à 2 h
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=10)},
    tags=["p01", "smishing", "mlops"],
) as dag:
    check = ShortCircuitOperator(task_id="nouveau_lot_disponible", python_callable=new_batch_available)

    update = BashOperator(
        task_id="mettre_a_jour_le_modele",
        bash_command=(f"cd {PROJECT} && python mlops/update_model.py "
                      "--new-data {{ ti.xcom_pull(task_ids='nouveau_lot_disponible', key='batch') }}"),
    )

    archive = BashOperator(
        task_id="archiver_le_lot",
        bash_command=(f"mkdir -p {ARCHIVE} && mv "
                      "{{ ti.xcom_pull(task_ids='nouveau_lot_disponible', key='batch') }} " + str(ARCHIVE)),
    )

    check >> update >> archive
