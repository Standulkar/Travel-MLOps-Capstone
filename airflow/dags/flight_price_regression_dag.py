
from datetime import datetime
from pathlib import Path
import sys

from airflow import DAG
from airflow.operators.python import PythonOperator


# Locate project scripts
PROJECT_ROOT = Path("/opt/airflow")
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

sys.path.insert(0, str(SCRIPTS_DIR))

from load_data import load_flight_data
from validate_data import validate_flight_data
from preprocess_data import preprocess_flight_data
from train_model import train_model
from evaluate_model import evaluate_model
from mlflow_tracking import track_model


with DAG(
    dag_id="flight_price_regression_pipeline",
    description="Automated flight price regression ML pipeline",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["regression", "machine-learning", "mlflow"],
) as dag:

    data_ingestion = PythonOperator(
        task_id="data_ingestion",
        python_callable=load_flight_data,
        do_xcom_push=False,
    )

    data_validation = PythonOperator(
        task_id="data_validation",
        python_callable=validate_flight_data,
        do_xcom_push=False,
    )

    data_preprocessing = PythonOperator(
        task_id="data_preprocessing",
        python_callable=preprocess_flight_data,
        do_xcom_push=False,
    )

    model_training = PythonOperator(
        task_id="model_training",
        python_callable=train_model,
        do_xcom_push=False,
    )

    model_evaluation = PythonOperator(
        task_id="model_evaluation",
        python_callable=evaluate_model,
        do_xcom_push=False,
    )

    mlflow_tracking = PythonOperator(
        task_id="mlflow_tracking",
        python_callable=track_model,
        do_xcom_push=False,
    )

    (
        data_ingestion
        >> data_validation
        >> data_preprocessing
        >> model_training
        >> model_evaluation
        >> mlflow_tracking
    )
