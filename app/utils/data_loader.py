import os
import pandas as pd
import streamlit as st

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


@st.cache_data
def get_data(folder=str(DATA_DIR)):
    hourly_file = os.path.join(folder, "hourly_report.csv")
    rain_file = os.path.join(folder, "rain_report.csv")
    master_file = os.path.join(folder, "master.csv")

    hourly = None
    rain = None
    master = None

    if os.path.exists(hourly_file):
        hourly = pd.read_csv(hourly_file)

    if os.path.exists(rain_file):
        rain = pd.read_csv(rain_file)

    if os.path.exists(master_file):
        master = pd.read_csv(master_file)

    return hourly, rain, master


import pickle


def _read_csv_if_exists(path):
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data
def get_prediction_data(folder=str(DATA_DIR)):
    return {
        "feat_imp": _read_csv_if_exists(os.path.join(folder, "feature_importance.csv")),
        "model_sum": _read_csv_if_exists(os.path.join(folder, "model_summary.csv")),
        "baseline_cmp": _read_csv_if_exists(os.path.join(folder, "baseline_comparison.csv")),
        "split_sum": _read_csv_if_exists(os.path.join(folder, "split_summary.csv")),
        "spatial_metrics": _read_csv_if_exists(os.path.join(folder, "spatial_metrics.csv")),
        "spatial_oof": _read_csv_if_exists(os.path.join(folder, "spatial_oof.csv")),
        "err_hour": _read_csv_if_exists(os.path.join(folder, "error_by_hour.csv")),
        "err_cam": _read_csv_if_exists(os.path.join(folder, "error_by_camera.csv")),
    }


@st.cache_resource
def get_trained_models(folder=str(DATA_DIR)):
    candidates = [
        os.path.join(folder, "models.pkl"),
        str(DATA_DIR / "models.pkl"),
    ]
    for p in candidates:
        if os.path.exists(p):
            with open(p, "rb") as f:
                return pickle.load(f)
    return None
