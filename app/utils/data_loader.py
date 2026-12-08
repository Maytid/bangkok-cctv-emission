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