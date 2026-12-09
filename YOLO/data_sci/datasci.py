import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

df = pd.read_csv(r"data_prep\data\master.csv", dtype={"camera_id": str})

columns = [
    "total_vehicles",
    "avg_vehicles",
    "rain_mm",
    "wind_speed_kmh",
    "pm2_5",
    "no2",
    "co",
]

merged_df = (
    df.groupby("hour")[columns]
    .agg(["mean", "median"])
    .round(2)
    .pipe(lambda d: d.set_axis([f"{col}_{stat}" for col, stat in d.columns], axis=1).reset_index())
)
merged_df.to_csv(r"data_sci\analysis\hourly_report.csv", index=False)

rain_split = (
    df.assign(raining=df["rain_mm"] >= 0.5)
    .groupby("raining")[["avg_vehicles", "wind_speed_kmh", "pm2_5", "no2", "co"]]
    .agg(["mean", "median"])
    .round(2)
    .pipe(lambda d: d.set_axis([f"{c}_{s}" for c, s in d.columns], axis=1).reset_index())
)
rain_split.to_csv(r"data_sci\analysis\rain_report.csv", index=False)