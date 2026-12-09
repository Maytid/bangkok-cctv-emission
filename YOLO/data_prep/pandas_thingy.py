import pandas as pd
import numpy as np

df = pd.read_csv(r"data_prep\data\test_counts.csv", dtype={"camera_id": str})

df2 = (
    df.groupby(["camera_id", "date", "hour"], as_index=False)
    .agg(
        car=("car", "sum"),
        motorcycle=("motorcycle", "sum"),
        bus=("bus", "sum"),
        truck=("truck", "sum"),
        total_vehicles=("total_detections", "sum"),
        avg_vehicles=("total_detections", "mean"),
        mean_conf=("mean_conf", "mean")
    )
)
df2["mean_conf"] = pd.to_numeric(df2["mean_conf"], errors="coerce").fillna(0)
df2["mean_conf"] = round(df2["mean_conf"], 4)
df2["avg_vehicles"] = round(df2["avg_vehicles"], 1)

df2.to_csv(r"data_prep\data\test_counts_grouped.csv", index=False)