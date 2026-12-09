import pandas as pd

df = pd.read_csv(r"data_prep\data\master.csv", dtype={"camera_id": str})

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

num_cols = [
    "total_vehicles",
    "avg_vehicles",
    "mean_conf",
    "rain_mm",
    "wind_speed_kmh",
    "pm2_5",
    "no2",
    "co",
]
present_num_cols = [c for c in num_cols if c in df.columns]
print("\nSummary stats:\n", df[present_num_cols].describe().T[["min", "mean", "50%", "max"]])
peak_cols = [
    "total_vehicles",
    "avg_vehicles",
    "rain_mm",
    "wind_speed_kmh",
    "pm2_5",
    "no2",
    "co",
]
present_cols = [c for c in peak_cols if c in df.columns]

for col in present_cols:
    idx = df[col].idxmax()
    row = df.loc[idx]
    print()
    print(f"Max {col}: {row[col]}")
    print(row.to_dict())