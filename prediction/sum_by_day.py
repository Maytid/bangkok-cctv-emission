import pandas as pd

NO_NIGHT = True

df: pd.DataFrame = pd.read_csv(
    "../YOLO/data_prep/data/test_counts.csv", dtype={"camera_id": str}
)
df = df[df["hour"] != 21]
if NO_NIGHT:
    df = df[df["hour"] < 18]

df = (
    df.groupby(["camera_id", "date"], as_index=False)
    .agg(
        car=("car", "sum"),
        motorcycle=("motorcycle", "sum"),
        bus=("bus", "sum"),
        truck=("truck", "sum"),
        total_vehicles=("total_detections", "sum"),
        avg_vehicles=("total_detections", "mean"),
        mean_conf=("mean_conf", "mean"),
    )
    .sort_values(["camera_id", "date"])
)

df["mean_conf"] = df["mean_conf"].fillna(0).round(4)
df["avg_vehicles"] = df["avg_vehicles"].round(1)

df2: pd.DataFrame = pd.read_csv(
    "../YOLO/data_prep/data/filtered_scrape_data.csv", dtype={"camera_id": str}
)
df2 = df2[df2["hour"] != 21]
if NO_NIGHT:
    df2 = df2[df2["hour"] < 18]
df2 = (
    df2.groupby(["camera_id", "date"], as_index=False)
    .agg(
        rain_mm_sum=("rain_mm", "sum"),
        wind_speed_mean=("wind_speed_kmh", "mean"),
        pm2_5_mean=("pm2_5", "mean"),
        no2_mean=("no2", "mean"),
        co_mean=("co", "mean"),
        elevation_m=("elevation_m", "first"),
        location_detail=("location_detail", "first"),
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
    )
    .sort_values(["camera_id", "date"])
    .round(4)
)

merged_df = pd.merge(df, df2, on=["camera_id", "date"], how="left")
merged_df = merged_df.drop(columns=["car", "motorcycle", "bus", "truck"])
dt = pd.to_datetime(merged_df["date"])

merged_df["is_weekday"] = dt.dt.day_of_week < 5

previous_day = ["pm2_5_mean", "no2_mean", "co_mean"]

for col in previous_day:
    prev_col = f"{col}_previous"
    merged_df[prev_col] = merged_df.groupby("camera_id")[col].shift(1)

    fill_mask = (merged_df["date"] == "2026-08-25") & merged_df[prev_col].isna()
    merged_df.loc[fill_mask, prev_col] = merged_df.loc[fill_mask, col]

print(merged_df)

if NO_NIGHT:
    merged_df.to_csv(
        "../YOLO/data_prep/data/[no_nights]master_grouped_daily.csv", index=False
    )
else:
    merged_df.to_csv(
        "../YOLO/data_prep/data/[full]master_grouped_daily.csv", index=False
    )
