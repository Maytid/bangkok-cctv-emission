import pandas as pd

df = pd.read_csv(r"data_prep\data\test_counts.csv", dtype={"camera_id": str})
df = df[df["hour"] != 21]
df2 = (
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

df2["mean_conf"] = df2["mean_conf"].fillna(0).round(4)
df2["avg_vehicles"] = df2["avg_vehicles"].round(1)

df3 = pd.read_csv(r"data_prep\data\filtered_scrape_data.csv", dtype={"camera_id": str})
df3 = df3[df3["hour"] != 21]
df4 = (
    df3.groupby(["camera_id", "date"], as_index=False)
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
    .round(2)
)

merged_df = pd.merge(
    df2,
    df4,
    on=["camera_id", "date"],
    how="left"
)
merged_df = merged_df.drop(columns=['car','motorcycle','bus','truck'])
dt = pd.to_datetime(merged_df["date"])

merged_df["is_weekday"] = dt.dt.dayofweek < 5

previous_day = ["pm2_5_mean", "no2_mean", "co_mean"]
for col in previous_day:
    merged_df[f"{col}_previous"] = merged_df.groupby("camera_id")[col].shift(1)

merged_df.to_csv(r"data_prep\data\master_grouped_daily.csv", index=False)