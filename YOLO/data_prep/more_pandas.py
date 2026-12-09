import pandas as pd

df = pd.read_csv(r"data_prep\data\scrape_data.csv")
yolo_df = pd.read_csv(r"data_prep\data\test_counts_grouped.csv")
ts = pd.to_datetime(df["hour_ts"])
df["date"] = ts.dt.strftime("%Y-%m-%d")
df["hour"] = ts.dt.hour

df2 = df[df["hour"].between(6, 20)].copy()
df2 = df2[["camera_id","date","hour","rain_mm","wind_speed_kmh","pm2_5","no2","co","elevation_m","location_detail","latitude","longitude"]]
df2.to_csv(r"data_prep\data\filtered_scrape_data.csv", index=False)