import pandas as pd

df = pd.read_csv(r"data_prep\data\test_counts_grouped.csv", dtype={"camera_id": str})
df2 = pd.read_csv(r"data_prep\data\filtered_scrape_data.csv", dtype={"camera_id": str})

merged_df = pd.merge(
    df,
    df2,
    on=["camera_id", "date", "hour"],
    how="left"
)
merged_df = merged_df[merged_df["hour"] != 21]
merged_df = merged_df.drop(columns=['car','motorcycle','bus','truck'])
dt = pd.to_datetime(merged_df["date"])

merged_df["is_weekday"] = dt.dt.dayofweek < 5
merged_df["is_raining"] = merged_df["rain_mm"] >= 0.5
merged_df["is_night"] = merged_df["hour"] >= 18
merged_df["is_rush_hour"] = merged_df["hour"].isin([7, 8, 9, 16, 17, 18, 19])

merged_df.to_csv(r"data_prep\data\master.csv", index=False)