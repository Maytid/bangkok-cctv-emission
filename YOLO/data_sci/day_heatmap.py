import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

df = pd.read_csv(r"data_prep\data\master_grouped_date.csv", dtype={"camera_id": str})

cloumns = [
    "avg_vehicles_sum",
    "wind_speed_mean",
    "rain_mm_sum",
    "is_weekday",
    "pm2_5_sum",
    "no2_sum",
    "co_sum",
    "elevation_m","latitude","longitude"
]

cam_id = "11"
cam_df = df
#cam_df = cam_df[cam_df['camera_id'] == cam_id]
for col in cam_df.select_dtypes(include="bool").columns:
    cam_df[col] = cam_df[col].astype(int)
pearson = cam_df[cloumns].corr(method="pearson").round(3)
spearman = cam_df[cloumns].corr(method="spearman").round(3)
fig, axes = plt.subplots(1, 2, figsize=(20, 8))

sns.heatmap(
    pearson,
    ax=axes[0],
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
)
axes[0].set_title("Pearson Correlation")
axes[0].tick_params(axis="x")

sns.heatmap(
    spearman,
    ax=axes[1],
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
)
axes[1].set_title("Spearman Correlation")
axes[1].tick_params(axis="x")

plt.suptitle(f"Traffic, Weather & Pollutions")
plt.tight_layout()
plt.savefig(r"data_sci\analysis\day_correlation.png", dpi=300, bbox_inches="tight")
plt.show()