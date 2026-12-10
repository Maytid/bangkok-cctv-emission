import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configure paths
DATA_PATH = r"data_prep\data\master.csv"
OUT_DIR = r"data_sci\analysis"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------
# 1. Aggregate Camera-Level Spatial Summary
# ---------------------------------------------------------
cam_summary = df.groupby(["camera_id", "location_detail", "latitude", "longitude", "elevation_m"]).agg(
    mean_vehicles=("total_vehicles", "mean"),
    rush_vehicles=("total_vehicles", lambda s: s[df.loc[s.index, "is_rush_hour"] == 1].mean()),
    mean_pm25=("pm2_5", "mean"),
    mean_no2=("no2", "mean"),
    mean_co=("co", "mean"),
    mean_wind=("wind_speed_kmh", "mean"),
    mean_conf=("mean_conf", "mean")
).reset_index()

# Pollution-per-100-vehicles ratio (identifies idle/canyon hotspots)
cam_summary["no2_per_100_veh"] = (cam_summary["mean_no2"] / cam_summary["mean_vehicles"].replace(0, np.nan)) * 100
cam_summary.to_csv(os.path.join(OUT_DIR, "3_camera_spatial_summary.csv"), index=False)

# ---------------------------------------------------------
# ANALYSIS A: Elevation & Stagnant-Air Pollution Trapping
# ---------------------------------------------------------
median_wind = df["wind_speed_kmh"].median()
stagnant = df[df["wind_speed_kmh"] <= median_wind].groupby(["camera_id", "elevation_m"])["no2"].mean().reset_index()
windy = df[df["wind_speed_kmh"] > median_wind].groupby(["camera_id", "elevation_m"])["no2"].mean().reset_index()

r_stag, p_stag = stats.spearmanr(stagnant["elevation_m"], stagnant["no2"])
r_wind, p_wind = stats.spearmanr(windy["elevation_m"], windy["no2"])

plt.figure(figsize=(9, 5))
sns.regplot(data=stagnant, x="elevation_m", y="no2", label=f"Low Wind (ρ={r_stag:.2f}, p={p_stag:.3f})", scatter_kws={"s": 60})
sns.regplot(data=windy, x="elevation_m", y="no2", label=f"High Wind (ρ={r_wind:.2f}, p={p_wind:.3f})", scatter_kws={"s": 60})

plt.title("Elevation vs. Mean NO2 Under Stagnant vs. Windy Conditions")
plt.xlabel("Camera Elevation (m)")
plt.ylabel("Mean NO2 Concentration")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "3a_elevation_trapping.png"), dpi=300)
plt.show()

# ---------------------------------------------------------
# ANALYSIS B: Geospatial Hotspot Map (Traffic Volume vs. NO2)
# ---------------------------------------------------------
plt.figure(figsize=(10, 8))
scatter = plt.scatter(
    cam_summary["longitude"],
    cam_summary["latitude"],
    s=cam_summary["mean_vehicles"] * 1.5,  # Adjust multiplier if bubbles look too large/small
    c=cam_summary["mean_no2"],
    cmap="YlOrRd",
    alpha=0.85,
    edgecolors="black",
    linewidth=1
)

for _, row in cam_summary.iterrows():
    plt.annotate(
        f"{row['camera_id']} ({int(row['elevation_m'])}m)",
        (row["longitude"], row["latitude"]),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8,
        alpha=0.85
    )

cbar = plt.colorbar(scatter)
cbar.set_label("Mean NO2 Concentration")
plt.title("Spatial Distribution of Traffic Volume (Size) & NO2 Pollution (Color)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "3b_spatial_hotspots.png"), dpi=300)
plt.show()

# ---------------------------------------------------------
# ANALYSIS C: Top Bottleneck / Street-Canyon Hotspots
# ---------------------------------------------------------
top_hotspots = cam_summary.sort_values("no2_per_100_veh", ascending=False).head(10)

plt.figure(figsize=(10, 5))
sns.barplot(
    data=top_hotspots,
    x="no2_per_100_veh",
    y="location_detail",
    hue="elevation_m",
    palette="viridis",
    dodge=False
)
plt.title("Top 10 Locations by Pollution Intensity (NO2 per 100 Vehicles)")
plt.xlabel("Mean NO2 per 100 Vehicles")
plt.ylabel("Location Detail")
plt.legend(title="Elevation (m)", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "3c_canyon_bottlenecks.png"), dpi=300)
plt.show()