import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv(r"data_prep\data\master.csv")
df["date"] = pd.to_datetime(df["date"])
df["day_of_week"] = df["date"].dt.day_name()
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

sns.set_theme(style="whitegrid")

heatmap_data = df.pivot_table(
    index="hour", 
    columns="day_of_week", 
    values="total_vehicles", 
    aggfunc="mean"
)[day_order]

plt.figure(figsize=(10, 6))
sns.heatmap(heatmap_data, cmap="YlOrRd", annot=False, cbar_kws={"label": "Avg Vehicles / Hour"})
plt.title("Average Vehicle Volume by Hour and Day of Week")
plt.ylabel("Hour of Day")
plt.xlabel("")
plt.tight_layout()
plt.savefig(r"data_sci\analysis\1a_temporal_heatmap.png", dpi=300)
plt.show()

cam_profiles = df.pivot_table(index="camera_id", columns="hour", values="total_vehicles", aggfunc="mean").fillna(0)
cam_profiles_norm = cam_profiles.div(cam_profiles.sum(axis=1), axis=0)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cam_profiles_norm["cluster"] = kmeans.fit_predict(cam_profiles_norm)

plt.figure(figsize=(10, 5))
for cluster_id in range(3):
    cluster_mean = cam_profiles_norm[cam_profiles_norm["cluster"] == cluster_id].drop(columns="cluster").mean()
    plt.plot(cluster_mean.index, cluster_mean.values, marker="o", label=f"Cluster {cluster_id} (n={(cam_profiles_norm['cluster']==cluster_id).sum()})")

plt.title("Normalized Hourly Traffic Profiles by Camera Cluster")
plt.xlabel("Hour of Day")
plt.ylabel("Share of Daily Traffic")
plt.xticks(range(6, 21))
plt.legend()
plt.tight_layout()
plt.savefig(r"data_sci\analysis\1b_camera_clusters.png", dpi=300)
plt.show()

df["condition"] = np.select(
    [
        (df["is_night"] == 0) & (df["is_raining"] == 0),
        (df["is_night"] == 0) & (df["is_raining"] == 1),
        (df["is_night"] == 1) & (df["is_raining"] == 0),
        (df["is_night"] == 1) & (df["is_raining"] == 1),
    ],
    ["Day - Clear", "Day - Rain", "Night - Clear", "Night - Rain"],
    default="Other"
)

conf_summary = df.groupby("condition")["mean_conf"].agg(["count", "mean", "std"]).reset_index()
print("\n--- Detection Confidence by Environmental Condition ---")
print(conf_summary)

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="condition", y="mean_conf", order=["Day - Clear", "Day - Rain", "Night - Clear", "Night - Rain"], palette="Set2")
plt.title("Object Detection Confidence (mean_conf) Across Lighting & Weather")
plt.ylabel("Mean Detection Confidence")
plt.xlabel("")
plt.tight_layout()
plt.savefig(r"data_sci\analysis\1c_confidence_degradation.png", dpi=300)
plt.show()