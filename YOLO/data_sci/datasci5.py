import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_absolute_error

# Configure paths
DATA_PATH = r"data_prep\data\master.csv"
OUT_DIR = r"data_sci\analysis"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------
# ANALYSIS A: Explainable Random Forest (Grouped by Camera)
# ---------------------------------------------------------
# Using GroupKFold on camera_id tests spatial generalization to unseen cameras
features = [
    "total_vehicles", "avg_vehicles", "hour", "is_weekday", 
    "is_rush_hour", "is_night", "rain_mm", "wind_speed_kmh", 
    "elevation_m", "latitude", "longitude"
]
target = "no2"  # Swap to "pm2_5" to generate a second chart

model_df = df.dropna(subset=features + [target, "camera_id"]).copy()
X = model_df[features]
y = model_df[target]
groups = model_df["camera_id"]

gkf = GroupKFold(n_splits=5)
train_idx, test_idx = next(gkf.split(X, y, groups))

rf = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X.iloc[train_idx], y.iloc[train_idx])

preds = rf.predict(X.iloc[test_idx])
print(f"\n--- Spatial Holdout Performance ({target.upper()}) ---")
print(f"R² Score: {r2_score(y.iloc[test_idx], preds):.3f} | MAE: {mean_absolute_error(y.iloc[test_idx], preds):.2f}")

# Permutation importance on unseen cameras
perm = permutation_importance(rf, X.iloc[test_idx], y.iloc[test_idx], n_repeats=10, random_state=42, n_jobs=-1)
imp_df = pd.DataFrame({
    "feature": features,
    "importance": perm.importances_mean,
    "std": perm.importances_std
}).sort_values("importance", ascending=False)

plt.figure(figsize=(9, 5))
sns.barplot(data=imp_df, x="importance", y="feature", palette="mako")
plt.title(f"Permutation Feature Importance for Predicting {target.upper()} (Unseen Cameras)")
plt.xlabel("Drop in R² Score When Feature is Shuffled")
plt.ylabel("")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"4a_feature_importance_{target}.png"), dpi=300)
plt.show()

# ---------------------------------------------------------
# ANALYSIS B: PCA Urban Operating Regimes
# ---------------------------------------------------------
pca_cols = ["total_vehicles", "mean_conf", "rain_mm", "wind_speed_kmh", "pm2_5", "no2", "co"]
pca_df = df.dropna(subset=pca_cols).copy()

# Sample up to 5,000 rows for crisp scatter plotting
if len(pca_df) > 5000:
    pca_df = pca_df.sample(5000, random_state=42)

X_scaled = StandardScaler().fit_transform(pca_df[pca_cols])
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)

pca_df["PC1"] = coords[:, 0]
pca_df["PC2"] = coords[:, 1]
pca_df["regime"] = np.select(
    [
        (pca_df["is_raining"] == 1),
        (pca_df["is_rush_hour"] == 1),
        (pca_df["is_night"] == 1)
    ],
    ["Rainy Conditions", "Dry Rush Hour", "Dry Night"],
    default="Dry Off-Peak Day"
)

plt.figure(figsize=(9, 6))
sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="regime", alpha=0.6, s=25, palette="Set1")
plt.title(f"PCA of Urban Traffic-Weather-Pollution States (Explained Var: {pca.explained_variance_ratio_.sum()*100:.1f}%)")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
plt.legend(title="Urban Regime")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "4b_pca_urban_regimes.png"), dpi=300)
plt.show()

# Print PCA loadings so you can explain what PC1 and PC2 physically represent
loadings = pd.DataFrame(pca.components_.T, columns=["PC1", "PC2"], index=pca_cols)
print("\n--- PCA Component Loadings ---")
print(loadings.round(3))

# ---------------------------------------------------------
# ANALYSIS C: Isolation Forest Anomaly Detection
# ---------------------------------------------------------
anom_cols = ["total_vehicles", "mean_conf", "rain_mm", "wind_speed_kmh", "pm2_5", "no2", "co"]
anom_df = df.dropna(subset=anom_cols).copy()

iso = IsolationForest(contamination=0.01, random_state=42, n_jobs=-1)
anom_df["anomaly_flag"] = iso.fit_predict(StandardScaler().fit_transform(anom_df[anom_cols]))
anom_df["anomaly_score"] = iso.decision_function(StandardScaler().fit_transform(anom_df[anom_cols]))

outliers = anom_df[anom_df["anomaly_flag"] == -1].sort_values("anomaly_score")
outliers[[
    "camera_id", "location_detail", "date", "hour", "total_vehicles", 
    "mean_conf", "rain_mm", "wind_speed_kmh", "pm2_5", "no2", "anomaly_score"
]].head(25).to_csv(os.path.join(OUT_DIR, "4c_top_anomalies.csv"), index=False)

print(f"\nFlagged {len(outliers)} anomalies (top 1%). Top 25 saved to 4c_top_anomalies.csv.")