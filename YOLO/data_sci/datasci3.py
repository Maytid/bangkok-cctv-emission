import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

df = pd.read_csv(r"data_prep\data\master.csv")
df["date"] = pd.to_datetime(df["date"])

sns.set_theme(style="whitegrid")

pollutants = ["pm2_5", "no2", "co"]
lags = range(0, 7)
lag_results = {p: [] for p in pollutants}

for lag in lags:
    for p in pollutants:
        # Shift pollutant backward by `lag` rows within each camera to align t_traffic with t+lag_pollution
        shifted_p = df.groupby("camera_id")[p].shift(-lag)
        valid = df[["total_vehicles"]].assign(pollutant=shifted_p).dropna()
        corr, _ = stats.spearmanr(valid["total_vehicles"], valid["pollutant"])
        lag_results[p].append(corr)

plt.figure(figsize=(9, 5))
for p in pollutants:
    plt.plot(lags, lag_results[p], marker="o", linewidth=2, label=p.upper())

plt.title("Spearman Correlation: Traffic Volume vs. Future Air Pollution (0–6h Lag)")
plt.xlabel("Pollution Lag After Traffic Observation (Hours)")
plt.ylabel("Spearman Correlation (ρ)")
plt.xticks(lags)
plt.legend()
plt.tight_layout()
plt.savefig(r"data_sci\analysis\2a_pollution_lag.png", dpi=300)
plt.show()

# Bin wind speed into Low, Moderate, High tertiles
df["wind_regime"] = pd.qcut(df["wind_speed_kmh"], q=3, labels=["Low Wind", "Moderate Wind", "High Wind"])
df["traffic_regime"] = pd.qcut(df["total_vehicles"], q=3, labels=["Low Traffic", "Medium Traffic", "High Traffic"])

plt.figure(figsize=(9, 5))
sns.barplot(
    data=df,
    x="traffic_regime",
    y="no2",
    hue="wind_regime",
    errorbar=("ci", 95),
    palette="Blues"
)
plt.title("NO2 Concentration by Traffic Volume and Wind Dispersion Regime")
plt.xlabel("Traffic Volume Regime")
plt.ylabel("Mean NO2 Concentration")
plt.legend(title="Wind Speed")
plt.tight_layout()
plt.savefig(r"data_sci\analysis\2b_wind_dispersion.png", dpi=300)
plt.show()

# Compare Rain vs. Clear matched by (is_weekday, hour) to avoid time-of-day bias
matched = df.groupby(["is_weekday", "hour", "is_raining"])["total_vehicles"].mean().unstack()
matched.columns = ["Clear", "Raining"]
matched["pct_change"] = ((matched["Raining"] - matched["Clear"]) / matched["Clear"]) * 100
matched = matched.dropna()

print("\n--- Controlled Rain Impact on Traffic (% Change vs. Clear at Same Hour) ---")
print(matched.groupby("is_weekday")[["Clear", "Raining", "pct_change"]].mean())

# Statistical significance test (Mann-Whitney U during Rush Hour)
rush_clear = df[(df["is_rush_hour"] == 1) & (df["is_raining"] == 0)]["total_vehicles"]
rush_rain = df[(df["is_rush_hour"] == 1) & (df["is_raining"] == 1)]["total_vehicles"]
u_stat, p_val = stats.mannwhitneyu(rush_clear, rush_rain, alternative="two-sided")
print(f"\nRush Hour Rain vs. Clear Mann-Whitney U p-value: {p_val:.4e}")