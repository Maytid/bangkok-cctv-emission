import pickle
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold

df = pd.read_csv("master_stress_test.csv")
dates = pd.to_datetime(df["date"])

df["is_weekend"] = (dates.dt.dayofweek >= 5).astype(int)
df["is_rush_hour"] = df["hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)
df["is_night"] = (df["hour"] >= 18).astype(int)

FEATURES = [
    "avg_vehicles",
    "rain_mm",
    "wind_speed_kmh",
    "elevation_m",
    "latitude",
    "longitude",
    "hour",
    "is_weekend",
    "is_rush_hour",
    "is_night",
]

X = df[FEATURES]
cv_strategy = GroupKFold(n_splits=5)

param_grid = {
    "learning_rate": [0.03, 0.05, 0.1],
    "max_iter": [200, 350],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [15, 30],
}

models = {} #to store multiple models

#tune + fit a model for each target
for target in ["no2", "co", "pm2_5"]:
  y = df[target]

  grid_search = GridSearchCV(
      estimator=HistGradientBoostingRegressor(random_state=42),
      param_grid=param_grid,
      cv=cv_strategy,
      scoring="neg_mean_squared_error",
      n_jobs=-1,
  )

  grid_search.fit(X, y, groups=df["camera_id"])

  print(
      f"{target.upper():5s} -> negMSE: {grid_search.best_score_:.3f} |"
      f" {grid_search.best_params_}"
  )
  models[target] = grid_search.best_estimator_

#save all 3 final models into one pickle file
with open("models.pkl", "wb") as f:
  pickle.dump(models, f)