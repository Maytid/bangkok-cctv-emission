import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import GridSearchCV, GroupKFold

df = pd.read_csv("../archive/master.csv")
dates = pd.to_datetime(df["date"])

df["is_weekend"] = (dates.dt.day_of_week >= 5).astype(int)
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

TARGETS = ["pm2_5", "no2", "co"]

for col in TARGETS:
    df[f"LOGGED_{col}"] = np.log(df[col])

X = df[FEATURES]
cv_strategy = GroupKFold(n_splits=5)

param_grid = {
    "learning_rate": [0.03, 0.05, 0.1],
    "max_iter": [200, 350],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [15, 30],
}


def neg_unlog_mae_scorer(y_true, y_pred):
    """TARGETS are logged so we use exp to get back the original MAE it used to be without log"""
    true = np.exp(y_true)
    pred = np.exp(y_pred)
    return mean_absolute_error(pred, true)


models = {}  # to store multiple models

# tune + fit a model for each target
for target in [f"LOGGED_{name}" for name in TARGETS]:
    y = df[target]

    grid_search = GridSearchCV(
        estimator=HistGradientBoostingRegressor(random_state=42),
        param_grid=param_grid,
        cv=cv_strategy,
        scoring=make_scorer(neg_unlog_mae_scorer, greater_is_better=False),
        n_jobs=-1,
    )

    grid_search.fit(X, y, groups=df["camera_id"])

    print(
        f"{target.upper():5s} -> unlog_MAE: {-grid_search.best_score_:.3f} |"
        f" {grid_search.best_params_}"
    )
    models[target] = grid_search.best_estimator_

# # save all 3 final models into one pickle file
# with open("models.pkl", "wb") as f:
#     pickle.dump(models, f)
