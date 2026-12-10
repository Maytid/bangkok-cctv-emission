import pickle

import numpy as np
import pandas as pd
import training
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("../YOLO/data_prep/data/master.csv")
# night time data cannot be trusted
df = df[df["is_night"] == False].reset_index(drop=True)

X = df[training.FEATURES]

# Split once so every target is evaluated on the same rows
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, groups=df["date"]))
X_train, X_test = X.loc[train_idx], X.loc[test_idx]

for col in training.TARGETS:
    df[f"LOGGED_{col}"] = np.log(df[col])

TARGETS = [f"LOGGED_{target}" for target in training.TARGETS]

scorer = make_scorer(training.unlog_mae_scorer, greater_is_better=False)

with open("models.pkl", "rb") as f:
    optuna_tuned_models = pickle.load(f)


for target in TARGETS:
    y = df[target]

    y_train, y_test = y.loc[train_idx], y.loc[test_idx]

    model = HistGradientBoostingRegressor(**optuna_tuned_models[target].get_params())
    print(model)
    model.fit(X_train, y_train)

    mae = -scorer(model, X_test, y_test)  # scorer is negated, so flip back
    print(f"=== {target} ===")
    print(f"MAE (original units): {mae:.4f}")

    perm = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=42,
        n_jobs=-1,
        scoring=scorer,
    )

    importances = (
        pd.DataFrame(
            {
                "feature": X.columns,
                "perm_importance": perm.importances_mean,  # increase in MAE when shuffled
                "perm_std": perm.importances_std,
            }
        )
        .sort_values("perm_importance", ascending=False)
        .reset_index(drop=True)
    )
    importances.index += 1
    importances.index.name = "rank"

    print(importances.to_string(float_format=lambda v: f"{v:.4f}"))
