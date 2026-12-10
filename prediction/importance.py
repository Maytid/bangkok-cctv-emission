import pickle

import pandas as pd
import training
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

df = training.get_data()

X = df[training.FEATURES]

# Split once so every target is evaluated on the same rows
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, groups=df["date"]))
X_train, X_test = X.loc[train_idx], X.loc[test_idx]

with open("models.pkl", "rb") as f:
    optuna_tuned_models = pickle.load(f)

for target in training.TARGETS:
    y = df[target]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]

    model = clone(optuna_tuned_models[target])
    print(model)
    model.fit(X_train, y_train)

    mae = mean_absolute_error(y_test, model.predict(X_test))
    print(f"=== {target} ===")
    print(f"MAE (original units): {mae:.4f}")

    perm = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=42,
        n_jobs=-1,
        scoring="neg_mean_absolute_error",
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
