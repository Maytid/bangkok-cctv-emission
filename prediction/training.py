import pickle

import numpy as np
import optuna
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_score

FEATURES = [
    "avg_vehicles",
    "rain_mm",
    "mean_conf",
    "wind_speed_kmh",
    "elevation_m",
    "latitude",
    "longitude",
    "hour",
    "is_rush_hour",
]

TARGETS = ["pm2_5", "no2", "co"]


def get_data() -> pd.DataFrame:
    df: pd.DataFrame = pd.read_csv("../YOLO/data_prep/data/master.csv")

    # night time data cannot be trusted
    df = df[df["is_night"] == False].reset_index(drop=True)

    return df


df = get_data()

X = df[FEATURES]
cv_strategy = GroupKFold(n_splits=5)


def make_model(**params):
    return TransformedTargetRegressor(
        regressor=HistGradientBoostingRegressor(
            random_state=42, early_stopping=True, **params
        ),
        func=np.log,
        inverse_func=np.exp,
    )


def baselines():
    for name in TARGETS:
        y = df[name]
        dummy = DummyRegressor(strategy="median")
        mae = -cross_val_score(
            dummy,
            X,
            y,
            cv=cv_strategy,
            groups=df["date"],
            scoring="neg_mean_absolute_error",
        ).mean()
        print(f"{name:6s} dummy MAE: {mae:.3f} | mean(y): {y.mean():.3f}")


def suggest_params(trial: optuna.Trial) -> dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.1, log=True),
        "max_iter": trial.suggest_int("max_iter", 100, 500),
        "max_leaf_nodes": trial.suggest_categorical(
            "max_leaf_nodes", [15, 31, 63, 127]
        ),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
    }


# study.optimize's first parameter only takes in functions with signature asd(trial), so we have to pass 'y' in using this wrapper
def make_objective(y: pd.Series):
    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        model = make_model(**params)
        scores = cross_val_score(
            model,
            X,
            y,
            cv=cv_strategy,
            groups=df["date"],
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        return -scores.mean()  # MAE (lower is better)

    return objective


def main():
    baselines()
    return

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    models = {}  # to store multiple models

    # tune + fit a model for each target
    for target in TARGETS:
        y = df[target]

        study = optuna.create_study(
            direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
        )
        study.optimize(
            make_objective(y), n_trials=150, show_progress_bar=True, n_jobs=-1
        )

        print(
            f"{target.upper():5s} -> CV MAE: {study.best_value:.3f} | {study.best_params}\n"
        )

        # refit the best params on the full dataset (mirrors GridSearchCV refit=True)
        best_model = make_model(**study.best_params)
        best_model.fit(X, y)
        models[target] = best_model

    # save all 3 final models into one pickle file
    with open("models.pkl", "wb") as f:
        pickle.dump(models, f)


if __name__ == "__main__":
    main()
