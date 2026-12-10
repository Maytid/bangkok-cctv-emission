import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

import training

# Output directory: change to Path("data") if running from the dashboard root
OUT_DIR = Path("data") if Path("data").exists() else Path(".")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_LABELS = {
    "pm2_5": "PM2.5",
    "no2": "NO2",
    "co": "CO",
}


def compute_oof_predictions(df, X, models, group_col):
    """Generates out-of-fold predictions using 5-fold GroupKFold on `group_col`."""
    gkf = GroupKFold(n_splits=5)
    groups = df[group_col]
    oof_records = []

    for target in training.TARGETS:
        y = df[target].values
        oof_pred = np.zeros(len(df), dtype=float)

        for train_idx, val_idx in gkf.split(X, y, groups=groups):
            est = clone(models[target])
            est.fit(X.iloc[train_idx], y[train_idx])
            oof_pred[val_idx] = est.predict(X.iloc[val_idx])

        part = df[["camera_id", "location_detail", "date", "hour", "is_rush_hour"]].copy()
        part["pollutant"] = TARGET_LABELS[target]
        part["target_col"] = target
        part["y_true"] = y
        part["y_pred"] = oof_pred
        part["residual"] = part["y_pred"] - part["y_true"]
        part["abs_error"] = np.abs(part["residual"])
        oof_records.append(part)

    return pd.concat(oof_records, ignore_index=True)


def main():
    df = training.get_data()
    X = df[training.FEATURES]

    with open("models.pkl", "rb") as f:
        models = pickle.load(f)

    # 1. Split & dataset metadata (Section 1)
    split_rows = [
        {
            "n_rows": len(df),
            "n_cameras": int(df["camera_id"].nunique()),
            "n_dates": int(df["date"].nunique()),
            "hour_min": int(df["hour"].min()),
            "hour_max": int(df["hour"].max()),
            "night_excluded": True,
            "n_features": len(training.FEATURES),
            "features": ", ".join(training.FEATURES),
            "temporal_cv": "5-fold GroupKFold (grouped by date)",
            "spatial_cv": "5-fold GroupKFold (grouped by camera_id)",
            "importance_split": "80/20 GroupShuffleSplit (grouped by date, seed=42)",
            "target_transform": "log / exp (TransformedTargetRegressor)",
        }
    ]
    pd.DataFrame(split_rows).to_csv(OUT_DIR / "split_summary.csv", index=False)

    # 2. Spatial generalization: 5-fold GroupKFold by camera_id (Section 2)
    spatial_oof = compute_oof_predictions(df, X, models, group_col="camera_id")
    spatial_oof.to_csv(OUT_DIR / "spatial_oof.csv", index=False)

    gkf_cam = GroupKFold(n_splits=5)
    spatial_metric_rows = []
    for target in training.TARGETS:
        pol = TARGET_LABELS[target]
        sub = spatial_oof[spatial_oof["target_col"] == target]
        y_true = sub["y_true"].values
        y_pred = sub["y_pred"].values

        # Dummy median baseline under the same spatial GroupKFold
        dummy_pred = np.zeros(len(df), dtype=float)
        for tr, va in gkf_cam.split(X, df[target].values, groups=df["camera_id"]):
            dmy = DummyRegressor(strategy="median")
            dmy.fit(X.iloc[tr], df[target].values[tr])
            dummy_pred[va] = dmy.predict(X.iloc[va])

        spatial_metric_rows.append(
            {
                "pollutant": pol,
                "target_col": target,
                "spatial_r2": round(float(r2_score(y_true, y_pred)), 4),
                "spatial_mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
                "spatial_rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
                "spatial_dummy_mae": round(float(mean_absolute_error(df[target].values, dummy_pred)), 4),
                "n_cameras": int(df["camera_id"].nunique()),
                "n_samples": len(sub),
            }
        )
    pd.DataFrame(spatial_metric_rows).to_csv(OUT_DIR / "spatial_metrics.csv", index=False)

    # 3. Temporal out-of-fold error analysis: 5-fold GroupKFold by date (Section 5)
    temporal_oof = compute_oof_predictions(df, X, models, group_col="date")

    err_hour = (
        temporal_oof.groupby(["pollutant", "hour"], as_index=False)
        .agg(
            mae=("abs_error", "mean"),
            rmse=("residual", lambda s: float(np.sqrt(np.mean(np.square(s))))),
            mean_bias=("residual", "mean"),
            mean_actual=("y_true", "mean"),
            n_samples=("abs_error", "count"),
        )
        .sort_values(["pollutant", "hour"])
    )
    err_hour.to_csv(OUT_DIR / "error_by_hour.csv", index=False)

    err_cam = (
        temporal_oof.groupby(["pollutant", "camera_id", "location_detail"], as_index=False)
        .agg(
            mae=("abs_error", "mean"),
            rmse=("residual", lambda s: float(np.sqrt(np.mean(np.square(s))))),
            mean_bias=("residual", "mean"),
            mean_actual=("y_true", "mean"),
            n_samples=("abs_error", "count"),
        )
        .sort_values(["pollutant", "mae"], ascending=[True, False])
    )
    err_cam.to_csv(OUT_DIR / "error_by_camera.csv", index=False)

    print(f"Exported CSVs to {OUT_DIR.resolve()}:")
    for fn in [
        "split_summary.csv",
        "spatial_metrics.csv",
        "spatial_oof.csv",
        "error_by_hour.csv",
        "error_by_camera.csv",
    ]:
        print(" -", fn)


if __name__ == "__main__":
    main()
