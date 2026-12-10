import math

import matplotlib.pyplot as plt
import pandas as pd


def plot_cols(
    df: pd.DataFrame,
    title,
    ncols=5,
    bins=40,
    size=(3.2, 2.6),
    padding=0.03,
):
    num_df = df.select_dtypes(include="number")
    n = len(num_df.columns)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(size[0] * ncols, size[1] * nrows),
        squeeze=False,
        layout="constrained",
    )
    axes = axes.ravel()

    for ax, col in zip(axes, num_df.columns):
        s = num_df[col].dropna()
        ax.hist(s, bins=bins, color="tab:blue", alpha=0.85)

        lo, hi = s.min(), s.max()
        pad = (hi - lo) * padding or 1.0
        ax.set_xlim(lo - pad, hi + pad)

        ax.set_title(col, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    return fig, axes


NO_NIGHTS = True

if NO_NIGHTS:
    print("no nights")
    df: pd.DataFrame = pd.read_csv(
        "../YOLO/data_prep/data/[no_nights]master_grouped_daily.csv",
        dtype={"camera_id": str},
    )
    print(df.describe())
    print(df.skew(numeric_only=True))
    fig, axes = plot_cols(df, title="[no_nights]master_grouped_daily.csv")
    fig.savefig("[no_nights]distributions.png", dpi=200, bbox_inches="tight")
else:
    print("full")
    df: pd.DataFrame = pd.read_csv(
        "../YOLO/data_prep/data/[full]master_grouped_daily.csv",
        dtype={"camera_id": str},
    )
    print(df.describe())
    print(df.skew(numeric_only=True))
    fig, axes = plot_cols(df, title="[full]master_grouped_daily.csv")
    fig.savefig("[full]distributions.png", dpi=200, bbox_inches="tight")

plt.show()
