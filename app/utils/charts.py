import streamlit as st
import pandas as pd
import pydeck as pdk
import altair as alt

POLLUTANTS = {
    "NO2": ("no2", "NO2 (µg/m³)", "#F59E0B"),
    "CO": ("co", "CO (µg/m³)", "#EF4444"),
    "PM2.5": ("pm2_5", "PM2.5 (µg/m³)", "#A855F7"),
}

TARGET_META = {
    "NO2": ("no2", "NO2 (µg/m³)", "#F59E0B"),
    "CO": ("co", "CO (µg/m³)", "#EF4444"),
    "PM2.5": ("pm2_5", "PM2.5 (µg/m³)", "#A855F7"),
    "Vehicles": ("avg_vehicles", "Vehicles / Frame", "#2DD4BF"),
}

MAP_COLS = {
    "NO2 (µg/m³)": "no2",
    "CO (µg/m³)": "co",
    "PM2.5 (µg/m³)": "pm2_5",
    "Vehicles / Frame": "avg_vehicles",
}

CORR_FACTORS = [
    ("avg_vehicles", "Vehicles"),
    ("no2", "NO2"),
    ("co", "CO"),
    ("pm2_5", "PM2.5"),
    ("rain_mm", "Rain"),
    ("wind_speed_kmh", "Wind"),
]

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def resolve_target(df, target):
    col, label, color = TARGET_META[target]
    if (
        target == "Vehicles"
        and "total_vehicles" in df.columns
        and "avg_vehicles" not in df.columns
    ):
        return "total_vehicles", "Total Vehicles", color
    return col, label, color


def add_hour_label(frame):
    d = frame.copy()
    d["hour_label"] = d["hour"].astype(int).astype(str) + ":00"
    order = [f"{int(h)}:00" for h in sorted(d["hour"].dropna().unique())]
    return d, order


def show_map(df, metric, selected_id=None, layer_id="cameras_0"):
    view = pdk.ViewState(latitude=13.7620, longitude=100.5314, zoom=11.3, pitch=35)
    layers = []
    col = MAP_COLS.get(metric, "no2")

    if df is not None and not df.empty and col in df.columns:
        d = df.copy()
        d["val"] = d[col].round(2)
        d["veh"] = d["avg_vehicles"].round(2)
        d["elev"] = d["elevation_m"].round(1)

        lo, hi = float(d["val"].min()), float(d["val"].max())
        d["norm"] = (d["val"] - lo) / max(hi - lo, 1e-6)
        d["radius"] = 130 + d["norm"] * 280
        d["r"] = (200 + d["norm"] * 55).astype(int)
        d["g"] = (195 - d["norm"] * 145).astype(int)
        d["b"] = 35

        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id=layer_id,
                data=d,
                get_position="[longitude, latitude]",
                get_radius="radius",
                get_fill_color="[r, g, b, 200]",
                get_line_color="[255, 255, 255, 90]",
                line_width_min_pixels=1,
                pickable=True,
                auto_highlight=True,
                stroked=True,
            )
        )

        if selected_id is not None:
            sel = d[d["camera_id"] == selected_id].copy()
            if not sel.empty:
                sel["ring"] = sel["radius"] + 220
                layers.append(
                    pdk.Layer(
                        "ScatterplotLayer",
                        id="selected_camera",
                        data=sel,
                        get_position="[longitude, latitude]",
                        get_radius="ring",
                        get_fill_color="[45, 212, 191, 90]",
                        get_line_color="[45, 212, 191, 255]",
                        line_width_min_pixels=3,
                        pickable=False,
                        stroked=True,
                    )
                )

    deck = pdk.Deck(
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        initial_view_state=view,
        layers=layers,
        tooltip={
            "text": "{location_detail} (Cam #{camera_id})\n"
            + metric
            + ": {val}\nVehicles/Frame: {veh}\nElevation: {elev} m"
        },
    )
    return st.pydeck_chart(
        deck,
        width="stretch",
        height=505,
        on_select="rerun",
        selection_mode="single-object",
        key="bangkok_map",
    )


def cam_chart(df, metric):
    if df is None or df.empty:
        st.info("No hourly data for this camera in the selected window.")
        return

    col = MAP_COLS.get(metric, "no2")
    h = df.groupby("hour", as_index=False)[[col]].mean()
    h, _ = add_hour_label(h)
    lo, hi = int(h["hour"].min()), int(h["hour"].max())
    xscale = alt.Scale(domain=[lo, hi], nice=False)

    line = (
        alt.Chart(h)
        .mark_line(color="#F59E0B", strokeWidth=2.4, point=True)
        .encode(
            x=alt.X(
                "hour:Q",
                title="Hour",
                scale=xscale,
                axis=alt.Axis(tickMinStep=2, labelExpr="datum.value + ':00'"),
            ),
            y=alt.Y(f"{col}:Q", title=metric, axis=alt.Axis(titleColor="#F59E0B")),
            tooltip=[
                alt.Tooltip("hour_label:N", title="Hour"),
                alt.Tooltip(f"{col}:Q", title=metric, format=".2f"),
            ],
        )
    )

    layers = []
    if hi >= 18:
        shade = (
            alt.Chart(pd.DataFrame([{"s": 18, "e": hi}]))
            .mark_rect(color="#71717A", opacity=0.18)
            .encode(x=alt.X("s:Q", scale=xscale), x2="e:Q")
        )
        rule = (
            alt.Chart(pd.DataFrame([{"x": 18}]))
            .mark_rule(color="#A1A1AA", strokeDash=[4, 4], strokeWidth=1.5)
            .encode(x=alt.X("x:Q", scale=xscale))
        )
        layers += [shade, rule]

    layers.append(line)

    chart = (
        alt.layer(*layers)
        .properties(height=210)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")


def cam_corr_chart(df, metric):
    if df is None or len(df) < 3:
        st.info("Not enough data points to calculate correlations.")
        return

    col = MAP_COLS.get(metric, "no2")
    rows = []
    for c, name in CORR_FACTORS:
        if c == col or c not in df.columns:
            continue
        r = df[col].corr(df[c])
        if pd.notna(r):
            rows.append(
                {
                    "Factor": name,
                    "r": float(r),
                    "Sign": "Positive" if r >= 0 else "Negative",
                }
            )

    if not rows:
        st.info("Not enough variation to calculate correlations.")
        return

    cdf = pd.DataFrame(rows).sort_values("r", ascending=False)
    bars = (
        alt.Chart(cdf)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("r:Q", title="Correlation (r)", scale=alt.Scale(domain=[-1, 1])),
            y=alt.Y("Factor:N", sort=cdf["Factor"].tolist(), title=None),
            color=alt.Color(
                "Sign:N",
                scale=alt.Scale(
                    domain=["Positive", "Negative"], range=["#2DD4BF", "#F59E0B"]
                ),
                legend=None,
            ),
            tooltip=["Factor:N", alt.Tooltip("r:Q", title="r", format="+.2f")],
        )
    )
    zero = (
        alt.Chart(pd.DataFrame([{"x": 0}]))
        .mark_rule(color="#52525B", strokeWidth=1)
        .encode(x="x:Q")
    )

    chart = (
        alt.layer(bars, zero)
        .properties(height=185)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")

    best = max(rows, key=lambda x: abs(x["r"]))
    st.caption(f"Strongest link: {best['Factor']} (r = {best['r']:+.2f})")


def peak_hour_chart(df, target, stat):
    if df is None or df.empty:
        st.info("No hourly data for the current filters.")
        return

    col, label, color = resolve_target(df, target)
    h = df.groupby("hour", as_index=False)[col].agg(stat)
    h, _ = add_hour_label(h)
    lo, hi = int(h["hour"].min()), int(h["hour"].max())
    xscale = alt.Scale(domain=[lo, hi], nice=False)

    peak_row = h.loc[h[col].idxmax()]
    peak_hr = int(peak_row["hour"])

    if "is_weekday" in df.columns and df["is_weekday"].nunique() > 1:
        d = df.copy()
        d["Day Type"] = (
            d["is_weekday"].astype(bool).map({True: "Weekday", False: "Weekend"})
        )
        split = d.groupby(["Day Type", "hour"], as_index=False)[col].agg(stat)
        split, _ = add_hour_label(split)
        lines = (
            alt.Chart(split)
            .mark_line(strokeWidth=2.5, point=True)
            .encode(
                x=alt.X(
                    "hour:Q",
                    title="Hour",
                    scale=xscale,
                    axis=alt.Axis(tickMinStep=1, labelExpr="datum.value + ':00'"),
                ),
                y=alt.Y(f"{col}:Q", title=label),
                color=alt.Color(
                    "Day Type:N",
                    scale=alt.Scale(
                        domain=["Weekday", "Weekend"], range=[color, "#2DD4BF"]
                    ),
                ),
                tooltip=[
                    "Day Type:N",
                    alt.Tooltip("hour_label:N", title="Hour"),
                    alt.Tooltip(f"{col}:Q", title=label, format=".2f"),
                ],
            )
        )
    else:
        lines = (
            alt.Chart(h)
            .mark_line(
                color=color,
                strokeWidth=2.6,
                point=alt.OverlayMarkDef(color=color, size=55),
            )
            .encode(
                x=alt.X(
                    "hour:Q",
                    title="Hour",
                    scale=xscale,
                    axis=alt.Axis(tickMinStep=1, labelExpr="datum.value + ':00'"),
                ),
                y=alt.Y(f"{col}:Q", title=label),
                tooltip=[
                    alt.Tooltip("hour_label:N", title="Hour"),
                    alt.Tooltip(f"{col}:Q", title=label, format=".2f"),
                ],
            )
        )

    peak_rule = (
        alt.Chart(pd.DataFrame([{"x": peak_hr}]))
        .mark_rule(color=color, strokeDash=[4, 4], strokeWidth=1.5)
        .encode(x=alt.X("x:Q", scale=xscale))
    )

    chart = (
        alt.layer(peak_rule, lines)
        .properties(height=270)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
        .configure_legend(orient="bottom", labelColor="#D4D4D8", title=None)
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        f"Peak {target} occurs at {peak_hr}:00 ({peak_row[col]:.2f} {label.split(' ')[-1] if '(' in label else ''}).".strip()
    )


def top_roads_chart(df, target, stat, top_n=10):
    if df is None or df.empty:
        st.info("No camera data for the current filters.")
        return

    col, label, color = resolve_target(df, target)
    agg = df.groupby(["camera_id", "location_detail"], as_index=False)[col].agg(stat)
    top = agg.nlargest(top_n, col).copy()
    top["cam_label"] = (
        top["location_detail"] + " (#" + top["camera_id"].astype(str) + ")"
    )

    chart = (
        alt.Chart(top)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=color)
        .encode(
            x=alt.X(f"{col}:Q", title=label),
            y=alt.Y(
                "cam_label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)
            ),
            tooltip=[
                alt.Tooltip("location_detail:N", title="Location"),
                alt.Tooltip(f"{col}:Q", title=label, format=".2f"),
            ],
        )
        .properties(height=max(250, top_n * 26))
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")


def best_time_chart(df, target, stat):
    if df is None or df.empty:
        st.info("No hourly data for the selected camera and filters.")
        return None

    col, label, _ = resolve_target(df, target)
    h = df.groupby("hour", as_index=False)[col].agg(stat)
    if h.empty:
        return None

    h, hour_order = add_hour_label(h)
    best_idx = h[col].idxmin()
    worst_idx = h[col].idxmax()
    best_hr, best_val = int(h.loc[best_idx, "hour"]), float(h.loc[best_idx, col])
    worst_hr, worst_val = int(h.loc[worst_idx, "hour"]), float(h.loc[worst_idx, col])

    def tag_hr(hr):
        if hr == best_hr:
            return "Lowest (Best)"
        if hr == worst_hr:
            return "Highest (Worst)"
        return "Other"

    h["Status"] = h["hour"].apply(tag_hr)

    chart = (
        alt.Chart(h)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                "hour_label:O",
                sort=hour_order,
                title="Hour of Day",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y(f"{col}:Q", title=label),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["Lowest (Best)", "Highest (Worst)", "Other"],
                    range=["#2DD4BF", "#F59E0B", "#3F3F46"],
                ),
                legend=alt.Legend(orient="bottom", title=None, labelColor="#D4D4D8"),
            ),
            tooltip=[
                alt.Tooltip("hour_label:O", title="Hour"),
                alt.Tooltip(f"{col}:Q", title=label, format=".2f"),
                "Status:N",
            ],
        )
        .properties(height=250)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")
    drop_pct = ((worst_val - best_val) / worst_val * 100) if worst_val > 0 else 0.0
    return best_hr, best_val, worst_hr, worst_val, drop_pct


def corr_matrix_chart(df):
    cols = [(c, n) for c, n in CORR_FACTORS if c in df.columns]
    if "elevation_m" in df.columns:
        cols.append(("elevation_m", "Elevation"))
    if "mean_conf" in df.columns:
        cols.append(("mean_conf", "YOLO Conf"))

    raw_cols = [c for c, _ in cols]
    name_map = dict(cols)
    if len(raw_cols) < 2:
        st.info("Not enough numeric columns for a correlation matrix.")
        return

    corr = df[raw_cols].corr().rename(index=name_map, columns=name_map)
    melted = corr.reset_index().melt(id_vars="index", var_name="Var2", value_name="r")
    melted = melted.rename(columns={"index": "Var1"})
    order = [n for _, n in cols]

    heat = (
        alt.Chart(melted)
        .mark_rect(cornerRadius=2)
        .encode(
            x=alt.X("Var1:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("Var2:N", sort=order, title=None),
            color=alt.Color(
                "r:Q", title="r", scale=alt.Scale(scheme="yelloworangered")
            ),
            tooltip=["Var1:N", "Var2:N", alt.Tooltip("r:Q", format="+.2f")],
        )
    )
    text = (
        alt.Chart(melted)
        .mark_text(fontSize=11)
        .encode(
            x=alt.X("Var1:N", sort=order),
            y=alt.Y("Var2:N", sort=order),
            text=alt.Text("r:Q", format=".2f"),
            color=alt.condition(
                "abs(datum.r) > 0.45", alt.value("#FFFFFF"), alt.value("#D4D4D8")
            ),
        )
    )

    chart = (
        alt.layer(heat, text)
        .properties(height=300)
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor="#A1A1AA")
        .configure_legend(labelColor="#D4D4D8", titleColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")


def confidence_hour_chart(df):
    if df is None or df.empty or "mean_conf" not in df.columns:
        st.info("YOLO confidence data is unavailable.")
        return

    h = df.groupby("hour", as_index=False)["mean_conf"].mean()
    h, _ = add_hour_label(h)
    lo, hi = int(h["hour"].min()), int(h["hour"].max())
    xscale = alt.Scale(domain=[lo, hi], nice=False)

    line = (
        alt.Chart(h)
        .mark_line(color="#2DD4BF", strokeWidth=2.5, point=True)
        .encode(
            x=alt.X(
                "hour:Q",
                title="Hour",
                scale=xscale,
                axis=alt.Axis(tickMinStep=1, labelExpr="datum.value + ':00'"),
            ),
            y=alt.Y(
                "mean_conf:Q", title="Avg YOLO Confidence", scale=alt.Scale(zero=False)
            ),
            tooltip=[
                alt.Tooltip("hour_label:N", title="Hour"),
                alt.Tooltip("mean_conf:Q", title="Confidence", format=".3f"),
            ],
        )
    )

    layers = []
    if hi >= 18:
        shade = (
            alt.Chart(pd.DataFrame([{"s": 18, "e": hi}]))
            .mark_rect(color="#71717A", opacity=0.18)
            .encode(x=alt.X("s:Q", scale=xscale), x2="e:Q")
        )
        rule = (
            alt.Chart(pd.DataFrame([{"x": 18}]))
            .mark_rule(color="#A1A1AA", strokeDash=[4, 4], strokeWidth=1.5)
            .encode(x=alt.X("x:Q", scale=xscale))
        )
        layers += [shade, rule]

    layers.append(line)

    chart = (
        alt.layer(*layers)
        .properties(height=280)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")


def hourly_chart(df, pollutant, stat):
    if df is None or df.empty:
        st.info("No hourly data available.")
        return

    prefix, label, color = POLLUTANTS[pollutant]
    p_col = f"{prefix}_{stat}"
    v_col = f"avg_vehicles_{stat}"

    d, _ = add_hour_label(df)
    lo, hi = int(d["hour"].min()), int(d["hour"].max())
    xscale = alt.Scale(domain=[lo, hi], nice=False)

    base = alt.Chart(d).encode(
        x=alt.X(
            "hour:Q",
            title="Hour",
            scale=xscale,
            axis=alt.Axis(tickMinStep=1, labelExpr="datum.value + ':00'"),
        )
    )

    p_line = base.mark_line(
        color=color, strokeWidth=2.6, point=alt.OverlayMarkDef(color=color, size=55)
    ).encode(
        y=alt.Y(f"{p_col}:Q", title=label, axis=alt.Axis(titleColor=color)),
        tooltip=[
            alt.Tooltip("hour_label:N", title="Hour"),
            alt.Tooltip(f"{p_col}:Q", title=label, format=".2f"),
            alt.Tooltip(f"{v_col}:Q", title="Vehicles/Frame", format=".2f"),
        ],
    )

    v_line = base.mark_line(
        color="#2DD4BF",
        strokeWidth=2.4,
        strokeDash=[5, 4],
        point=alt.OverlayMarkDef(color="#2DD4BF", shape="square", size=50),
    ).encode(
        y=alt.Y(
            f"{v_col}:Q", title="Vehicles / Frame", axis=alt.Axis(titleColor="#2DD4BF")
        ),
        tooltip=[
            alt.Tooltip("hour_label:N", title="Hour"),
            alt.Tooltip(f"{v_col}:Q", title="Vehicles/Frame", format=".2f"),
            alt.Tooltip(f"{p_col}:Q", title=label, format=".2f"),
        ],
    )

    layers = []
    if hi >= 18:
        shade = (
            alt.Chart(pd.DataFrame([{"s": 18, "e": hi}]))
            .mark_rect(color="#71717A", opacity=0.18)
            .encode(x=alt.X("s:Q", scale=xscale), x2="e:Q")
        )
        rule = (
            alt.Chart(pd.DataFrame([{"x": 18}]))
            .mark_rule(color="#A1A1AA", strokeDash=[4, 4], strokeWidth=1.5)
            .encode(x=alt.X("x:Q", scale=xscale))
        )
        layers += [shade, rule]

    layers += [p_line, v_line]

    chart = (
        alt.layer(*layers)
        .resolve_scale(y="independent")
        .properties(height=280)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")


def rain_chart(df, stat):
    if df is None or df.empty:
        st.info("No dry vs. rain comparison data available.")
        return

    cols = [
        ("NO2 (µg/m³)", f"no2_{stat}"),
        ("CO (µg/m³)", f"co_{stat}"),
        ("PM2.5 (µg/m³)", f"pm2_5_{stat}"),
        ("Vehicles / Frame", f"avg_vehicles_{stat}"),
    ]

    rows = []
    for _, r in df.iterrows():
        cond = "Rain" if bool(r["raining"]) else "Dry"
        for name, c in cols:
            if c in df.columns:
                rows.append({"Condition": cond, "Metric": name, "Value": float(r[c])})

    chart = (
        alt.Chart(pd.DataFrame(rows))
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width=42)
        .encode(
            x=alt.X("Condition:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Value:Q", title=None),
            color=alt.Color(
                "Condition:N",
                scale=alt.Scale(domain=["Dry", "Rain"], range=["#6366F1", "#F59E0B"]),
            ),
            tooltip=["Metric", "Condition", alt.Tooltip("Value:Q", format=".2f")],
        )
        .properties(width=255, height=96)
        .facet(
            facet=alt.Facet(
                "Metric:N", header=alt.Header(labelColor="#D4D4D8", title=None)
            ),
            columns=2,
            spacing={"row": 14, "column": 28},
        )
        .resolve_scale(y="independent")
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
        .configure_legend(orient="bottom", labelColor="#D4D4D8", title=None)
    )
    st.altair_chart(chart, width="stretch")


def scatter_chart(df, pollutant, stat):
    if df is None or df.empty:
        st.info("No data available.")
        return

    prefix, label, color = POLLUTANTS[pollutant]
    p_col = f"{prefix}_{stat}"
    v_col = f"avg_vehicles_{stat}"

    d, _ = add_hour_label(df)
    d["Period"] = d["hour"].apply(
        lambda h: "Daytime (6:00–17:00)" if h < 18 else "After 18:00 (Dark)"
    )
    day = d[d["hour"] < 18]

    pts = (
        alt.Chart(d)
        .mark_circle(size=85, opacity=0.9)
        .encode(
            x=alt.X(
                f"{v_col}:Q", title="Vehicles / Frame", scale=alt.Scale(zero=False)
            ),
            y=alt.Y(f"{p_col}:Q", title=label, scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Period:N",
                scale=alt.Scale(
                    domain=["Daytime (6:00–17:00)", "After 18:00 (Dark)"],
                    range=[color, "#71717A"],
                ),
            ),
            tooltip=[
                alt.Tooltip("hour_label:N", title="Hour"),
                "Period",
                alt.Tooltip(f"{v_col}:Q", title="Vehicles/Frame", format=".2f"),
                alt.Tooltip(f"{p_col}:Q", title=label, format=".2f"),
            ],
        )
    )

    layers = [pts]
    if len(day) >= 2:
        trend = (
            alt.Chart(day)
            .transform_regression(v_col, p_col)
            .mark_line(color=color, strokeWidth=2.2)
            .encode(x=f"{v_col}:Q", y=f"{p_col}:Q")
        )
        layers.append(trend)

    chart = (
        alt.layer(*layers)
        .properties(height=280)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
        .configure_legend(orient="bottom", labelColor="#D4D4D8", title=None)
    )
    st.altair_chart(chart, width="stretch")


def weather_chart(df, stat):
    if df is None or df.empty:
        st.info("No weather data available.")
        return

    r_col = f"rain_mm_{stat}"
    w_col = f"wind_speed_kmh_{stat}"
    if r_col not in df.columns or w_col not in df.columns:
        st.info("Rain and wind columns are unavailable.")
        return

    d, hour_order = add_hour_label(df)
    base = alt.Chart(d).encode(
        x=alt.X(
            "hour_label:O", sort=hour_order, title="Hour", axis=alt.Axis(labelAngle=-45)
        )
    )
    bars = base.mark_bar(
        color="#38BDF8", opacity=0.45, cornerRadiusTopLeft=3, cornerRadiusTopRight=3
    ).encode(
        y=alt.Y(f"{r_col}:Q", title="Rain (mm)", axis=alt.Axis(titleColor="#38BDF8")),
        tooltip=[
            alt.Tooltip("hour_label:O", title="Hour"),
            alt.Tooltip(f"{r_col}:Q", title="Rain (mm)", format=".2f"),
        ],
    )
    line = base.mark_line(color="#F59E0B", strokeWidth=2.5, point=True).encode(
        y=alt.Y(f"{w_col}:Q", title="Wind (km/h)", axis=alt.Axis(titleColor="#F59E0B")),
        tooltip=[
            alt.Tooltip("hour_label:O", title="Hour"),
            alt.Tooltip(f"{w_col}:Q", title="Wind (km/h)", format=".2f"),
        ],
    )

    chart = (
        alt.layer(bars, line)
        .resolve_scale(y="independent")
        .properties(height=326)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")


def heatmap_chart(df, target, top_n=12):
    if df is None or df.empty:
        st.info("No camera data for this time window.")
        return

    col, label, _ = resolve_target(df, target)
    top_ids = df.groupby("camera_id")[col].mean().nlargest(top_n).index
    sub = df[df["camera_id"].isin(top_ids)].copy()
    sub["cam_label"] = (
        sub["location_detail"] + " (#" + sub["camera_id"].astype(str) + ")"
    )
    grid = sub.groupby(["cam_label", "hour"], as_index=False)[col].mean()
    grid, hour_order = add_hour_label(grid)
    order = (
        sub.groupby("cam_label")[col].mean().sort_values(ascending=False).index.tolist()
    )

    chart = (
        alt.Chart(grid)
        .mark_rect(cornerRadius=2)
        .encode(
            x=alt.X(
                "hour_label:O",
                sort=hour_order,
                title="Hour",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y(
                "cam_label:N", sort=order, title=None, axis=alt.Axis(labelLimit=180)
            ),
            color=alt.Color(
                f"{col}:Q", title=label, scale=alt.Scale(scheme="yelloworangered")
            ),
            tooltip=[
                alt.Tooltip("cam_label:N", title="Camera"),
                alt.Tooltip("hour_label:O", title="Hour"),
                alt.Tooltip(f"{col}:Q", title=label, format=".2f"),
            ],
        )
        .properties(height=max(260, top_n * 22))
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
        .configure_legend(labelColor="#D4D4D8", titleColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")


def compare_chart(df, id_a, id_b, name_a, name_b, target):
    if df is None or df.empty:
        st.info("No camera data for this time window.")
        return

    col, label, _ = resolve_target(df, target)
    sub = df[df["camera_id"].isin([id_a, id_b])].copy()
    if sub.empty:
        st.info("No hourly data for the selected cameras.")
        return

    names = {id_a: name_a, id_b: name_b}
    sub["Camera"] = sub["camera_id"].map(names)
    h = sub.groupby(["Camera", "hour"], as_index=False)[col].mean()
    h, _ = add_hour_label(h)

    lo, hi = int(h["hour"].min()), int(h["hour"].max())
    xscale = alt.Scale(domain=[lo, hi], nice=False)

    lines = (
        alt.Chart(h)
        .mark_line(strokeWidth=2.5, point=True)
        .encode(
            x=alt.X(
                "hour:Q",
                title="Hour",
                scale=xscale,
                axis=alt.Axis(tickMinStep=1, labelExpr="datum.value + ':00'"),
            ),
            y=alt.Y(f"{col}:Q", title=label),
            color=alt.Color("Camera:N", scale=alt.Scale(range=["#F59E0B", "#2DD4BF"])),
            tooltip=[
                "Camera:N",
                alt.Tooltip("hour_label:N", title="Hour"),
                alt.Tooltip(f"{col}:Q", title=label, format=".2f"),
            ],
        )
    )

    layers = []
    if hi >= 18:
        shade = (
            alt.Chart(pd.DataFrame([{"s": 18, "e": hi}]))
            .mark_rect(color="#71717A", opacity=0.18)
            .encode(x=alt.X("s:Q", scale=xscale), x2="e:Q")
        )
        rule = (
            alt.Chart(pd.DataFrame([{"x": 18}]))
            .mark_rule(color="#A1A1AA", strokeDash=[4, 4], strokeWidth=1.5)
            .encode(x=alt.X("x:Q", scale=xscale))
        )
        layers += [shade, rule]

    layers.append(lines)

    chart = (
        alt.layer(*layers)
        .properties(height=280)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
        .configure_legend(orient="bottom", labelColor="#D4D4D8", title=None)
    )
    st.altair_chart(chart, width="stretch")


def day_hour_chart(df, target, stat):
    if df is None or df.empty or "date" not in df.columns:
        st.info("No daily data for this time window.")
        return

    col, label, _ = resolve_target(df, target)
    d = df.copy()
    d["dt"] = pd.to_datetime(d["date"])
    d["day_name"] = d["dt"].dt.day_name()
    present_days = [day for day in DAY_ORDER if day in d["day_name"].values]

    grid = d.groupby(["day_name", "hour"], as_index=False)[col].agg(stat)
    grid, hour_order = add_hour_label(grid)

    chart = (
        alt.Chart(grid)
        .mark_rect(cornerRadius=2)
        .encode(
            x=alt.X(
                "day_name:N", sort=present_days, title=None, axis=alt.Axis(labelAngle=0)
            ),
            y=alt.Y("hour_label:O", sort=hour_order, title="Hour of Day"),
            color=alt.Color(
                f"{col}:Q", title=label, scale=alt.Scale(scheme="yelloworangered")
            ),
            tooltip=[
                alt.Tooltip("day_name:N", title="Day"),
                alt.Tooltip("hour_label:O", title="Hour"),
                alt.Tooltip(f"{col}:Q", title=label, format=".2f"),
            ],
        )
        .properties(height=380)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
        .configure_legend(labelColor="#D4D4D8", titleColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")


def rush_chart(df, stat):
    if df is None or df.empty or "is_rush_hour" not in df.columns:
        st.info("No rush hour data for this time window.")
        return

    cols = [
        ("NO2 (µg/m³)", "no2"),
        ("CO (µg/m³)", "co"),
        ("PM2.5 (µg/m³)", "pm2_5"),
        ("Vehicles / Frame", "avg_vehicles"),
    ]

    grouped = df.groupby("is_rush_hour", as_index=False)[
        ["no2", "co", "pm2_5", "avg_vehicles"]
    ].agg(stat)
    rows = []
    for _, r in grouped.iterrows():
        period = "Rush Hour" if bool(r["is_rush_hour"]) else "Off-Peak"
        for name, c in cols:
            rows.append({"Period": period, "Metric": name, "Value": float(r[c])})

    chart = (
        alt.Chart(pd.DataFrame(rows))
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width=42)
        .encode(
            x=alt.X("Period:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Value:Q", title=None),
            color=alt.Color(
                "Period:N",
                scale=alt.Scale(
                    domain=["Off-Peak", "Rush Hour"], range=["#6366F1", "#F59E0B"]
                ),
            ),
            tooltip=["Metric", "Period", alt.Tooltip("Value:Q", format=".2f")],
        )
        .properties(width=225, height=130)
        .facet(
            facet=alt.Facet(
                "Metric:N", header=alt.Header(labelColor="#D4D4D8", title=None)
            ),
            columns=2,
            spacing={"row": 20, "column": 28},
        )
        .resolve_scale(y="independent")
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
        .configure_legend(orient="bottom", labelColor="#D4D4D8", title=None)
    )
    st.altair_chart(chart, width="stretch")


import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def camera_clusters_chart(df: pd.DataFrame, n_clusters: int = 3):
    """Computes KMeans clusters on normalized 24-hour camera traffic profiles."""
    if df.empty or "camera_id" not in df.columns:
        st.info("Insufficient camera data for clustering.")
        return

    piv = df.pivot_table(
        index=["camera_id", "location_detail"],
        columns="hour",
        values="avg_vehicles",
        aggfunc="mean",
    ).dropna(thresh=10)

    if len(piv) < n_clusters:
        st.info("Not enough cameras with complete hourly profiles to cluster.")
        return

    piv_filled = piv.interpolate(axis=1, limit_direction="both").fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(piv_filled.T).T

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = km.fit_predict(X_scaled)

    piv_filled["cluster"] = labels
    piv_filled["mean_vol"] = piv_filled.drop(columns="cluster").mean(axis=1)
    order = (
        piv_filled.groupby("cluster")["mean_vol"].mean().sort_values().index.tolist()
    )
    name_map = {
        order[0]: "Low / Quiet Corridors",
        order[1]: "Moderate Commuter Roads",
        order[-1]: "High-Volume Arterials",
    }
    if n_clusters > 3:
        for i, cid in enumerate(order):
            name_map[cid] = f"Cluster {i + 1}"

    piv_filled["Cluster"] = piv_filled["cluster"].map(name_map)
    counts = piv_filled["Cluster"].value_counts()

    norm_df = pd.DataFrame(X_scaled, index=piv_filled.index, columns=piv.columns)
    norm_df["Cluster"] = piv_filled["Cluster"]
    curves = (
        norm_df.groupby("Cluster")
        .mean()
        .reset_index()
        .melt(
            id_vars="Cluster",
            var_name="Hour",
            value_name="Normalized Traffic (Z-Score)",
        )
    )

    c1, c2 = st.columns([2.2, 1])
    with c1:
        fig = px.line(
            curves,
            x="Hour",
            y="Normalized Traffic (Z-Score)",
            color="Cluster",
            markers=True,
            title="Normalized 24-Hour Traffic Rhythms by Camera Cluster",
        )
        fig.update_layout(
            height=310,
            margin=dict(l=10, r=10, t=65, b=10),
            title=dict(y=0.95, yanchor="top"),
            legend=dict(
                title_text=None,
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
            ),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        summary = (
            piv_filled.groupby("Cluster")
            .agg(
                Cameras=("mean_vol", "count"),
                Avg_Vehicles=("mean_vol", "mean"),
            )
            .reset_index()
            .sort_values("Avg_Vehicles", ascending=False)
        )
        summary["Avg_Vehicles"] = summary["Avg_Vehicles"].round(1)
        summary.columns = ["Cluster", "Cameras", "Mean Vehicles"]
        st.caption("Cluster Breakdown")
        st.dataframe(summary, hide_index=True, use_container_width=True)

        with st.expander("View cameras per cluster"):
            cam_list = piv_filled.reset_index()[
                ["Cluster", "location_detail", "mean_vol"]
            ].sort_values(["Cluster", "mean_vol"], ascending=[True, False])
            cam_list["mean_vol"] = cam_list["mean_vol"].round(1)
            cam_list.columns = ["Cluster", "Location", "Vehicles"]
            st.dataframe(
                cam_list, hide_index=True, use_container_width=True, height=180
            )


def traffic_lag_chart(df: pd.DataFrame, max_lag: int = 6):
    """Computes cross-correlation between traffic volume and pollutants at lags 0 to +max_lag hours."""
    if df.empty or "camera_id" not in df.columns:
        st.info("Insufficient data for lag analysis.")
        return

    sort_cols = (
        ["camera_id", "date", "hour"] if "date" in df.columns else ["camera_id", "hour"]
    )
    work = df.sort_values(sort_cols).copy()

    if "is_night" in work.columns:
        work = work[work["is_night"] == False]

    pollutants = {"NO2": "no2", "CO": "co", "PM2.5": "pm2_5"}
    lags = list(range(0, max_lag + 1))
    records = []

    for label, col in pollutants.items():
        if col not in work.columns:
            continue
        for lag in lags:
            grp_cols = (
                ["camera_id", "date"] if "date" in work.columns else ["camera_id"]
            )
            future_pol = work.groupby(grp_cols)[col].shift(-lag)
            corr = work["avg_vehicles"].corr(future_pol)
            records.append(
                {
                    "Pollutant": label,
                    "Lag (Hours)": lag,
                    "Correlation (r)": corr if pd.notna(corr) else 0.0,
                }
            )

    lag_df = pd.DataFrame(records)
    if lag_df.empty:
        st.info("Could not compute lagged correlations.")
        return

    peaks = lag_df.loc[lag_df.groupby("Pollutant")["Correlation (r)"].idxmax()]

    m_cols = st.columns(len(peaks))
    for idx, (_, row) in enumerate(peaks.iterrows()):
        lag_hr = int(row["Lag (Hours)"])
        lag_txt = "Immediate (0h)" if lag_hr == 0 else f"+{lag_hr} hr lag"
        m_cols[idx].metric(
            label=f"Peak {row['Pollutant']} Response",
            value=lag_txt,
            delta=f"r = {row['Correlation (r)']:.3f}",
            delta_color="off",
            border=True,
        )

    fig = px.line(
        lag_df,
        x="Lag (Hours)",
        y="Correlation (r)",
        color="Pollutant",
        markers=True,
        title="Traffic-to-Pollution Cross-Correlation (Daytime Hours)",
    )
    fig.update_xaxes(dtick=1, ticksuffix="h")
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


FEATURE_LABELS = {
    "latitude": "Latitude",
    "longitude": "Longitude",
    "hour": "Hour of Day",
    "is_rush_hour": "Rush Hour Flag",
    "avg_vehicles": "Avg Vehicles / Frame",
    "mean_conf": "YOLO Confidence",
    "wind_speed_kmh": "Wind Speed (km/h)",
    "rain_mm": "Rain (mm)",
}


def feature_importance_chart(df, pollutant):
    if df is None or df.empty:
        st.info("Drop `feature_importance.csv` into `data/` to view feature rankings.")
        return

    sub = df[df["pollutant"] == pollutant].copy()
    if sub.empty:
        st.info(f"No feature importance data found for {pollutant}.")
        return

    _, _, accent = POLLUTANTS[pollutant]
    sub["Feature"] = sub["feature"].map(FEATURE_LABELS).fillna(sub["feature"])
    sub["lo"] = sub["perm_importance"] - sub["perm_std"]
    sub["hi"] = sub["perm_importance"] + sub["perm_std"]
    sub["Effect"] = sub["perm_importance"].apply(
        lambda v: "Positive" if v > 0 else ("Zero" if v == 0 else "Negative")
    )
    order = sub.sort_values("perm_importance", ascending=False)["Feature"].tolist()

    bars = (
        alt.Chart(sub)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("perm_importance:Q", title="Permutation Importance (± 1 SD)"),
            y=alt.Y("Feature:N", sort=order, title=None),
            color=alt.Color(
                "Effect:N",
                scale=alt.Scale(
                    domain=["Positive", "Zero", "Negative"],
                    range=[accent, "#52525B", "#71717A"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("rank:O", title="Rank"),
                alt.Tooltip("Feature:N", title="Feature"),
                alt.Tooltip("perm_importance:Q", title="Importance", format="+.4f"),
                alt.Tooltip("perm_std:Q", title="Std Dev", format=".4f"),
            ],
        )
    )

    err = (
        alt.Chart(sub)
        .mark_errorbar(color="#E4E4E7", thickness=1.5)
        .encode(
            x=alt.X("lo:Q", title="Permutation Importance (± 1 SD)"),
            x2="hi:Q",
            y=alt.Y("Feature:N", sort=order, title=None),
        )
    )

    zero = (
        alt.Chart(pd.DataFrame([{"x": 0}]))
        .mark_rule(color="#52525B", strokeWidth=1)
        .encode(x="x:Q")
    )

    chart = (
        alt.layer(bars, err, zero)
        .properties(height=280)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")

def baseline_comparison_chart(df):
    if df is None or df.empty:
        st.info("Drop `baseline_comparison.csv` into `data/` to view model vs. baseline results.")
        return

    rows = []
    for _, r in df.iterrows():
        pol = r["pollutant"]
        label = f"{pol} (µg/m³)"
        mean_y = float(r["mean_y"])
        rows.append(
            {
                "Pollutant": label,
                "Model": "Dummy Median",
                "MAE": float(r["dummy_mae"]),
                "Pct of Mean": float(r["dummy_mae_pct_of_mean"]),
                "Improvement": "Baseline (0.0%)",
                "Target Mean": mean_y,
            }
        )
        rows.append(
            {
                "Pollutant": label,
                "Model": "Tuned Model (CV)",
                "MAE": float(r["model_cv_mae"]),
                "Pct of Mean": float(r["model_mae_pct_of_mean"]),
                "Improvement": f"-{float(r['improvement_pct']):.2f}% MAE",
                "Target Mean": mean_y,
            }
        )

    plot_df = pd.DataFrame(rows)
    chart = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width=48)
        .encode(
            x=alt.X(
                "Model:N",
                sort=["Dummy Median", "Tuned Model (CV)"],
                title=None,
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("MAE:Q", title="MAE (µg/m³)"),
            color=alt.Color(
                "Model:N",
                sort=["Dummy Median", "Tuned Model (CV)"],
                scale=alt.Scale(
                    domain=["Dummy Median", "Tuned Model (CV)"],
                    range=["#6366F1", "#2DD4BF"],
                ),
            ),
            tooltip=[
                alt.Tooltip("Pollutant:N", title="Pollutant"),
                alt.Tooltip("Model:N", title="Estimator"),
                alt.Tooltip("MAE:Q", title="MAE (µg/m³)", format=".3f"),
                alt.Tooltip("Pct of Mean:Q", title="MAE / Mean (%)", format=".2f"),
                alt.Tooltip("Improvement:N", title="vs. Dummy"),
            ],
        )
        .properties(width=220, height=220)
        .facet(
            facet=alt.Facet(
                "Pollutant:N",
                sort=["NO2 (µg/m³)", "CO (µg/m³)", "PM2.5 (µg/m³)"],
                header=alt.Header(labelColor="#D4D4D8", title=None),
            ),
            columns=3,
            spacing={"column": 28},
        )
        .resolve_scale(y="independent")
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
        .configure_legend(orient="bottom", labelColor="#D4D4D8", title=None)
    )
    st.altair_chart(chart, width="stretch")


def spatial_actual_vs_pred_chart(df, pollutant):
    if df is None or df.empty:
        st.info("Drop `spatial_oof.csv` into `data/` to view unseen-camera predictions.")
        return

    sub = df[df["pollutant"] == pollutant].copy()
    if sub.empty:
        st.info(f"No spatial out-of-fold rows found for {pollutant}.")
        return

    _, label, accent = POLLUTANTS[pollutant]
    lo = float(min(sub["y_true"].min(), sub["y_pred"].min()))
    hi = float(max(sub["y_true"].max(), sub["y_pred"].max()))

    pts = (
        alt.Chart(sub)
        .mark_circle(size=42, opacity=0.45, color=accent)
        .encode(
            x=alt.X("y_true:Q", title=f"Actual {label}", scale=alt.Scale(domain=[lo, hi])),
            y=alt.Y("y_pred:Q", title=f"Predicted {label} (Unseen Camera)", scale=alt.Scale(domain=[lo, hi])),
            tooltip=[
                alt.Tooltip("location_detail:N", title="Held-out Camera"),
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip("y_true:Q", title="Actual", format=".2f"),
                alt.Tooltip("y_pred:Q", title="Predicted", format=".2f"),
            ],
        )
    )

    diag = (
        alt.Chart(pd.DataFrame([{"v": lo}, {"v": hi}]))
        .mark_line(color="#A1A1AA", strokeDash=[5, 4], strokeWidth=1.5)
        .encode(x="v:Q", y="v:Q")
    )

    chart = (
        alt.layer(diag, pts)
        .properties(height=280)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")


def error_by_hour_chart(df, pollutant):
    if df is None or df.empty:
        st.info("Drop `error_by_hour.csv` into `data/` to view hourly error trends.")
        return

    sub = df[df["pollutant"] == pollutant].copy()
    if sub.empty:
        st.info(f"No hourly error data found for {pollutant}.")
        return

    _, label, accent = POLLUTANTS[pollutant]
    sub, hour_order = add_hour_label(sub)

    bars = (
        alt.Chart(sub)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=accent)
        .encode(
            x=alt.X("hour_label:O", sort=hour_order, title="Daytime Hour", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("mae:Q", title=f"MAE ({label.split(' ')[-1]})"),
            tooltip=[
                alt.Tooltip("hour_label:O", title="Hour"),
                alt.Tooltip("mae:Q", title="MAE", format=".3f"),
                alt.Tooltip("rmse:Q", title="RMSE", format=".3f"),
                alt.Tooltip("mean_bias:Q", title="Mean Bias", format="+.3f"),
            ],
        )
    )

    chart = (
        bars.properties(height=270)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")


def error_by_camera_chart(df, pollutant, top_n=10):
    if df is None or df.empty:
        st.info("Drop `error_by_camera.csv` into `data/` to view per-camera errors.")
        return

    sub = df[df["pollutant"] == pollutant].nlargest(top_n, "mae").copy()
    if sub.empty:
        st.info(f"No camera error data found for {pollutant}.")
        return

    _, label, accent = POLLUTANTS[pollutant]
    sub["cam_label"] = sub["location_detail"] + " (#" + sub["camera_id"].astype(str) + ")"

    chart = (
        alt.Chart(sub)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=accent)
        .encode(
            x=alt.X("mae:Q", title=f"MAE ({label.split(' ')[-1]})"),
            y=alt.Y("cam_label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            tooltip=[
                alt.Tooltip("location_detail:N", title="Camera"),
                alt.Tooltip("mae:Q", title="MAE", format=".3f"),
                alt.Tooltip("mean_actual:Q", title="Mean Actual", format=".2f"),
                alt.Tooltip("mean_bias:Q", title="Mean Bias", format="+.3f"),
            ],
        )
        .properties(height=270)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")
