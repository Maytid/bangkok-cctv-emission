import streamlit as st
import pandas as pd
import pydeck as pdk
import altair as alt

POLLUTANTS = {
    "NO2": ("no2", "NO2 (µg/m³)", "#F59E0B"),
    "CO": ("co", "CO (µg/m³)", "#EF4444"),
    "PM2.5": ("pm2_5", "PM2.5 (µg/m³)", "#A855F7"),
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
    return st.pydeck_chart(deck, width="stretch", on_select="rerun", selection_mode="single-object", key="bangkok_map")

def cam_chart(df, metric):
    if df is None or df.empty:
        st.info("No hourly data for this camera in the selected window.")
        return

    col = MAP_COLS.get(metric, "no2")
    h = df.groupby("hour", as_index=False)[[col]].mean()
    lo, hi = int(h["hour"].min()), int(h["hour"].max())
    xscale = alt.Scale(domain=[lo, hi], nice=False)

    line = (
        alt.Chart(h)
        .mark_line(color="#F59E0B", strokeWidth=2.4, point=True)
        .encode(
            x=alt.X("hour:Q", title="Hour", scale=xscale, axis=alt.Axis(tickMinStep=2, format="d")),
            y=alt.Y(f"{col}:Q", title=metric, axis=alt.Axis(titleColor="#F59E0B")),
            tooltip=[
                alt.Tooltip("hour:Q", title="Hour", format="d"),
                alt.Tooltip(f"{col}:Q", title=metric, format=".2f"),
            ],
        )
    )

    layers = []
    if hi >= 18:
        shade = alt.Chart(pd.DataFrame([{"s": 18, "e": hi}])).mark_rect(color="#71717A", opacity=0.18).encode(
            x=alt.X("s:Q", scale=xscale), x2="e:Q"
        )
        rule = alt.Chart(pd.DataFrame([{"x": 18}])).mark_rule(color="#A1A1AA", strokeDash=[4, 4], strokeWidth=1.5).encode(
            x=alt.X("x:Q", scale=xscale)
        )
        layers += [shade, rule]

    layers.append(line)

    chart = (
        alt.layer(*layers)
        .properties(height=200)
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
            rows.append({"Factor": name, "r": float(r), "Sign": "Positive" if r >= 0 else "Negative"})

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
            color=alt.Color("Sign:N", scale=alt.Scale(domain=["Positive", "Negative"], range=["#2DD4BF", "#F59E0B"]), legend=None),
            tooltip=["Factor:N", alt.Tooltip("r:Q", title="r", format="+.2f")],
        )
    )
    zero = alt.Chart(pd.DataFrame([{"x": 0}])).mark_rule(color="#52525B", strokeWidth=1).encode(x="x:Q")

    chart = (
        alt.layer(bars, zero)
        .properties(height=175)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")

    best = max(rows, key=lambda x: abs(x["r"]))
    st.caption(f"Strongest link: {best['Factor']} (r = {best['r']:+.2f})")

def hourly_chart(df, pollutant, stat):
    prefix, label, color = POLLUTANTS[pollutant]
    p_col = f"{prefix}_{stat}"
    v_col = f"avg_vehicles_{stat}"

    lo, hi = int(df["hour"].min()), int(df["hour"].max())
    xscale = alt.Scale(domain=[lo, hi], nice=False)

    base = alt.Chart(df).encode(
        x=alt.X("hour:Q", title="Hour", scale=xscale, axis=alt.Axis(tickMinStep=1, format="d"))
    )

    p_line = base.mark_line(color=color, strokeWidth=2.6, point=alt.OverlayMarkDef(color=color, size=55)).encode(
        y=alt.Y(f"{p_col}:Q", title=label, axis=alt.Axis(titleColor=color)),
        tooltip=[
            alt.Tooltip("hour:Q", title="Hour", format="d"),
            alt.Tooltip(f"{p_col}:Q", title=label, format=".2f"),
            alt.Tooltip(f"{v_col}:Q", title="Vehicles/Frame", format=".2f"),
        ],
    )

    v_line = base.mark_line(
        color="#2DD4BF", strokeWidth=2.4, strokeDash=[5, 4], point=alt.OverlayMarkDef(color="#2DD4BF", shape="square", size=50)
    ).encode(
        y=alt.Y(f"{v_col}:Q", title="Vehicles / Frame", axis=alt.Axis(titleColor="#2DD4BF")),
        tooltip=[
            alt.Tooltip("hour:Q", title="Hour", format="d"),
            alt.Tooltip(f"{v_col}:Q", title="Vehicles/Frame", format=".2f"),
            alt.Tooltip(f"{p_col}:Q", title=label, format=".2f"),
        ],
    )

    layers = []
    if hi >= 18:
        shade = alt.Chart(pd.DataFrame([{"s": 18, "e": hi}])).mark_rect(color="#71717A", opacity=0.18).encode(
            x=alt.X("s:Q", scale=xscale), x2="e:Q"
        )
        rule = alt.Chart(pd.DataFrame([{"x": 18}])).mark_rule(color="#A1A1AA", strokeDash=[4, 4], strokeWidth=1.5).encode(
            x=alt.X("x:Q", scale=xscale)
        )
        layers += [shade, rule]

    layers += [p_line, v_line]

    chart = (
        alt.layer(*layers)
        .resolve_scale(y="independent")
        .properties(height=300)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")

def rain_chart(df, stat):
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
            rows.append({"Condition": cond, "Metric": name, "Value": float(r[c])})

    chart = (
        alt.Chart(pd.DataFrame(rows))
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width=36)
        .encode(
            x=alt.X("Condition:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Value:Q", title=None),
            color=alt.Color("Condition:N", scale=alt.Scale(domain=["Dry", "Rain"], range=["#6366F1", "#F59E0B"])),
            tooltip=["Metric", "Condition", alt.Tooltip("Value:Q", format=".2f")],
        )
        .properties(width=170, height=115)
        .facet(facet=alt.Facet("Metric:N", header=alt.Header(labelColor="#D4D4D8", title=None)), columns=2, spacing={"row": 18, "column": 24})
        .resolve_scale(y="independent")
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
        .configure_legend(orient="bottom", labelColor="#D4D4D8", title=None)
    )
    st.altair_chart(chart, width="stretch")

def scatter_chart(df, pollutant, stat):
    prefix, label, color = POLLUTANTS[pollutant]
    p_col = f"{prefix}_{stat}"
    v_col = f"avg_vehicles_{stat}"

    d = df.copy()
    d["Period"] = d["hour"].apply(lambda h: "Daytime (6 AM–5 PM)" if h < 18 else "After 6 PM (Dark)")
    day = d[d["hour"] < 18]

    pts = alt.Chart(d).mark_circle(size=85, opacity=0.9).encode(
        x=alt.X(f"{v_col}:Q", title="Vehicles / Frame", scale=alt.Scale(zero=False)),
        y=alt.Y(f"{p_col}:Q", title=label, scale=alt.Scale(zero=False)),
        color=alt.Color("Period:N", scale=alt.Scale(domain=["Daytime (6 AM–5 PM)", "After 6 PM (Dark)"], range=[color, "#71717A"])),
        tooltip=[
            alt.Tooltip("hour:Q", title="Hour", format="d"),
            "Period",
            alt.Tooltip(f"{v_col}:Q", title="Vehicles/Frame", format=".2f"),
            alt.Tooltip(f"{p_col}:Q", title=label, format=".2f"),
        ],
    )

    layers = [pts]
    if len(day) >= 2:
        trend = alt.Chart(day).transform_regression(v_col, p_col).mark_line(color=color, strokeWidth=2.2).encode(
            x=f"{v_col}:Q", y=f"{p_col}:Q"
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
    r_col = f"rain_mm_{stat}"
    w_col = f"wind_speed_kmh_{stat}"

    base = alt.Chart(df).encode(x=alt.X("hour:O", title="Hour"))
    bars = base.mark_bar(color="#38BDF8", opacity=0.45, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        y=alt.Y(f"{r_col}:Q", title="Rain (mm)", axis=alt.Axis(titleColor="#38BDF8")),
        tooltip=["hour", alt.Tooltip(f"{r_col}:Q", title="Rain (mm)", format=".2f")],
    )
    line = base.mark_line(color="#F59E0B", strokeWidth=2.5, point=True).encode(
        y=alt.Y(f"{w_col}:Q", title="Wind (km/h)", axis=alt.Axis(titleColor="#F59E0B")),
        tooltip=["hour", alt.Tooltip(f"{w_col}:Q", title="Wind (km/h)", format=".2f")],
    )

    chart = (
        alt.layer(bars, line)
        .resolve_scale(y="independent")
        .properties(height=280)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")

def heatmap_chart(df, pollutant, top_n=12):
    if df is None or df.empty:
        st.info("No camera data for this time window.")
        return

    prefix, label, _ = POLLUTANTS[pollutant]
    top_ids = df.groupby("camera_id")[prefix].mean().nlargest(top_n).index
    sub = df[df["camera_id"].isin(top_ids)].copy()
    sub["cam_label"] = sub["location_detail"] + " (#" + sub["camera_id"].astype(str) + ")"
    grid = sub.groupby(["cam_label", "hour"], as_index=False)[prefix].mean()
    order = sub.groupby("cam_label")[prefix].mean().sort_values(ascending=False).index.tolist()

    chart = (
        alt.Chart(grid)
        .mark_rect(cornerRadius=2)
        .encode(
            x=alt.X("hour:O", title="Hour", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("cam_label:N", sort=order, title=None, axis=alt.Axis(labelLimit=180)),
            color=alt.Color(f"{prefix}:Q", title=label, scale=alt.Scale(scheme="inferno")),
            tooltip=[
                alt.Tooltip("cam_label:N", title="Camera"),
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip(f"{prefix}:Q", title=label, format=".2f"),
            ],
        )
        .properties(height=max(260, top_n * 22))
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
        .configure_legend(labelColor="#D4D4D8", titleColor="#A1A1AA")
    )
    st.altair_chart(chart, width="stretch")

def compare_chart(df, id_a, id_b, name_a, name_b, pollutant):
    if df is None or df.empty:
        st.info("No camera data for this time window.")
        return

    prefix, label, _ = POLLUTANTS[pollutant]
    sub = df[df["camera_id"].isin([id_a, id_b])].copy()
    if sub.empty:
        st.info("No hourly data for the selected cameras.")
        return

    names = {id_a: name_a, id_b: name_b}
    sub["Camera"] = sub["camera_id"].map(names)
    h = sub.groupby(["Camera", "hour"], as_index=False)[prefix].mean()

    lo, hi = int(h["hour"].min()), int(h["hour"].max())
    xscale = alt.Scale(domain=[lo, hi], nice=False)

    lines = (
        alt.Chart(h)
        .mark_line(strokeWidth=2.5, point=True)
        .encode(
            x=alt.X("hour:Q", title="Hour", scale=xscale, axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y(f"{prefix}:Q", title=label),
            color=alt.Color("Camera:N", scale=alt.Scale(range=["#F59E0B", "#2DD4BF"])),
            tooltip=[
                "Camera:N",
                alt.Tooltip("hour:Q", title="Hour", format="d"),
                alt.Tooltip(f"{prefix}:Q", title=label, format=".2f"),
            ],
        )
    )

    layers = []
    if hi >= 18:
        shade = alt.Chart(pd.DataFrame([{"s": 18, "e": hi}])).mark_rect(color="#71717A", opacity=0.18).encode(
            x=alt.X("s:Q", scale=xscale), x2="e:Q"
        )
        rule = alt.Chart(pd.DataFrame([{"x": 18}])).mark_rule(color="#A1A1AA", strokeDash=[4, 4], strokeWidth=1.5).encode(
            x=alt.X("x:Q", scale=xscale)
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

def day_hour_chart(df, pollutant, stat):
    if df is None or df.empty or "date" not in df.columns:
        st.info("No daily data for this time window.")
        return

    prefix, label, _ = POLLUTANTS[pollutant]
    d = df.copy()
    d["dt"] = pd.to_datetime(d["date"])
    d["day_str"] = d["dt"].dt.strftime("%a %d %b")
    day_order = d.sort_values("dt")["day_str"].drop_duplicates().tolist()
    grid = d.groupby(["day_str", "hour"], as_index=False)[prefix].agg(stat)

    chart = (
        alt.Chart(grid)
        .mark_rect(cornerRadius=2)
        .encode(
            x=alt.X("hour:O", title="Hour", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("day_str:N", sort=day_order, title=None),
            color=alt.Color(f"{prefix}:Q", title=label, scale=alt.Scale(scheme="inferno")),
            tooltip=[
                alt.Tooltip("day_str:N", title="Day"),
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip(f"{prefix}:Q", title=label, format=".2f"),
            ],
        )
        .properties(height=260)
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

    grouped = df.groupby("is_rush_hour", as_index=False)[["no2", "co", "pm2_5", "avg_vehicles"]].agg(stat)
    rows = []
    for _, r in grouped.iterrows():
        period = "Rush Hour" if bool(r["is_rush_hour"]) else "Off-Peak"
        for name, c in cols:
            rows.append({"Period": period, "Metric": name, "Value": float(r[c])})

    chart = (
        alt.Chart(pd.DataFrame(rows))
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width=36)
        .encode(
            x=alt.X("Period:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Value:Q", title=None),
            color=alt.Color("Period:N", scale=alt.Scale(domain=["Off-Peak", "Rush Hour"], range=["#6366F1", "#F59E0B"])),
            tooltip=["Metric", "Period", alt.Tooltip("Value:Q", format=".2f")],
        )
        .properties(width=170, height=110)
        .facet(facet=alt.Facet("Metric:N", header=alt.Header(labelColor="#D4D4D8", title=None)), columns=2, spacing={"row": 18, "column": 24})
        .resolve_scale(y="independent")
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#27272A", labelColor="#A1A1AA")
        .configure_legend(orient="bottom", labelColor="#D4D4D8", title=None)
    )
    st.altair_chart(chart, width="stretch")