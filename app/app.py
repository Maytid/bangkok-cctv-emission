import datetime
from pathlib import Path
import pandas as pd
import streamlit as st

from utils.data_loader import get_data, get_prediction_data, get_trained_models
from utils.charts import (
    MAP_COLS,
    resolve_target,
    show_map,
    cam_chart,
    cam_corr_chart,
    peak_hour_chart,
    top_roads_chart,
    best_time_chart,
    corr_matrix_chart,
    confidence_hour_chart,
    hourly_chart,
    rain_chart,
    scatter_chart,
    weather_chart,
    heatmap_chart,
    compare_chart,
    day_hour_chart,
    rush_chart,
    camera_clusters_chart,
    traffic_lag_chart,
    feature_importance_chart,
    baseline_comparison_chart,
    spatial_actual_vs_pred_chart,
    error_by_hour_chart,
    error_by_camera_chart,
)

st.set_page_config(page_title="Bangkok Traffic & Emissions", layout="wide")

css = (Path(__file__).parent / "assets/styles.css").read_text()
st.html(f"<style>{css}</style>")

df_hour, df_rain, df_all = get_data()
pred_data = get_prediction_data()
df_imp = pred_data["feat_imp"]
df_models = pred_data["model_sum"]
df_base = pred_data["baseline_cmp"]
df_split = pred_data["split_sum"]
df_spatial = pred_data["spatial_metrics"]
df_spatial_oof = pred_data["spatial_oof"]
df_err_hr = pred_data["err_hour"]
df_err_cam = pred_data["err_cam"]
trained_models = get_trained_models()

if df_all is None:
    st.warning("Drop `master.csv` into the `data/` folder to load the dashboard.")
    st.stop()

df = df_all.copy()
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"])

cams = (
    df[["camera_id", "location_detail"]]
    .drop_duplicates()
    .sort_values("location_detail")
)
cam_map = {
    f"{r.location_detail} (Cam #{r.camera_id})": int(r.camera_id)
    for r in cams.itertuples(index=False)
}
id_map = {v: k for k, v in cam_map.items()}

TARGET_TO_MAP_METRIC = {
    "NO2": "NO2 (µg/m³)",
    "CO": "CO (µg/m³)",
    "PM2.5": "PM2.5 (µg/m³)",
    "Vehicles": "Vehicles / Frame",
}


def diff_pct(a, b, suffix=""):
    if pd.isna(a) or pd.isna(b) or b == 0:
        return None
    tail = f" {suffix}" if suffix else ""
    return f"{((a - b) / b * 100):+.1f}%{tail}"


def build_hourly_summary(frame, stat):
    cols = [
        c
        for c in ["no2", "co", "pm2_5", "avg_vehicles", "rain_mm", "wind_speed_kmh"]
        if c in frame.columns
    ]
    if frame.empty or not cols:
        return pd.DataFrame()
    grouped = frame.groupby("hour", as_index=False)[cols].agg(stat)
    return grouped.rename(columns={c: f"{c}_{stat}" for c in cols})


def build_rain_summary(frame, stat):
    if frame.empty:
        return pd.DataFrame()
    d = frame.copy()
    d["raining"] = (
        d["is_raining"].astype(bool) if "is_raining" in d.columns else d["rain_mm"] > 0
    )
    cols = [c for c in ["no2", "co", "pm2_5", "avg_vehicles"] if c in d.columns]
    grouped = d.groupby("raining", as_index=False)[cols].agg(stat)
    return grouped.rename(columns={c: f"{c}_{stat}" for c in cols})


def daily_pattern_stats(frame):
    peak_window = "—"
    h = frame.groupby("hour", as_index=False)["avg_vehicles"].mean().sort_values("hour")
    if len(h) >= 3:
        vals = dict(zip(h["hour"].astype(int), h["avg_vehicles"]))
        best_s, best_v = None, -1.0
        for hr in vals:
            if (hr + 1) in vals and (hr + 2) in vals:
                avg3 = (vals[hr] + vals[hr + 1] + vals[hr + 2]) / 3.0
                if avg3 > best_v:
                    best_v = avg3
                    best_s = hr
        if best_s is not None:
            peak_window = f"{best_s:02d}:00–{best_s + 2:02d}:00"

    lift_val = "—"
    lift_sub = None
    if "is_rush_hour" in frame.columns and frame["is_rush_hour"].nunique() >= 2:
        r_no2 = frame[frame["is_rush_hour"].astype(bool)]["no2"].mean()
        o_no2 = frame[~frame["is_rush_hour"].astype(bool)]["no2"].mean()
        if pd.notna(r_no2) and pd.notna(o_no2) and o_no2 > 0:
            lift_val = f"{((r_no2 - o_no2) / o_no2 * 100):+.1f}%"
            lift_sub = "NO2 surge"

    repeat_val = "—"
    if "date" in frame.columns:
        dh = frame.groupby(["date", "hour"], as_index=False)["avg_vehicles"].mean()
        prev = dh.copy()
        prev["date"] = prev["date"] + pd.Timedelta(days=1)
        merged = dh.merge(prev, on=["date", "hour"], suffixes=("_cur", "_prev"))
        if len(merged) >= 3:
            r = merged["avg_vehicles_cur"].corr(merged["avg_vehicles_prev"])
            if pd.notna(r):
                repeat_val = f"r = {r:.2f}"

    return peak_window, lift_val, lift_sub, repeat_val


def slot_box(title, subtitle, height=260):
    st.html(
        f"""
        <div class="slot-box" style="height:{height}px;">
            <div class="slot-title">{title}</div>
            <div class="slot-sub">{subtitle}</div>
        </div>
        """
    )


def report_note(text, label="Report Note · Placeholder"):
    st.html(
        f"""
        <div class="report-note">
            <div class="rn-label">{label}</div>
            <div class="rn-text">{text}</div>
        </div>
        """
    )


st.sidebar.title("Traffic & Air Quality")

if "active_page" not in st.session_state:
    st.session_state.active_page = "Overview"

for opt in ["Overview", "Map", "Data Insights", "Prediction"]:
    btn_type = "primary" if st.session_state.active_page == opt else "secondary"
    if st.sidebar.button(
        opt, key=f"nav_{opt}", use_container_width=True, type=btn_type
    ):
        st.session_state.active_page = opt
        st.rerun()

page = st.session_state.active_page

if page in ["Overview", "Map"]:
    st.sidebar.divider()
    st.sidebar.subheader("Filters")

    target_label = st.sidebar.selectbox(
        "Target Variable", ["NO2", "CO", "PM2.5", "Vehicles"]
    )
    agg_method = st.sidebar.selectbox("Aggregation Statistic", ["Mean", "Median"])
    stat = agg_method.lower()

    hour_range = st.sidebar.slider(
        "Time Window", min_value=6, max_value=20, value=(6, 20), format="%d:00"
    )

    date_range = None
    if "date" in df.columns:
        data_year = int(df["date"].dt.year.mode()[0])
        default_start = datetime.date(data_year, 8, 25)
        default_end = datetime.date(data_year, 8, 31)
        min_d = df["date"].min().date()
        max_d = df["date"].max().date()
        start_val = max(min_d, min(default_start, max_d))
        end_val = max(min_d, min(default_end, max_d))
        date_range = st.sidebar.date_input(
            "Date Range", value=(start_val, end_val), min_value=min_d, max_value=max_d
        )

    day_type = st.sidebar.selectbox("Day Type", ["All", "Weekday", "Weekend"])
    weather_type = st.sidebar.selectbox("Weather", ["All", "Rain", "Normal"])

    filtered_df = df[
        (df["hour"] >= hour_range[0]) & (df["hour"] <= hour_range[1])
    ].copy()

    if (
        "date" in filtered_df.columns
        and isinstance(date_range, tuple)
        and len(date_range) == 2
    ):
        filtered_df = filtered_df[
            (filtered_df["date"].dt.date >= date_range[0])
            & (filtered_df["date"].dt.date <= date_range[1])
        ]

    if "is_weekday" in filtered_df.columns:
        if day_type == "Weekday":
            filtered_df = filtered_df[filtered_df["is_weekday"].astype(bool)]
        elif day_type == "Weekend":
            filtered_df = filtered_df[~filtered_df["is_weekday"].astype(bool)]

    if weather_type == "Rain":
        filtered_df = (
            filtered_df[filtered_df["is_raining"].astype(bool)]
            if "is_raining" in filtered_df.columns
            else filtered_df[filtered_df["rain_mm"] > 0]
        )
    elif weather_type == "Normal":
        filtered_df = (
            filtered_df[~filtered_df["is_raining"].astype(bool)]
            if "is_raining" in filtered_df.columns
            else filtered_df[filtered_df["rain_mm"] == 0]
        )


if page == "Overview":
    target_col, target_unit_label, _ = resolve_target(df, target_label)

    st.title("Overview")

    if filtered_df.empty:
        stat_val = 0.0
        active_cams = 0
        avg_conf = 0.0
    else:
        stat_val = float(filtered_df[target_col].agg(stat))
        active_cams = int(filtered_df["camera_id"].nunique())
        avg_conf = (
            float(filtered_df["mean_conf"].mean())
            if "mean_conf" in filtered_df.columns
            else 0.0
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{agg_method} {target_label}", f"{stat_val:,.2f}", border=True)
    m2.metric("Total Data Points", f"{len(filtered_df):,}", border=True)
    m3.metric("Active Cameras", f"{active_cams:,}", border=True)
    m4.metric("Avg Detection Confidence", f"{avg_conf:.1%}", border=True)

    report_note(
        "Placeholder for overview summary: introduce the Bangkok BMA camera dataset, Air4Thai pollutant tracking, Open-Meteo weather inputs, and the headline trend for the selected metric.",
        label="Executive Summary · Placeholder",
    )

    st.divider()

    st.subheader(f"{target_label} Temporal Heatmap")
    with st.container(border=True):
        ht1, ht2 = st.tabs(["Day × Hour", "Top Cameras × Hour"])
        with ht1:
            day_hour_chart(filtered_df, target_label, stat)
        with ht2:
            top_n = st.slider("Cameras to show", 5, 25, 12, key="overview_hm_n")
            heatmap_chart(filtered_df, target_label, top_n)
    report_note(
        "Placeholder: summarize day-of-week and time-of-day hotspots visible in the heatmap."
    )

    st.subheader(f"When is {target_label} the highest?")
    with st.container(border=True):
        peak_hour_chart(filtered_df, target_label, stat)
    report_note(
        "Placeholder: explain peak morning/evening windows and weekday vs. weekend differences."
    )

    st.subheader(f"Which road is {target_label} the highest?")
    with st.container(border=True):
        top_roads_chart(filtered_df, target_label, stat, top_n=10)
    report_note(
        "Placeholder: discuss why the top-ranked roads experience persistent congestion or emissions."
    )

    st.subheader(f"Best time to travel (lowest {target_label})")
    with st.container(border=True):
        bt_cam = st.selectbox(
            "Select road",
            ["All Bangkok Cameras (Citywide)"] + list(cam_map.keys()),
            key="bt_cam",
        )
        bt_df = (
            filtered_df
            if bt_cam == "All Bangkok Cameras (Citywide)"
            else filtered_df[filtered_df["camera_id"] == cam_map[bt_cam]]
        )
        res = best_time_chart(bt_df, target_label, stat)
        if res is not None:
            best_hr, best_val, worst_hr, worst_val, drop_pct = res
            b1, b2, b3 = st.columns(3)
            b1.metric(
                "Best Hour",
                f"{best_hr:02d}:00",
                delta=f"{best_val:.2f}",
                delta_color="off",
                border=True,
            )
            b2.metric(
                "Worst Hour",
                f"{worst_hr:02d}:00",
                delta=f"{worst_val:.2f}",
                delta_color="off",
                border=True,
            )
            b3.metric("Lowest vs. Peak", f"-{drop_pct:.1f}%", border=True)
    report_note(
        "Placeholder: summarize practical commuter takeaway for avoiding peak pollution or traffic."
    )

    with st.expander("Inspect Filtered Dataset"):
        st.dataframe(filtered_df, hide_index=True, width="stretch", height=280)


elif page == "Map":
    st.title("Map")

    metric = TARGET_TO_MAP_METRIC[target_label]
    col_name = MAP_COLS[metric]

    no_cam = "None (show top list)"
    if "layer_ver" not in st.session_state:
        st.session_state["layer_ver"] = 0
    if "cam_choice" not in st.session_state:
        st.session_state["cam_choice"] = no_cam
    if "prev_map_id" not in st.session_state:
        st.session_state["prev_map_id"] = None

    layer_id = f"cameras_{st.session_state['layer_ver']}"
    mstate = st.session_state.get("bangkok_map", {})
    objs = (
        mstate.get("selection", {}).get("objects", {}).get(layer_id, [])
        if isinstance(mstate, dict)
        else []
    )
    clicked_id = int(objs[0]["camera_id"]) if objs else None

    if clicked_id != st.session_state["prev_map_id"]:
        st.session_state["cam_choice"] = id_map.get(clicked_id, no_cam)
        st.session_state["prev_map_id"] = clicked_id

    def reset_map_click():
        if st.session_state["prev_map_id"] is not None:
            st.session_state["layer_ver"] += 1
            st.session_state["prev_map_id"] = None

    cam_choice = st.selectbox(
        "Pick a camera",
        [no_cam] + list(cam_map.keys()),
        key="cam_choice",
        on_change=reset_map_click,
    )

    agg_cols = [
        c
        for c in ["no2", "co", "pm2_5", "avg_vehicles", "mean_conf"]
        if c in filtered_df.columns
    ]
    agg = filtered_df.groupby(
        ["camera_id", "location_detail", "latitude", "longitude", "elevation_m"],
        as_index=False,
    )[agg_cols].agg(stat)

    picked = None
    picked_id = None
    if cam_choice != no_cam and not agg.empty:
        cid = cam_map[cam_choice]
        m = agg[agg["camera_id"] == cid]
        if not m.empty:
            picked = m.iloc[0].to_dict()
            picked_id = cid

    left, right = st.columns([2.1, 1.1])
    with left:
        with st.container(border=True, height=580):
            st.caption(
                f"Bangkok cameras · {metric} — click a dot or pick one above ({weather_type}, {day_type}, {agg_method})"
            )
            show_map(agg, metric, picked_id, layer_id)

    with right:
        with st.container(border=True, height=580):
            if cam_choice != no_cam and picked is None:
                st.info("No data for this camera with the current filters.")
            elif picked is not None:
                cid = picked["camera_id"]
                rows = filtered_df[filtered_df["camera_id"] == cid]

                st.caption(f"Camera #{cid}")
                st.subheader(picked["location_detail"])
                meta_txt = f"Elevation: {picked['elevation_m']:.1f} m · {len(rows)} hours logged"
                if "mean_conf" in picked:
                    meta_txt += f" · YOLO conf: {picked['mean_conf']:.2f}"
                st.caption(meta_txt)

                s1, s2 = st.columns(2)
                if col_name == "avg_vehicles":
                    s1.metric("NO2 (µg/m³)", f"{picked['no2']:.2f}", border=True)
                elif col_name == "co":
                    s1.metric(metric, f"{picked[col_name]:.1f}", border=True)
                else:
                    s1.metric(metric, f"{picked[col_name]:.2f}", border=True)
                s2.metric(
                    "Vehicles / Frame", f"{picked['avg_vehicles']:.2f}", border=True
                )

                ct1, ct2 = st.tabs(["Hourly", "Correlations"])
                with ct1:
                    cam_chart(rows, metric)
                with ct2:
                    cam_corr_chart(rows, metric)
            else:
                st.caption(f"Highest {metric}")
                if agg.empty:
                    st.info("No camera data for the current filters.")
                elif col_name == "avg_vehicles":
                    top = agg[
                        ["location_detail", "avg_vehicles", "no2", "elevation_m"]
                    ].sort_values(by="avg_vehicles", ascending=False)
                    top.columns = ["Location", "Vehicles", "NO2 (µg/m³)", "Elev (m)"]
                    st.dataframe(top, hide_index=True, width="stretch", height=505)
                else:
                    top = agg[
                        ["location_detail", col_name, "avg_vehicles", "elevation_m"]
                    ].sort_values(by=col_name, ascending=False)
                    top.columns = ["Location", metric, "Vehicles", "Elev (m)"]
                    st.dataframe(top, hide_index=True, width="stretch", height=505)

    report_note(
        "Placeholder: summarize spatial hotspots across Bangkok, key high-emission corridors, and notable camera-level correlations."
    )


elif page == "Data Insights":
    st.title("Interesting Insights")

    ins_stat = "mean"
    hour_summary = (
        df_hour if df_hour is not None else build_hourly_summary(df, ins_stat)
    )
    rain_summary = df_rain if df_rain is not None else build_rain_summary(df, ins_stat)

    st.subheader("Do roads have a daily pattern?")
    with st.container(border=True):
        peak_win, lift_val, lift_sub, repeat_val = daily_pattern_stats(df)
        dp1, dp2, dp3 = st.columns(3)
        dp1.metric("Peak Hour Window", peak_win, border=True)
        dp2.metric(
            "Rush vs. Off-Peak Lift",
            lift_val,
            delta=lift_sub,
            delta_color="off",
            border=True,
        )
        dp3.metric(
            "24-Hour Repeatability",
            repeat_val,
            delta="Daily cycle",
            delta_color="off",
            border=True,
        )

        pt1, pt2, pt3 = st.tabs(
            ["Camera Clusters", "Rush Hour vs. Off-Peak", "Compare Two Cameras"]
        )
        with pt1:
            n_clust = st.slider("Number of Clusters", 2, 5, 3, key="ins_k_clusters")
            camera_clusters_chart(df, n_clusters=n_clust)
        with pt2:
            _, mid, _ = st.columns([1, 1.15, 1])
            with mid:
                rush_chart(df, ins_stat)
        with pt3:
            cam_names = list(cam_map.keys())
            p1, p2, p3 = st.columns([1.2, 1.2, 0.8])
            with p1:
                cam_a = st.selectbox("Camera A", cam_names, index=0, key="ins_cam_a")
            with p2:
                cam_b = st.selectbox(
                    "Camera B",
                    cam_names,
                    index=1 if len(cam_names) > 1 else 0,
                    key="ins_cam_b",
                )
            with p3:
                cmp_target = st.selectbox(
                    "Metric", ["NO2", "CO", "PM2.5", "Vehicles"], key="cmp_target"
                )
            compare_chart(df, cam_map[cam_a], cam_map[cam_b], cam_a, cam_b, cmp_target)
    report_note(
        "Placeholder: explain distinct daily road rhythms (e.g., busy vs. non-busy corridors, rush-hour surges)."
    )

    st.subheader("How long does it take for traffic to show up as pollution?")
    with st.container(border=True):
        max_lag = st.slider("Max Lag Window (Hours)", 3, 12, 6, key="ins_max_lag")
        traffic_lag_chart(df, max_lag=max_lag)
    report_note(
        "Placeholder: document the observed lag in hours between peak vehicle counts and peak NO2, CO, or PM2.5."
    )

    st.subheader("Does rain have any effect?")
    with st.container(border=True):
        if rain_summary is not None and len(rain_summary) >= 2:
            dry = rain_summary[rain_summary["raining"] == False].iloc[0]
            wet = rain_summary[rain_summary["raining"] == True].iloc[0]
            rc1, rc2, rc3, rc4 = st.columns(4)
            rc1.metric(
                "Vehicles (Rain)",
                f"{wet[f'avg_vehicles_{ins_stat}']:.2f}",
                delta=diff_pct(
                    wet[f"avg_vehicles_{ins_stat}"], dry[f"avg_vehicles_{ins_stat}"]
                ),
                delta_color="inverse",
                border=True,
            )
            rc2.metric(
                "NO2 (Rain)",
                f"{wet[f'no2_{ins_stat}']:.2f}",
                delta=diff_pct(wet[f"no2_{ins_stat}"], dry[f"no2_{ins_stat}"]),
                delta_color="inverse",
                border=True,
            )
            rc3.metric(
                "CO (Rain)",
                f"{wet[f'co_{ins_stat}']:.1f}",
                delta=diff_pct(wet[f"co_{ins_stat}"], dry[f"co_{ins_stat}"]),
                delta_color="inverse",
                border=True,
            )
            rc4.metric(
                "PM2.5 (Rain)",
                f"{wet[f'pm2_5_{ins_stat}']:.2f}",
                delta=diff_pct(wet[f"pm2_5_{ins_stat}"], dry[f"pm2_5_{ins_stat}"]),
                delta_color="inverse",
                border=True,
            )

        wl, wr = st.columns(2)
        with wl:
            st.caption("Dry vs. Rain (Mean)")
            rain_chart(rain_summary, ins_stat)
        with wr:
            st.caption("Hourly Rain & Wind (Mean)")
            weather_chart(hour_summary, ins_stat)
    report_note(
        "Placeholder: discuss whether rainfall washes out particulates or worsens road congestion and emissions."
    )

    st.subheader("What actually drives each pollutant the most?")
    with st.container(border=True):
        dl, dr = st.columns(2)
        with dl:
            st.caption("Citywide Feature Correlation Matrix")
            corr_matrix_chart(df)
        with dr:
            st.caption("Daytime Traffic vs. NO2 (Mean)")
            scatter_chart(hour_summary, "NO2", ins_stat)
    report_note(
        "Placeholder: compare the relative influence of traffic volume, wind speed, rain, and elevation across pollutants."
    )

    st.subheader("Why do night time drop car count but pollution still rise?")
    with st.container(border=True):
        nc_sel, _ = st.columns([1.1, 2.0])
        with nc_sel:
            night_pollutant = (
                st.segmented_control(
                    "Pollutant",
                    ["NO2", "CO", "PM2.5"],
                    default="NO2",
                    key="night_pollutant",
                )
                or "NO2"
            )
        nl, nr = st.columns([1.25, 1])
        with nl:
            st.caption(f"Hourly {night_pollutant} vs. Detected Vehicles (Mean)")
            hourly_chart(hour_summary, night_pollutant, ins_stat)
        with nr:
            st.caption("Average YOLO Detection Confidence by Hour")
            confidence_hour_chart(df)
        if "mean_conf" in df.columns and "is_night" in df.columns:
            day_c = df[~df["is_night"].astype(bool)]["mean_conf"].mean()
            night_c = df[df["is_night"].astype(bool)]["mean_conf"].mean()
            st.caption(
                f"After 18:00 (shaded): YOLO average confidence drops from {day_c:.3f} (daytime) to {night_c:.3f} (night), undercounting vehicles even while evening emissions climb."
            )
    report_note(
        "Placeholder: explain low-light camera glare/under-detection bias and evening atmospheric boundary-layer trapping."
    )


elif page == "Prediction":
    st.title("Prediction")

    # 1. Prediction Model
    st.subheader("Prediction Model")
    with st.container(border=True):
        if df_models is not None and not df_models.empty:
            st.caption(
                "Tuned Model Specifications (`TransformedTargetRegressor(log/exp)` + `HistGradientBoostingRegressor`, Optuna 150-trial CV)"
            )
            cols = [
                "pollutant",
                "learning_rate",
                "max_iter",
                "max_leaf_nodes",
                "min_samples_leaf",
                "mae_original_units",
            ]
            col_names = [
                "Target",
                "Learning Rate",
                "Max Iter",
                "Max Leaf Nodes",
                "Min Samples/Leaf",
                "CV MAE (µg/m³)",
            ]
            if {"best_trial", "n_trials"}.issubset(df_models.columns):
                disp = df_models[cols].copy()
                disp.insert(
                    1,
                    "Best Trial",
                    df_models["best_trial"].astype(int).astype(str)
                    + " / "
                    + df_models["n_trials"].astype(int).astype(str),
                )
                disp.columns = [col_names[0], "Best Trial"] + col_names[1:]
            else:
                disp = df_models[cols].copy()
                disp.columns = col_names
            disp["Learning Rate"] = disp["Learning Rate"].map(lambda x: f"{x:.5f}")
            disp["CV MAE (µg/m³)"] = disp["CV MAE (µg/m³)"].map(lambda x: f"{x:.4f}")
            st.dataframe(disp, hide_index=True, use_container_width=True)

        if df_split is not None and not df_split.empty:
            srow = df_split.iloc[0]
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Daytime Training Rows", f"{int(srow['n_rows']):,}", border=True)
            sc2.metric("Active Cameras", f"{int(srow['n_cameras'])}", border=True)
            sc3.metric("Logged Days", f"{int(srow['n_dates'])}", border=True)
            sc4.metric(
                "Daytime Window",
                f"{int(srow['hour_min']):02d}:00–{int(srow['hour_max']):02d}:00",
                delta="Night excluded",
                delta_color="off",
                border=True,
            )

        st.divider()
        st.caption("Interactive Scenario Simulator (Live Inference via `models.pkl`)")
        if trained_models is not None:
            cam_geo = (
                df[["camera_id", "location_detail", "latitude", "longitude"]]
                .drop_duplicates("camera_id")
                .set_index("camera_id")
            )
            sim_c1, sim_c2, sim_c3, sim_c4 = st.columns([1.4, 1.0, 1.0, 1.0])
            with sim_c1:
                sim_cam_label = st.selectbox(
                    "Road / Camera Location", list(cam_map.keys()), key="sim_cam"
                )
                sim_cid = cam_map[sim_cam_label]
                sim_lat = float(cam_geo.loc[sim_cid, "latitude"])
                sim_lon = float(cam_geo.loc[sim_cid, "longitude"])
            with sim_c2:
                sim_hour = st.slider("Daytime Hour", 6, 17, 8, format="%d:00", key="sim_hr")
                default_rush = sim_hour in [7, 8, 9, 16, 17]
                sim_rush = st.checkbox("Rush Hour", value=default_rush, key="sim_rush")
            with sim_c3:
                sim_veh = st.slider(
                    "Vehicles / Frame",
                    0.0,
                    float(max(30.0, df["avg_vehicles"].quantile(0.99))),
                    float(df["avg_vehicles"].median()),
                    step=0.5,
                    key="sim_veh",
                )
                sim_conf = st.slider("YOLO Confidence", 0.30, 0.95, 0.72, step=0.01, key="sim_conf")
            with sim_c4:
                sim_wind = st.slider(
                    "Wind Speed (km/h)",
                    0.0,
                    float(max(25.0, df["wind_speed_kmh"].max())),
                    float(df["wind_speed_kmh"].median()),
                    step=0.5,
                    key="sim_wind",
                )
                sim_rain = st.slider(
                    "Rain (mm)",
                    0.0,
                    float(max(10.0, df["rain_mm"].max())),
                    0.0,
                    step=0.1,
                    key="sim_rain",
                )

            feat_row = pd.DataFrame(
                [
                    {
                        "avg_vehicles": sim_veh,
                        "rain_mm": sim_rain,
                        "mean_conf": sim_conf,
                        "wind_speed_kmh": sim_wind,
                        "latitude": sim_lat,
                        "longitude": sim_lon,
                        "hour": sim_hour,
                        "is_rush_hour": int(sim_rush),
                    }
                ]
            )
            p_no2 = float(trained_models["no2"].predict(feat_row)[0])
            p_co = float(trained_models["co"].predict(feat_row)[0])
            p_pm25 = float(trained_models["pm2_5"].predict(feat_row)[0])

            pm1, pm2, pm3 = st.columns(3)
            pm1.metric(
                "Predicted NO2",
                f"{p_no2:.2f} µg/m³",
                delta=f"{p_no2 - df['no2'].mean():+.2f} vs. city mean",
                delta_color="inverse",
                border=True,
            )
            pm2.metric(
                "Predicted CO",
                f"{p_co:.1f} µg/m³",
                delta=f"{p_co - df['co'].mean():+.1f} vs. city mean",
                delta_color="inverse",
                border=True,
            )
            pm3.metric(
                "Predicted PM2.5",
                f"{p_pm25:.2f} µg/m³",
                delta=f"{p_pm25 - df['pm2_5'].mean():+.2f} vs. city mean",
                delta_color="inverse",
                border=True,
            )
        else:
            st.info(
                "Drop `models.pkl` into `data/` (or the project root) to enable live scenario predictions."
            )
    report_note(
        "Each pollutant (PM2.5, NO2, CO) is modeled separately using a log-transformed HistGradientBoostingRegressor (early stopping enabled, random_state=42) trained exclusively on daytime hours (is_night == False, 06:00–17:00) where YOLO camera detections remain reliable. Hyperparameters were tuned over 150 Optuna TPE trials using 5-fold GroupKFold grouped by date, then refit on the full daytime dataset.",
        label="Model Overview · Complete",
    )

    # 2. Spatial Generalization
    st.subheader("Can we predict air quality at a road the model has never seen?")
    with st.container(border=True):
        if df_spatial is not None and not df_spatial.empty:
            sp_sel, _ = st.columns([1.1, 2.0])
            with sp_sel:
                sp_pollutant = (
                    st.segmented_control(
                        "Pollutant",
                        ["NO2", "CO", "PM2.5"],
                        default="NO2",
                        key="sp_pollutant",
                    )
                    or "NO2"
                )

            srow = df_spatial[df_spatial["pollutant"] == sp_pollutant].iloc[0]
            sk1, sk2, sk3 = st.columns(3)
            sk1.metric(
                f"Unseen-Camera MAE ({sp_pollutant})",
                f"{float(srow['spatial_mae']):,.3f} µg/m³",
                delta=f"vs. {float(srow['spatial_dummy_mae']):,.3f} spatial dummy",
                delta_color="off",
                border=True,
            )
            sk2.metric(
                f"Unseen-Camera RMSE ({sp_pollutant})",
                f"{float(srow['spatial_rmse']):,.3f} µg/m³",
                border=True,
            )
            sk3.metric(
                f"Spatial R² ({sp_pollutant})",
                f"{float(srow['spatial_r2']):.3f}",
                border=True,
            )

            sl, sr = st.columns([1.35, 1.0])
            with sl:
                st.caption(f"Actual vs. Predicted {sp_pollutant} on Held-Out Cameras (5-Fold GroupKFold by Camera)")
                spatial_actual_vs_pred_chart(df_spatial_oof, sp_pollutant)
            with sr:
                st.caption("Spatial Cross-Validation Summary (All Targets)")
                stbl = df_spatial[
                    ["pollutant", "spatial_r2", "spatial_mae", "spatial_rmse", "spatial_dummy_mae"]
                ].copy()
                stbl.columns = ["Pollutant", "Spatial R²", "Spatial MAE", "Spatial RMSE", "Dummy MAE"]
                stbl["Spatial R²"] = stbl["Spatial R²"].map(lambda x: f"{x:.3f}")
                stbl["Spatial MAE"] = stbl["Spatial MAE"].map(lambda x: f"{x:,.3f}")
                stbl["Spatial RMSE"] = stbl["Spatial RMSE"].map(lambda x: f"{x:,.3f}")
                stbl["Dummy MAE"] = stbl["Dummy MAE"].map(lambda x: f"{x:,.3f}")
                st.dataframe(stbl, hide_index=True, use_container_width=True)
        else:
            st.info(
                "Run `evaluate_prediction_page.py` to generate `spatial_metrics.csv` and `spatial_oof.csv` in `data/`."
            )
    report_note(
        "Evaluating with 5-fold GroupKFold grouped by camera_id tests true spatial extrapolation to roads excluded from training. Because latitude and longitude serve as primary spatial proxies for Bangkok's monitoring network, holding out entire camera clusters increases prediction error relative to unseen-day splits—highlighting the limit of interpolating local street canyons without station-specific calibration.",
        label="Spatial Generalization · Finding",
    )

    # 3. Baseline Comparison
    st.subheader("Is the model actually better than a simple guess?")
    with st.container(border=True):
        if df_base is not None and not df_base.empty:
            order = ["NO2", "CO", "PM2.5"]
            ordered = df_base.set_index("pollutant").reindex(
                [p for p in order if p in df_base["pollutant"].values]
            ).reset_index()

            b_cols = st.columns(len(ordered))
            for idx, r in ordered.iterrows():
                b_cols[idx].metric(
                    label=f"{r['pollutant']} Error Reduction",
                    value=f"-{r['improvement_pct']:.1f}%",
                    delta=f"CV MAE {r['model_cv_mae']:.3f} vs. {r['dummy_mae']:.3f} dummy",
                    delta_color="off",
                    border=True,
                )

            st.caption("5-Fold GroupKFold (by Date) Model MAE vs. Dummy Median Baseline MAE")
            baseline_comparison_chart(ordered)

            tbl = ordered[
                [
                    "pollutant",
                    "mean_y",
                    "dummy_mae",
                    "model_cv_mae",
                    "mae_reduction",
                    "improvement_pct",
                    "model_mae_pct_of_mean",
                ]
            ].copy()
            tbl.columns = [
                "Pollutant",
                "Target Mean (µg/m³)",
                "Dummy Median MAE (µg/m³)",
                "Model CV MAE (µg/m³)",
                "MAE Saved (µg/m³)",
                "Improvement vs. Dummy",
                "Model MAE / Mean",
            ]
            tbl["Target Mean (µg/m³)"] = tbl["Target Mean (µg/m³)"].map(lambda x: f"{x:,.3f}")
            tbl["Dummy Median MAE (µg/m³)"] = tbl["Dummy Median MAE (µg/m³)"].map(lambda x: f"{x:,.3f}")
            tbl["Model CV MAE (µg/m³)"] = tbl["Model CV MAE (µg/m³)"].map(lambda x: f"{x:,.3f}")
            tbl["MAE Saved (µg/m³)"] = tbl["MAE Saved (µg/m³)"].map(lambda x: f"{x:,.3f}")
            tbl["Improvement vs. Dummy"] = tbl["Improvement vs. Dummy"].map(lambda x: f"-{x:.2f}%")
            tbl["Model MAE / Mean"] = tbl["Model MAE / Mean"].map(lambda x: f"{x:.1f}%")
            st.dataframe(tbl, hide_index=True, use_container_width=True)
        else:
            st.info(
                "Drop `baseline_comparison.csv` into `data/` to display model vs. dummy baseline comparisons."
            )
    report_note(
        "All three tuned HistGradientBoosting models beat a DummyRegressor(strategy='median') baseline under identical 5-fold date-grouped cross-validation: CO reduces MAE by 16.0% (227.14 → 190.79 µg/m³), NO2 by 12.9% (3.62 → 3.16 µg/m³), and PM2.5 by 6.3% (2.45 → 2.29 µg/m³). Relative MAE remains 30%–40% of each target's mean—highest for PM2.5 (39.7%), which is heavily driven by regional background haze beyond local road features.",
        label="Baseline Comparison · Finding",
    )

    # 4. Feature Importance
    st.subheader("What matters most when predicting pollution?")
    with st.container(border=True):
        fi_sel, _ = st.columns([1.1, 2.0])
        with fi_sel:
            fi_pollutant = (
                st.segmented_control(
                    "Pollutant",
                    ["NO2", "CO", "PM2.5"],
                    default="NO2",
                    key="fi_pollutant",
                )
                or "NO2"
            )

        if df_imp is not None and not df_imp.empty:
            sub_imp = df_imp[df_imp["pollutant"] == fi_pollutant].sort_values("rank")
            top_row = sub_imp.iloc[0]
            mae_val = float(top_row["mae_original_units"])
            veh_imp = float(
                sub_imp.loc[
                    sub_imp["feature"] == "avg_vehicles", "perm_importance"
                ].iloc[0]
            )

            k1, k2, k3 = st.columns(3)
            k1.metric(
                "Top Predictor",
                top_row["feature"],
                delta=f"{top_row['perm_importance']:+.4f} ± {top_row['perm_std']:.4f}",
                delta_color="off",
                border=True,
            )
            k2.metric(
                f"Held-Out Split MAE ({fi_pollutant})", f"{mae_val:,.4f} µg/m³", border=True
            )
            k3.metric(
                "Traffic (`avg_vehicles`) Gain",
                f"{veh_imp:.4f}",
                delta="No predictive lift",
                delta_color="off",
                border=True,
            )

            feature_importance_chart(df_imp, fi_pollutant)
        else:
            st.info(
                "Drop `feature_importance.csv` into `data/` to display permutation importance."
            )
    report_note(
        "Evaluated via 20-repeat permutation importance on an 80/20 date-grouped holdout split, temporal and spatial signals dominate: rush-hour status and hour lead for NO2 (+0.0820 and +0.0461), latitude and hour lead for PM2.5 (+0.0883 and +0.0537), while wind speed (+19.87), longitude (+18.76), and hour (+18.14) drive CO predictions. Raw YOLO vehicle counts (avg_vehicles) and detection confidence (mean_conf) register 0.0000 permutation importance across all targets.",
        label="Feature Importance · Finding",
    )

    # 5. Error Analysis
    st.subheader("When and where does the model get it wrong?")
    with st.container(border=True):
        if df_err_hr is not None and not df_err_hr.empty and df_err_cam is not None and not df_err_cam.empty:
            er_sel, _ = st.columns([1.1, 2.0])
            with er_sel:
                er_pollutant = (
                    st.segmented_control(
                        "Pollutant",
                        ["NO2", "CO", "PM2.5"],
                        default="NO2",
                        key="er_pollutant",
                    )
                    or "NO2"
                )

            sub_hr = df_err_hr[df_err_hr["pollutant"] == er_pollutant]
            sub_cam = df_err_cam[df_err_cam["pollutant"] == er_pollutant]

            worst_hr = sub_hr.loc[sub_hr["mae"].idxmax()]
            best_hr = sub_hr.loc[sub_hr["mae"].idxmin()]
            worst_cam = sub_cam.iloc[0]

            ek1, ek2, ek3 = st.columns(3)
            ek1.metric(
                "Highest-Error Hour",
                f"{int(worst_hr['hour']):02d}:00",
                delta=f"MAE {float(worst_hr['mae']):.3f} µg/m³",
                delta_color="off",
                border=True,
            )
            ek2.metric(
                "Lowest-Error Hour",
                f"{int(best_hr['hour']):02d}:00",
                delta=f"MAE {float(best_hr['mae']):.3f} µg/m³",
                delta_color="off",
                border=True,
            )
            ek3.metric(
                "Hardest Camera Location",
                f"Cam #{int(worst_cam['camera_id'])}",
                delta=f"{worst_cam['location_detail']} (MAE {float(worst_cam['mae']):.2f})",
                delta_color="off",
                border=True,
            )

            el, er = st.columns(2)
            with el:
                st.caption(f"Out-of-Fold MAE by Daytime Hour ({er_pollutant})")
                error_by_hour_chart(df_err_hr, er_pollutant)
            with er:
                st.caption(f"Top 10 Highest-Error Cameras ({er_pollutant})")
                error_by_camera_chart(df_err_cam, er_pollutant, top_n=10)
        else:
            st.info(
                "Run `evaluate_prediction_page.py` to generate `error_by_hour.csv` and `error_by_camera.csv` in `data/`."
            )
    report_note(
        "Out-of-fold error analysis across daytime hours (06:00–17:00) pinpoints when morning/afternoon emission surges and localized canyon hotspots cause the largest residuals. Nighttime hours (18:00+) were excluded prior to training because low-light YOLO confidence drops sharply.",
        label="Error Analysis · Finding",
    )
