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


def report_note(text, label="Report Note"):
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
        "This dashboard puts together one week of Bangkok data (Aug 25 to Aug 31, 2026) from 100 BMA traffic cameras, Air4Thai pollution readings, and Open-Meteo weather inputs. Across all 9,889 hourly rows from 06:00 to 20:00, citywide averages sit at 13.28 µg/m³ for NO2, 851.49 µg/m³ for CO, 6.54 µg/m³ for PM2.5, and 9.45 vehicles per frame, with average YOLO confidence at 52.1%. Honestly, one week is a short snapshot and the data has its quirks, but the daily pattern is still pretty obvious: air quality gets much worse in the late afternoon and evening, especially on calm-wind days like Monday Aug 31.",
        label="Executive summary",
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
        "Most of the dark hotspots sit in the 17:00 to 20:00 band rather than midday. Looking across the seven days, Tuesday Aug 25 had the worst NO2 (18.18 µg/m³) and PM2.5 (10.72 µg/m³), while Monday Aug 31 spiked hard on CO (1,479.85 µg/m³) and nearly matched Tuesday on NO2 (18.06 µg/m³) because wind speed dropped to 5.11 km/h. Thursday Aug 27 was the cleanest day overall. The camera-by-hour tab also shows that several cameras in the same area heat up at the exact same hours, since nearby roads share the same local air monitoring readings.",
        label="Heatmap takeaway",
    )

    st.subheader(f"When is {target_label} the highest?")
    with st.container(border=True):
        peak_hour_chart(filtered_df, target_label, stat)
    report_note(
        "Traffic and pollution do not peak at the exact same time. Detected car counts climb fast by 08:00 (10.23 vehicles per frame), stay busy all afternoon, and peak at 17:00 (10.95). All three pollutants have a small morning bump around 07:00 to 08:00, dip around noon when wind picks up, and then shoot up to their highest point at 19:00 (NO2 at 28.67 µg/m³, CO at 1,879.10 µg/m³, PM2.5 at 11.60 µg/m³). Weekdays average more traffic (9.92 vs 8.30 vehicles/frame), higher NO2 (14.16 vs 11.11), and higher PM2.5 (6.87 vs 5.71). CO actually ran slightly higher on the weekend (889.25 vs 836.23), mostly because wind slowed down on Sunday.",
        label="Peak hours",
    )

    st.subheader(f"Which road is {target_label} the highest?")
    with st.container(border=True):
        top_roads_chart(filtered_df, target_label, stat, top_n=10)
    report_note(
        "The highest pollution numbers cluster around north-central Bangkok, especially along Ratchada-Lat Phrao, Kamphaeng Phet, and Ratchayothin (cameras #127, #1070, #225, #137, and #135 all average around 18.5 to 18.7 µg/m³ for NO2 and 10.65 µg/m³ for PM2.5). For CO, Mahadthai (#939) and Ha Yaek Lat Phrao (#141) top the chart above 1,180 µg/m³, while outer western roads on Phutthamonthon Sai 2 (#1188 and #529) sit way down around 350 to 367 µg/m³. One thing that caught us off guard is that the roads with the most cars on camera, like Victory Monument (#11 at 18.49 vehicles/frame) and Phaya Thai (#277 at 18.28), are not always the ones with the worst recorded pollution.",
        label="Top roads",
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
        "If you want cleaner air, midday is easily the safest window. Citywide NO2 hits its lowest point at 12:00 (7.50 µg/m³, down 73.8% from the 19:00 peak), CO also bottoms out at 12:00 (454.48 µg/m³, down 75.8%), and PM2.5 is lowest at 06:00 (4.17 µg/m³, down 64.1%) with another dip at noon (4.83 µg/m³). If you only care about dodging traffic, going out at 06:00 (7.17 vehicles/frame) beats the rest of the daytime window. The evening drop in cars on this chart after 18:00 looks nice at first glance, but it is mostly a camera detection issue, not empty roads.",
        label="Commuter takeaway",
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
        "On the map, the reddest spots for NO2 and PM2.5 pack into the Chatuchak, Lat Phrao, and Ratchayothin corridor, while CO spreads across Lat Phrao, Huai Khwang, and Mahadthai before dropping off sharply toward Thon Buri and Phutthamonthon Sai 2. You will also notice whole groups of nearby cameras showing almost the exact same pollutant numbers even when their vehicle counts look completely different. That happens because air quality readings cover a much wider area than a single street camera, so two intersections a few hundred meters apart can have very different traffic while logging nearly identical air quality.",
        label="Spatial hotspots",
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
        "Yes, roads in Bangkok repeat a pretty predictable daily loop, though not every corridor behaves the same way. Busy arterials like Victory Monument (#11, 18.49 vehicles/frame) and Huai Khwang (#112, 16.79) stay packed most of the day, while quieter spots like Henri Dunant (#619, 2.97) and Thewet (#370, 3.16) stay light. Comparing rush hour against off-peak hours is kind of funny: average vehicle count barely changes (9.47 vs 9.44) because midday traffic stays high and evening rush runs into dark hours where cameras miss cars. Pollution still jumps hard during rush hours though, with NO2 up 42.7% (15.80 vs 11.08), CO up 60.7% (1,065.84 vs 663.32), and PM2.5 up 28.3% (7.41 vs 5.77).",
        label="Daily rhythms",
    )

    st.subheader("How long does it take for traffic to show up as pollution?")
    with st.container(border=True):
        max_lag = st.slider("Max Lag Window (Hours)", 3, 12, 6, key="ins_max_lag")
        traffic_lag_chart(df, max_lag=max_lag)
    report_note(
        "Traffic does not turn into a pollution spike right away. In the hourly averages, vehicle counts hit their daytime peak at 17:00, while NO2, CO, and PM2.5 all peak two hours later at 19:00. Exhaust builds up over time and hangs around once evening wind slows down, which is why looking at the exact same hour (lag 0) shows almost no link between camera car counts and pollution during the day (r = 0.04 to 0.05). Even with a lag, single-camera traffic stays noisy because wind and citywide air quality matter much more than one intersection on its own.",
        label="Lag effect",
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
        "Rain gave us mixed results, and it depends on whether you look at means or medians. On average, rainy hours actually show slightly more cars (9.70 vs 9.32, +4.1%) and higher mean pollution: NO2 is up 9.3% (14.07 vs 12.87), CO is up 9.7% (903.69 vs 823.81), and PM2.5 is up 3.4% (6.68 vs 6.46). Anyone who has been stuck in Bangkok rain knows traffic slows to a crawl, so cars sit idling longer. At the same time, median NO2 (9.9 vs 10.3) and median PM2.5 (4.9 vs 5.2) are slightly lower during rain, and raw rain millimeters correlate slightly negatively with pollution (r = -0.10 to -0.11). Most rain also fell around 13:00 (2.01 mm mean) when wind was still fairly strong, so light washout and heavy rain-induced jams pretty much pull against each other.",
        label="Rain impact",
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
        "Time of day and wind speed do most of the work here. First, the three pollutants move closely together (NO2 and PM2.5 have r = 0.84, and NO2 and CO have r = 0.64). Wind speed is the clearest weather driver, with r = -0.46 against CO, -0.21 against NO2, and -0.16 against PM2.5, since faster wind pushes exhaust out. Elevation basically does nothing (r between -0.04 and -0.09) because Bangkok is flat and our cameras only span 2 m to 12 m. Raw vehicle count looks negatively correlated with pollution across the full day (-0.17 for NO2, -0.20 for CO), which sounds backwards until you filter to daytime only and see it flip slightly positive (+0.04 to +0.05).",
        label="Main drivers",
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
        "This was probably the biggest data trap we ran into. After 18:00, average detected cars drop from 10.13 per frame in the daytime down to 6.81 at night, while NO2 more than doubles (10.49 to 24.19 µg/m³), CO nearly triples (620.53 to 1,752.33), and PM2.5 jumps from 5.78 to 9.50. The roads are not suddenly empty at 7 PM in Bangkok. Average YOLO confidence drops from 0.527 during the day to 0.499 after 18:00 because dark footage and headlight glare make the detector miss cars. At the same time, cooler evening air and lighter wind trap exhaust closer to the ground. That is why we dropped nighttime hours completely before training our prediction models.",
        label="Nighttime drop",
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
        "We trained three separate HistGradientBoostingRegressor models (one each for PM2.5, NO2, and CO) with a log/exp target transform so extreme spikes do not throw off the fit. We only used the 7,871 daytime rows (06:00 to 17:00 across 100 cameras and 7 days) since nighttime YOLO counts are unreliable. Each model was tuned over 150 Optuna trials using 5-fold GroupKFold split by date so the model is always tested on days it has not seen yet.",
        label="Model setup",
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
        "Here we ran 5-fold GroupKFold split by camera_id to see if the model can predict pollution on roads left out of training. It actually held up pretty well for CO (R² = 0.785, MAE 108.13 vs 242.24 dummy), decent for PM2.5 (R² = 0.402, MAE 1.53 vs 2.17), and weaker for NO2 (R² = 0.276, MAE 2.67 vs 3.32). Interestingly, these unseen-camera errors are lower than our unseen-day errors. That happens because when we hold out cameras, the model still sees all seven days and nearby cameras that share the same regional air quality readings. Predicting a brand-new day with different weather is actually harder than guessing an unseen street on a day we already know.",
        label="Spatial test",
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
        "Under 5-fold date-grouped cross-validation, all three models beat a plain median guess, though not by a huge margin. CO improves the most with 16.0% lower MAE (227.14 down to 190.79 µg/m³), NO2 drops error by 12.9% (3.62 to 3.16), and PM2.5 only improves by 6.3% (2.45 to 2.29). Error is still around 30% to 40% of each target's mean, with PM2.5 being the hardest at 39.7%. With only seven days of data and regional haze that street cameras cannot see, there is a ceiling on how accurate this setup can get.",
        label="Baseline check",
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
        "Running 20-repeat permutation importance on an 80/20 date-grouped split showed that time, coordinates, and weather do all the heavy lifting. NO2 relies most on is_rush_hour (+0.0820) and hour (+0.0461), PM2.5 leans on latitude (+0.0883) and hour (+0.0537), and CO is driven by wind_speed_kmh (+19.87), longitude (+18.76), and hour (+18.14). The result that surprised us most is that avg_vehicles and mean_conf both scored 0.0000 across all three pollutants. Once the model knows what time it is and where the camera sits, raw car counts from a single camera frame add basically nothing to predicting area-wide air quality.",
        label="Feature importance",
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
        "Looking at out-of-fold daytime errors, the model is most accurate during quieter hours like 12:00 for NO2 (MAE 1.81 µg/m³), 09:00 for CO (102.48), and 06:00 for PM2.5 (1.59). Things break down at 17:00 across every single pollutant (NO2 MAE 5.45, CO MAE 488.98, PM2.5 MAE 2.64), where the model consistently underpredicts how fast evening pollution ramps up (for CO at 17:00, mean bias is -338 µg/m³). By location, the hardest cameras cluster around Lat Phrao, Ratchada, Ratchayothin, and Phang Mueang. You will notice several nearby cameras share identical error scores because they pull from the exact same underlying air quality readings.",
        label="Error analysis",
    )
