import streamlit as st
from pathlib import Path
from utils.data_loader import get_data
from utils.charts import (
    MAP_COLS,
    show_map,
    cam_chart,
    cam_corr_chart,
    hourly_chart,
    rain_chart,
    scatter_chart,
    weather_chart,
    heatmap_chart,
    compare_chart,
    day_hour_chart,
    rush_chart,
)

st.set_page_config(page_title="Bangkok Traffic & Emissions", layout="wide")

css = (Path(__file__).parent / "assets/styles.css").read_text()
st.html(f"<style>{css}</style>")

df_hour, df_rain, df_all = get_data()

st.title("Bangkok Traffic & Emissions")

with st.container(border=True):
    f1, f2, f3 = st.columns([1.4, 1.1, 1.5])
    with f1:
        pollutant = st.segmented_control("Pollutant", ["NO2", "CO", "PM2.5"], default="NO2") or "NO2"
    with f2:
        stat_pick = st.selectbox("Stat", ["Mean", "Median"])
    with f3:
        hrs = st.slider("Time of Day", 6, 20, (6, 20))

if df_hour is None or df_rain is None:
    st.warning("Drop `hourly_report.csv` and `rain_report.csv` into the `data/` folder to load the dashboard.")
    st.stop()

stat = stat_pick.lower()
hour_sub = df_hour[(df_hour["hour"] >= hrs[0]) & (df_hour["hour"] <= hrs[1])]

dry = df_rain[df_rain["raining"] == False].iloc[0]
wet = df_rain[df_rain["raining"] == True].iloc[0]

def diff_pct(a, b):
    return f"{((a - b) / b * 100):+.1f}% when raining"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Vehicles / Frame (Rain)", f"{wet[f'avg_vehicles_{stat}']:.2f}", delta=diff_pct(wet[f"avg_vehicles_{stat}"], dry[f"avg_vehicles_{stat}"]), border=True)
c2.metric("NO2 in Rain (µg/m³)", f"{wet[f'no2_{stat}']:.2f}", delta=diff_pct(wet[f"no2_{stat}"], dry[f"no2_{stat}"]), delta_color="inverse", border=True)
c3.metric("CO in Rain (µg/m³)", f"{wet[f'co_{stat}']:.1f}", delta=diff_pct(wet[f"co_{stat}"], dry[f"co_{stat}"]), delta_color="inverse", border=True)
c4.metric("PM2.5 in Rain (µg/m³)", f"{wet[f'pm2_5_{stat}']:.2f}", delta=diff_pct(wet[f"pm2_5_{stat}"], dry[f"pm2_5_{stat}"]), delta_color="inverse", border=True)

cam_map = {}
id_map = {}
all_sub = None
if df_all is not None:
    cams = df_all[["camera_id", "location_detail"]].drop_duplicates().sort_values("location_detail")
    cam_map = {f"{r.location_detail} (Cam #{r.camera_id})": int(r.camera_id) for r in cams.itertuples(index=False)}
    id_map = {v: k for k, v in cam_map.items()}
    all_sub = df_all[(df_all["hour"] >= hrs[0]) & (df_all["hour"] <= hrs[1])]

tab_map, tab_charts, tab_data = st.tabs(["Map", "Charts", "Data"])

with tab_map:
    if df_all is None:
        st.warning("Drop `master.csv` into the `data/` folder to load the camera map.")
    else:
        no_cam = "None (show top list)"

        if "layer_ver" not in st.session_state:
            st.session_state["layer_ver"] = 0
        if "cam_choice" not in st.session_state:
            st.session_state["cam_choice"] = no_cam
        if "prev_map_id" not in st.session_state:
            st.session_state["prev_map_id"] = None

        layer_id = f"cameras_{st.session_state['layer_ver']}"
        mstate = st.session_state.get("bangkok_map", {})
        objs = mstate.get("selection", {}).get("objects", {}).get(layer_id, []) if isinstance(mstate, dict) else []
        clicked_id = int(objs[0]["camera_id"]) if objs else None

        if clicked_id != st.session_state["prev_map_id"]:
            st.session_state["cam_choice"] = id_map.get(clicked_id, no_cam)
            st.session_state["prev_map_id"] = clicked_id

        def reset_map_click():
            if st.session_state["prev_map_id"] is not None:
                st.session_state["layer_ver"] += 1
                st.session_state["prev_map_id"] = None

        mc1, mc2, mc3, mc4 = st.columns([0.95, 0.9, 1.05, 1.3])
        with mc1:
            metric = st.selectbox("Show on map", list(MAP_COLS.keys()))
        with mc2:
            weather = st.segmented_control("Weather", ["All", "Dry", "Rain"], default="All") or "All"
        with mc3:
            day_type = st.segmented_control("Days", ["All", "Weekday", "Weekend"], default="All") or "All"
        with mc4:
            cam_choice = st.selectbox("Pick a camera", [no_cam] + list(cam_map.keys()), key="cam_choice", on_change=reset_map_click)

        sub = all_sub
        if weather == "Dry":
            sub = sub[sub["is_raining"] == False] if "is_raining" in sub.columns else sub[sub["rain_mm"] == 0]
        elif weather == "Rain":
            sub = sub[sub["is_raining"] == True] if "is_raining" in sub.columns else sub[sub["rain_mm"] > 0]

        if "is_weekday" in sub.columns:
            if day_type == "Weekday":
                sub = sub[sub["is_weekday"] == True]
            elif day_type == "Weekend":
                sub = sub[sub["is_weekday"] == False]

        agg_cols = ["no2", "co", "pm2_5", "avg_vehicles"]
        if "mean_conf" in sub.columns:
            agg_cols.append("mean_conf")

        agg = sub.groupby(["camera_id", "location_detail", "latitude", "longitude", "elevation_m"], as_index=False)[
            agg_cols
        ].agg(stat)

        picked = None
        picked_id = None
        if cam_choice != no_cam:
            cid = cam_map[cam_choice]
            m = agg[agg["camera_id"] == cid]
            if not m.empty:
                picked = m.iloc[0].to_dict()
                picked_id = cid

        col_name = MAP_COLS[metric]
        left, right = st.columns([2.1, 1.1])
        with left:
            with st.container(border=True):
                st.caption(f"Bangkok cameras — click a dot or pick one above ({weather}, {day_type}, {stat_pick})")
                show_map(agg, metric, picked_id, layer_id)

        with right:
            with st.container(border=True, height=540):
                if cam_choice != no_cam and picked is None:
                    st.info("No data for this camera with the current filters.")
                elif picked is not None:
                    cid = picked["camera_id"]
                    rows = sub[sub["camera_id"] == cid]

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
                    s2.metric("Vehicles / Frame", f"{picked['avg_vehicles']:.2f}", border=True)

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
                        top = agg[["location_detail", "avg_vehicles", "no2", "elevation_m"]].sort_values(by="avg_vehicles", ascending=False)
                        top.columns = ["Location", "Vehicles", "NO2 (µg/m³)", "Elev (m)"]
                        st.dataframe(top, hide_index=True, width="stretch", height=470)
                    else:
                        top = agg[["location_detail", col_name, "avg_vehicles", "elevation_m"]].sort_values(by=col_name, ascending=False)
                        top.columns = ["Location", metric, "Vehicles", "Elev (m)"]
                        st.dataframe(top, hide_index=True, width="stretch", height=470)

with tab_charts:
    r1_l, r1_r = st.columns([1.25, 1])
    with r1_l:
        with st.container(border=True):
            st.caption(f"Hourly {pollutant} vs. Traffic ({stat_pick})")
            hourly_chart(hour_sub, pollutant, stat)
            note = "After 6 PM (shaded): cameras miss more cars in the dark even as evening pollution keeps rising."
            if df_all is not None and "mean_conf" in df_all.columns and "is_night" in df_all.columns:
                day_c = df_all[df_all["is_night"] == False]["mean_conf"].mean()
                night_c = df_all[df_all["is_night"] == True]["mean_conf"].mean()
                note += f" (YOLO avg confidence drops from {day_c:.3f} to {night_c:.3f}.)"
            st.caption(note)
    with r1_r:
        with st.container(border=True):
            st.caption(f"Dry vs. Rain ({stat_pick})")
            rain_chart(df_rain, stat)

    r2_l, r2_r = st.columns(2)
    with r2_l:
        with st.container(border=True):
            st.caption(f"Daytime Traffic vs. {pollutant} ({stat_pick})")
            scatter_chart(hour_sub, pollutant, stat)
    with r2_r:
        with st.container(border=True):
            st.caption(f"Hourly Rain & Wind ({stat_pick})")
            weather_chart(hour_sub, stat)

    if df_all is not None:
        r3_l, r3_r = st.columns([1.2, 1])
        with r3_l:
            with st.container(border=True):
                h_top, h_ctrl = st.columns([1.5, 1])
                with h_top:
                    st.caption(f"Top cameras by hour · {pollutant}")
                with h_ctrl:
                    top_n = st.slider("Cameras", 5, 25, 12, label_visibility="collapsed")
                heatmap_chart(all_sub, pollutant, top_n)
        with r3_r:
            with st.container(border=True):
                st.caption(f"Compare two cameras · {pollutant}")
                cam_names = list(cam_map.keys())
                p1, p2 = st.columns(2)
                with p1:
                    cam_a = st.selectbox("Camera A", cam_names, index=0)
                with p2:
                    cam_b = st.selectbox("Camera B", cam_names, index=1 if len(cam_names) > 1 else 0)
                compare_chart(all_sub, cam_map[cam_a], cam_map[cam_b], cam_a, cam_b, pollutant)

        r4_l, r4_r = st.columns([1.2, 1])
        with r4_l:
            with st.container(border=True):
                st.caption(f"Day × Hour · {pollutant} ({stat_pick})")
                day_hour_chart(all_sub, pollutant, stat)
        with r4_r:
            with st.container(border=True):
                st.caption(f"Rush hour vs. Off-peak ({stat_pick})")
                rush_chart(all_sub, stat)

with tab_data:
    t1, t2 = st.columns([1.6, 1])
    with t1:
        with st.container(border=True):
            st.caption("Hourly Data (hourly_report.csv)")
            st.dataframe(hour_sub, hide_index=True, width="stretch")
    with t2:
        with st.container(border=True):
            st.caption("Dry vs. Rain Data (rain_report.csv)")
            st.dataframe(df_rain, hide_index=True, width="stretch")

    if df_all is not None:
        with st.container(border=True):
            st.caption("Camera Data (master.csv)")
            st.dataframe(all_sub, hide_index=True, width="stretch", height=360)