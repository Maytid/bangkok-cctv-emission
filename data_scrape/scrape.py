import pandas as pd
import requests

cams = pd.read_csv("cctv_info.csv").drop(columns=["ip_address"], errors="ignore")
lats = ",".join(cams["latitude"].astype(str))
lons = ",".join(cams["longitude"].astype(str))

#Elevation(m)
elev_url = f"https://api.open-meteo.com/v1/elevation?latitude={lats}&longitude={lons}"
cams["elevation_m"] = requests.get(elev_url).json()["elevation"]

#Hourly Rain and Wind
w_url = (
    f"https://archive-api.open-meteo.com/v1/archive?"
    f"latitude={lats}&longitude={lons}&start_date=2026-08-25&end_date=2026-08-31"
    f"&hourly=rain,wind_speed_10m&timezone=Asia%2FBangkok"
)
w_data = requests.get(w_url).json()

#Hourly Emissions: PM2.5, NO2, CO
aq_url = (
    f"https://air-quality-api.open-meteo.com/v1/air-quality?"
    f"latitude={lats}&longitude={lons}&start_date=2026-08-25&end_date=2026-08-31"
    f"&hourly=pm2_5,nitrogen_dioxide,carbon_monoxide&timezone=Asia%2FBangkok"
)
aq_data = requests.get(aq_url).json()

#Save csv
rows = []
for idx, cam_id in enumerate(cams["camera_id"]):
    wh = w_data[idx]["hourly"]
    ah = aq_data[idx]["hourly"]
    for i, t in enumerate(wh["time"]):
        rows.append({
            "camera_id": cam_id,
            "hour_ts": pd.to_datetime(t).strftime("%Y-%m-%d %H:00:00"),
            "rain_mm": wh["rain"][i],
            "wind_speed_kmh": wh["wind_speed_10m"][i],
            "pm2_5": ah["pm2_5"][i],
            "no2": ah["nitrogen_dioxide"][i],
            "co": ah["carbon_monoxide"][i],
        })

hourly_df = pd.DataFrame(rows)
final_df = hourly_df.merge(cams, on="camera_id", how="left")
final_df.to_csv("scrape_data.csv", index=False)

print(f"Saved scrape_data.csv")