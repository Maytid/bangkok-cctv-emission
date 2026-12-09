import gc
from pathlib import Path
import re
import pandas as pd
from ultralytics import YOLO
import time

start_time = time.perf_counter()
TAIL_RE = re.compile(r"_(?P<date>\d{8})_(?P<time>\d{6})$")

model = YOLO("yolo26x.pt")
database = Path("cleaned_database/cctv_images")
output = Path("data_prep/data/test_counts.csv")

CARS = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

BATCH_SIZE = 16

image_paths = sorted(database.glob("*/*.jpg"))
rows = []

def parse_timestamp(stem: str):
  m = TAIL_RE.search(stem)
  if not m:
    return None, None
  raw_date = m.group("date")
  raw_time = m.group("time")
  date_str = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
  hour_val = int(raw_time[:2])
  return date_str, hour_val


for start in range(0, len(image_paths), BATCH_SIZE):
  chunk_paths = image_paths[start : start + BATCH_SIZE]
  chunk_sources = [str(p) for p in chunk_paths]

  gen = model.predict(
      source=chunk_sources,
      batch=BATCH_SIZE,
      classes=list(CARS.keys()),
      conf=0.15,
      imgsz=640,
      stream=True,
      verbose=False,
  )

  for img_path, res in zip(chunk_paths, gen):
    date_str, hour_val = parse_timestamp(img_path.stem)

    counts = {name: 0 for name in CARS.values()}
    confs = []

    if res.boxes is not None and len(res.boxes) > 0:
      cids = res.boxes.cls.int().tolist()
      confs = res.boxes.conf.tolist()
      for cid in cids:
        label = CARS.get(cid)
        if label:
          counts[label] += 1

    rows.append({
        "camera_id": img_path.parent.name,
        "date": date_str,
        "hour": hour_val,
        **counts,
        "total_vehicles": sum(counts.values()),
        "mean_conf": round(sum(confs) / len(confs), 4) if confs else None,
    })

  del gen, chunk_sources
  gc.collect()

  processed = min(start + BATCH_SIZE, len(image_paths))
  if processed % 100 < BATCH_SIZE or processed == len(image_paths):
    print(f"Progress {processed}/{len(image_paths)}")

df_out = pd.DataFrame(rows)
df_out.to_csv(output, index=False)
elapsed = time.perf_counter() - start_time
mins, secs = divmod(elapsed, 60)
print(
    f"Done! Saved {len(df_out)} rows to {output} in {elapsed:.2f}s"
    f" ({int(mins)}m {secs:.1f}s)"
)