import random
import re
import shutil
from pathlib import Path

SOURCE_DIR = Path(r"cleaned_database\cctv_images")
TARGET_DIR = Path(r"training\train_images")

IMAGE_EXTENSIONS = {".jpg"}

DAY_START_HOUR = 6
NIGHT_START_HOUR = 18

TIMESTAMP_PATTERN = re.compile(r"_(\d{8})_(\d{6})$")
random.seed(69420)


def classify_by_filename_time(file_path: Path) -> str | None:
    match = TIMESTAMP_PATTERN.search(file_path.stem)
    if not match:
        return None

    time_str = match.group(2)
    hour = int(time_str[:2])

    if not (0 <= hour <= 23):
        return None

    if DAY_START_HOUR <= hour < NIGHT_START_HOUR:
        return "day"
    return "night"


def sample_day_and_night(source_dir: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)

    subfolders = [p for p in source_dir.iterdir() if p.is_dir()]
    if not subfolders:
        print(f"No subfolders found in: {source_dir}")
        return

    for folder in sorted(subfolders):
        day_images: list[Path] = []
        night_images: list[Path] = []

        for item in folder.iterdir():
            if not item.is_file() or item.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            label = classify_by_filename_time(item)
            if label == "day":
                day_images.append(item)
            elif label == "night":
                night_images.append(item)

        if day_images:
            chosen_day = random.choice(day_images)
            shutil.copy2(chosen_day, target_dir / chosen_day.name)
            print(f"[{folder.name}] Day   -> {chosen_day.name}")
        else:
            print(f"[{folder.name}] Warning: No day image found")

        if night_images:
            chosen_night = random.choice(night_images)
            shutil.copy2(chosen_night, target_dir / chosen_night.name)
            print(f"[{folder.name}] Night -> {chosen_night.name}")
        else:
            print(f"[{folder.name}] Warning: No night image found")


if __name__ == "__main__":
    sample_day_and_night(SOURCE_DIR, TARGET_DIR)
    print("Done.")