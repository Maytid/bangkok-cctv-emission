import os
import csv
import shutil

SCORE_LIMIT = 12.5 #change according to images name in review_outliers

def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    backup_dir = os.path.join(folder, "removed_bad_images")

    moved = 0

    with open(os.path.join(folder, "anomaly_results.csv"), "r") as f:
        for row in csv.DictReader(f):
            if float(row["score"]) > SCORE_LIMIT:
                src = row["path"]

                if os.path.exists(src):
                    area_dir = os.path.join(backup_dir, row["area"])
                    os.makedirs(area_dir, exist_ok=True)
                    shutil.move(src, os.path.join(area_dir, os.path.basename(src)))

                    moved += 1

    print(f"Moved {moved} bad images to removed_bad_images/")

if __name__ == '__main__':
    main()