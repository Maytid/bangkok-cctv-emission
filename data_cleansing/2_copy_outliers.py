import os
import csv
import shutil

SCORE_LIMIT = 3.5 #starting guess score to catch flaws

def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    review_dir = os.path.join(folder, "review_outliers")
    os.makedirs(review_dir, exist_ok=True)

    count = 0

    with open(os.path.join(folder, "anomaly_results.csv"), "r") as f:
        for row in csv.DictReader(f):
            score = float(row["score"])

            if score > SCORE_LIMIT:
                src = row["path"]
                dst = os.path.join(review_dir, f"{score:06.2f}_{row['area']}_{os.path.basename(src)}")

                if os.path.exists(src):
                    shutil.copy2(src, dst)

                    count += 1

    print(f"Copied {count} outliers to review_outliers/")

if __name__ == '__main__':
    main()