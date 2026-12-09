import os
import shutil
import numpy as np
from PIL import Image

#0 means exacts frame for frame comparison, 1-3 should be fine for dup removal
#6 means about 90% exactness to be dup, 32 means 50% so like random chance, up to 64 which will treat every other images as dup
HASH_DIFF_LIMIT = 2

def get_dhash(path, size=8):
    #Resize to 9x8 grayscale and compare adjacent pixels
    img = Image.open(path).convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(img)

    return pixels[:, 1:] > pixels[:, :-1]

def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    cctv_dir = os.path.join(folder, "cctv_images")
    dup_dir = os.path.join(folder, "removed_duplicates")

    moved = 0

    for area in sorted(os.listdir(cctv_dir)):
        area_path = os.path.join(cctv_dir, area)
        if not os.path.isdir(area_path):
            continue

        seen_hashes = []
        files = [f for f in sorted(os.listdir(area_path)) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        for f in files:
            src = os.path.join(area_path, f)
            h = get_dhash(src)

            #Compare against kept frames in this same folder
            is_dup = any(np.count_nonzero(h != prev_h) <= HASH_DIFF_LIMIT for prev_h in seen_hashes)

            if is_dup:
                dst_area = os.path.join(dup_dir, area)
                os.makedirs(dst_area, exist_ok=True)
                shutil.move(src, os.path.join(dst_area, f))

                moved += 1

            else:
                seen_hashes.append(h)

    print(f"Done! Moved {moved} duplicate/frozen frames to removed_duplicates/")

if __name__ == '__main__':
    main()