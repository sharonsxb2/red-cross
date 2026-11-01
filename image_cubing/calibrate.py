import os
from cube_settings import (CALIB_DIR, CALIB_N, CALIB_MAX_OFFSET, YAW_SIGN,
                          cube, contact_sheet, load_pano, load_metadata,
                          side_yaw)

os.makedirs(CALIB_DIR, exist_ok=True)
usable, skipped = load_metadata()

# generates sign_test.jpg
worst = usable.sort_values("offset_deg").iloc[-1]
img = load_pano(worst["path"])
rows = [
    ("no yaw", cube(img, 0, face_w=256)),
    ("sign +1", cube(img, worst["yaw_deg"], face_w=256, sign=+1)),
    ("sign -1", cube(img, worst["yaw_deg"], face_w=256, sign=-1)),
]
contact_sheet(rows, os.path.join(CALIB_DIR, "sign_test.jpg"))

# generates face_test.jpg
good = usable[usable["offset_deg"] <= CALIB_MAX_OFFSET]
sample = good.sample(min(CALIB_N, len(good)), random_state=0)
rows = []
for _, r in sample.iterrows():
    faces = cube(load_pano(r["path"]), r["yaw_deg"], face_w=256)
    rows.append((str(r["image_id"])[-6:], faces))
contact_sheet(rows, os.path.join(CALIB_DIR, "face_test.jpg"))

# print(f"Currently YAW_SIGN = {YAW_SIGN} (used in face_test.jpg).")
# print("Open both sheets in calibration/, then edit YAW_SIGN and SIDE_FACES in "
#       "cube_settings.py and run cube_panoramas.py.")