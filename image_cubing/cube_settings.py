import os
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import py360convert

PANO_DIR = "data/medan-batch1-2048"
METADATA_CSV = "data/medan-batch1-metadata.csv"
OUT_DIR = "cubes"
CALIB_DIR = "calibration"
MANIFEST_CSV = "cube_manifest.csv"

YAW_SIGN = -1
SIDE_FACES = ["F", "B"]

FACE_W = 512
FLAG_OFFSET = 20
CALIB_N = 10
CALIB_MAX_OFFSET = 10 

TARGETS = {"perpendicular": (90, 270), "parallel": (0, 180)}

def wrap180(angle):
    return (angle + 180) % 360 - 180


def dist_to(d, targets):
    return min(abs(wrap180(d - t)) for t in targets)


def profile_sequence(seq):
    d = (seq["computed_compass_angle"] - seq["compass_angle"]) % 360
    perp = d.map(lambda x: dist_to(x, (90, 270)))
    par = d.map(lambda x: dist_to(x, (0, 180)))
    return "perpendicular" if perp.median() < par.median() else "parallel"


def side_yaw(compass, computed, targets=(90, 270)):
    wanted = [(compass + t) % 360 for t in targets]
    yaws = [wrap180(w - computed) for w in wanted]
    return min(yaws, key=abs)


def load_pano(path):
    return np.array(Image.open(path).convert("RGB"))


def apply_yaw(img, yaw_deg, sign=None):
    sign = YAW_SIGN if sign is None else sign
    shift = int(round(sign * yaw_deg / 360 * img.shape[1]))
    return np.roll(img, shift, axis=1)


def cube(img, yaw_deg, face_w=FACE_W, sign=None):
    rolled = apply_yaw(img, yaw_deg, sign)
    faces = py360convert.e2c(rolled, face_w=face_w, mode="bilinear",
                             cube_format="dict")
    return {k: np.clip(v, 0, 255).astype(np.uint8) for k, v in faces.items()}


def contact_sheet(rows, path, face_w=256):
    keys = ["L", "F", "R", "B", "U", "D"]
    label_h = 18
    sheet = Image.new("RGB", (face_w * 6, (face_w + label_h) * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (label, faces) in enumerate(rows):
        y = r * (face_w + label_h)
        for c, k in enumerate(keys):
            text = f"{label}   {k}" if c == 0 else k
            draw.text((c * face_w + 4, y + 3), text, fill="black")
            tile = Image.fromarray(faces[k]).resize((face_w, face_w))
            sheet.paste(tile, (c * face_w, y + label_h))
    sheet.save(path, quality=90)
    print("saved", path)


def _skip_reason(r):
    if str(r["is_pano"]).strip().lower() not in ("true", "1", "1.0", "yes"):
        return "not_pano"
    if pd.isna(r["compass_angle"]) or pd.isna(r["computed_compass_angle"]):
        return "missing_angle"
    if not os.path.exists(r["path"]):
        return "missing_file"
    return ""


def load_metadata():
    df = pd.read_csv(METADATA_CSV, dtype={"image_id": str, "sequence_id": str})
    print("rows in spreadsheet:", len(df))
    df["path"] = df["image_id"].map(lambda i: os.path.join(PANO_DIR, f"{i}.jpg"))
    df["skip_reason"] = df.apply(_skip_reason, axis=1)
    print(df["skip_reason"].replace("", "usable").value_counts())

    usable = df[df["skip_reason"] == ""].copy()
    skipped = df[df["skip_reason"] != ""].copy()
    usable = usable.sort_values(["sequence_id", "captured_at"])

    profiles = {sid: profile_sequence(g)
                for sid, g in usable.groupby("sequence_id")}
    usable["profile"] = usable["sequence_id"].map(profiles)
    print(usable.groupby("sequence_id")["profile"].first().value_counts())

    usable["yaw_deg"] = [
        side_yaw(c, k, TARGETS[p])
        for c, k, p in zip(usable["compass_angle"],
                           usable["computed_compass_angle"],
                           usable["profile"])
    ]
    usable["offset_deg"] = usable["yaw_deg"].abs()
    print(usable["offset_deg"].describe())
    print("share above", FLAG_OFFSET, "deg:",
          round((usable["offset_deg"] > FLAG_OFFSET).mean(), 3))
    return usable, skipped