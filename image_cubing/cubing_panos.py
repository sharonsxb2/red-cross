import os
import pandas as pd
from PIL import Image
from cube_settings import (OUT_DIR, MANIFEST_CSV, SIDE_FACES, FLAG_OFFSET,
                          cube, load_pano, load_metadata)

os.makedirs(OUT_DIR, exist_ok=True)
usable, skipped = load_metadata()

manifest = []
for _, r in usable.iterrows():
    rec = {
        "image_id": r["image_id"],
        "sequence_id": r["sequence_id"],
        "compass_angle": r["compass_angle"],
        "computed_compass_angle": r["computed_compass_angle"],
        "diff_mod360": (r["computed_compass_angle"] - r["compass_angle"]) % 360,
        "profile": r["profile"],
        "offset_deg": round(r["offset_deg"], 2),
        "yaw_applied_deg": round(r["yaw_deg"], 2),
        "faces_saved": "",
        "status": "",
        "skip_reason": "",
    }
    try:
        img = load_pano(r["path"])
        h, w = img.shape[:2]
        if abs(w / h - 2) > 0.05:
            rec["status"], rec["skip_reason"] = "skipped", "not_2to1"
        else:
            faces = cube(img, r["yaw_deg"])
            for k in SIDE_FACES:
                out = os.path.join(OUT_DIR, f"{r['image_id']}_{k}.jpg")
                Image.fromarray(faces[k]).save(out, quality=95)
            rec["faces_saved"] = ";".join(SIDE_FACES)
            rec["status"] = "flagged" if r["offset_deg"] > FLAG_OFFSET else "ok"
    except Exception as e:
        rec["status"], rec["skip_reason"] = "skipped", f"error: {e}"
    manifest.append(rec)

for _, r in skipped.iterrows():
    manifest.append({"image_id": r["image_id"],
                     "sequence_id": r["sequence_id"],
                     "status": "skipped", "skip_reason": r["skip_reason"]})

log = pd.DataFrame(manifest)
log.to_csv(MANIFEST_CSV, index=False)
print(log["status"].value_counts())
print("wrote", MANIFEST_CSV, "and faces in", OUT_DIR)