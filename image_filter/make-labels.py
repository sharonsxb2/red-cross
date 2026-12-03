import sys
import pandas as pd

results = sys.argv[1]
df = pd.read_csv(results)
pick = df
pick[["face_id"]].assign(keep="", reason="").to_csv("labels_full.csv", index=False)
print(len(pick), "faces to label")