"""
Baseline Ultralytics YOLO model for classifying buildings as Commercial and Residential 

"""

import os
os.environ["XDG_CONFIG_HOME"] = "/mnt/codethechange/alice-anika-bonnie/tmp_config"
os.makedirs(os.environ["XDG_CONFIG_HOME"], exist_ok=True)

from ultralytics import YOLO
from sklearn.metrics import f1_score, classification_report 

import shutil
from pathlib import Path

# reorganize to: train -> commercial, residential; test -> commercial, residential
def prepare_dataset(src_train, src_test, dest):
    """flatten the nested class/subclass structure into class-level folders."""
    if Path(dest).exists():
        shutil.rmtree(dest)

    os.makedirs(dest, exist_ok=True)

    for split_name, src_dir in [("train", src_train), ("test", src_test)]:
        for category in ["Commercial", "Residential"]:
            dest_dir = Path(dest) / split_name / category
            os.makedirs(dest_dir, exist_ok=True)
            src_category = Path(src_dir) / category
            if not src_category.exists():
                print(f"Warning: {src_category} not found")
                continue
            for subclass in src_category.iterdir():
                if subclass.is_dir():
                    for img in subclass.iterdir():
                        if img.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff'):
                            shutil.copy2(img, dest_dir / img.name)
        print(f"Prepared {split_name} split")

    # print summary
    for split_name in ["train", "test"]:
        for category in ["Commercial", "Residential"]:  
            p = Path(dest) / split_name / category
            count = len(list(p.glob("*"))) if p.exists() else 0
            print(f"  {split_name}/{category}: {count} images")

prepare_dataset(
    src_train="organized_building_data_train",
    src_test="organized_building_data_test",
    dest="building_dataset"
)

# train model with default parameters from yolo ultralytics 
model = YOLO("yolo11n-cls.pt")
results = model.train(
    data="building_dataset",
    epochs=10,
    imgsz=224,
    project="building_classification",
    name="yolo_commercial_residential"
)

# validate on test set
metrics = model.val(data="building_dataset", split="test")
print(f" Top 1 Accuracy: {metrics.top1:.4f}")
print(f" Top 5 Accuracy: {metrics.top5:.4f}")

# example for single image
results = model.predict("organized_building_data_test/Commercial/industrial/los_angeles_BdIdx_6079_BdType_industrial.jpg")
print(results[0].probs.top1)  # predicted class index
print(results[0].names[results[0].probs.top1])  # class name

# collect true labels and predictions from the test set
y_true = []
y_pred = []

test_dir = Path("building_dataset/test")
class_names = sorted([d.name for d in test_dir.iterdir() if d.is_dir()])

for label_idx, class_name in enumerate(class_names):
    class_dir = test_dir / class_name
    for img_path in class_dir.iterdir():
        if img_path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff'):
            result = model.predict(str(img_path), verbose=False)[0]
            y_true.append(label_idx)
            y_pred.append(result.probs.top1)

# calculate F1 score
f1_macro = f1_score(y_true, y_pred, average="macro")
f1_per_class = f1_score(y_true, y_pred, average=None)

print(f"Macro F1 Score: {f1_macro:.4f}")
for idx in range(len(f1_per_class)):
    print(f"  {class_names[idx]}: F1 = {f1_per_class[idx]:.4f}")

print("\nFull Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names[:len(f1_per_class)]))