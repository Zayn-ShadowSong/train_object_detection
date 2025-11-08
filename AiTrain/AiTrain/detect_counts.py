from ultralytics import YOLO
from collections import Counter
from pathlib import Path
import csv, json

MODEL_PATH   = r"<YOUR_PATH>\my_model\weights\my_model.pt"
IMAGE_FOLDER = r"<YOUR_PATH>\my_model\images_to_test"
OUTPUT_DIR   = r"<YOUR_PATH>\my_model\results\counts"
DEVICE       = 0
CONF         = 0.25
IMGSZ        = 640

out_dir = Path(OUTPUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)
model = YOLO(MODEL_PATH)
results = model.predict(source=IMAGE_FOLDER, conf=CONF, imgsz=IMGSZ, device=DEVICE, save=False)

summary, classes = {}, set()
for r in results:
    name = Path(r.path).name if r.path else "unknown"
    if not r.boxes or r.boxes.cls is None:
        summary[name] = {"total":0,"per_class":{}}
        continue
    ids = [int(i) for i in r.boxes.cls.cpu().numpy().tolist()]
    cnt = Counter(ids)
    per = {model.names[k]: int(v) for k,v in cnt.items()}
    classes |= set(per.keys())
    summary[name] = {"total": int(sum(cnt.values())), "per_class": per}

# JSON
(out_dir/"counts.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

# CSV (wide)
classes = sorted(classes)
with (out_dir/"counts_wide.csv").open("w", newline="", encoding="utf-8") as f:
    import csv
    w = csv.writer(f); w.writerow(["Image","Total"]+classes)
    for img, data in summary.items():
        row = [img, data["total"]] + [data["per_class"].get(c,0) for c in classes]
        w.writerow(row)

print("Saved:", out_dir)
