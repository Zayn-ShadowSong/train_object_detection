from ultralytics import YOLO
import os

BASE_DIR    = r"<YOUR_PATH>\my_model"
MODEL_PATH  = os.path.join(BASE_DIR, "weights", "my_model.pt")
IMAGE_FOLDER= os.path.join(BASE_DIR, "images_to_test")
OUT_PROJECT = os.path.join(BASE_DIR, "results")
OUT_NAME    = "test1"
DEVICE      = 0

os.makedirs(IMAGE_FOLDER, exist_ok=True)

model = YOLO(MODEL_PATH)
model.predict(source=IMAGE_FOLDER, save=True, project=OUT_PROJECT, name=OUT_NAME, device=DEVICE)
print(f"Done. See: {os.path.join(OUT_PROJECT, OUT_NAME)}")
