from ultralytics import YOLO

model = YOLO("last.pt")
results = model("11.jpg", save=True, conf=0.25)
