from ultralytics import YOLO

MODEL_PATH = "last.pt"
model = YOLO(MODEL_PATH)
model.export(
    format="onnx",
    opset=20,
    dynamic=True
)
