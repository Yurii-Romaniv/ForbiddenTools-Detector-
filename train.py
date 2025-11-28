import os

from ultralytics import YOLO

DEVICE = "cuda"
BATCH_SIZE = 16
IMG_SIZE = 640

DATASET_YAML = r"illegal_tools.yaml"


def run_training():
    os.makedirs("model_out", exist_ok=True)
    model = YOLO("last.pt")

    model.train(
        resume=True,
        data=DATASET_YAML,
        imgsz=IMG_SIZE,
        epochs=50,
        batch=BATCH_SIZE,
        workers=0,
        device=DEVICE,
        pretrained=True,
        amp=True,
        cache=True,
        optimizer="AdamW",
        lr0=0.0015,
        cos_lr=True,
        patience=15,
        project="model_out",
        name="illegal_tools_yolo_gpu_fast",
        verbose=True
    )


if __name__ == "__main__":
    run_training()
