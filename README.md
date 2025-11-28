# Forbidden Tools Detector - YOLOv8 Project

This project implements an object detection pipeline to identify illegal tools during online exams using **YOLOv8**. The trained model is prepared for deployment in the scope of a diploma project. The repository includes scripts for training, model conversion to ONNX, and testing both `.pt` and `.onnx` models.

---
## Dataset

The project uses the **Illegal-Tools Dataset**, which contains images of prohibited items commonly found in online exams (e.g., books, mobile phones, earphones, caps, smartwatches, headsets, sunglasses).

The dataset is split into training, validation, and test sets and includes preprocessing such as auto-orientation, resizing to 640×640, and image augmentations.

https://www.kaggle.com/datasets/ahmedezzat02/datazeft

---

## Usage

### 1. Training the Model

`train.py` is used to train a YOLOv8 model on the dataset:

```bash
python train.py
```

Key parameters in `train.py`:

* `IMG_SIZE = 640` – Input image size
* `BATCH_SIZE = 16` – Training batch size
* `EPOCHS = 50` – Number of training epochs
* `DEVICE = "cuda"` – Use GPU (set `"cpu"` for CPU training)
* `DATASET_YAML = "illegal_tools.yaml"` – Dataset configuration

Trained models are saved in the `model_out/` folder.

---

## Notes

* Model training resumes from a previous checkpoint (`resume=True`) if available
* Automatic Mixed Precision (`amp=True`) is used for faster training on compatible GPUs
* The project uses **AdamW optimizer** with a cosine learning rate schedule

