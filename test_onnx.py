import cv2
import numpy as np
import onnxruntime as ort


def yolo_postprocess(outputs, orig_w, orig_h, conf_thres=0.25, iou_thres=0.5):
    preds = outputs[0]
    preds = preds[0]

    preds = preds[preds[:, 4] > conf_thres]

    if len(preds) == 0:
        return []

    boxes = preds[:, :4]
    scores = preds[:, 4]
    class_ids = preds[:, 5].astype(int)

    boxes[:, 0] *= orig_w / 640
    boxes[:, 2] *= orig_w / 640
    boxes[:, 1] *= orig_h / 640
    boxes[:, 3] *= orig_h / 640

    keep = nms(boxes, scores, iou_thres)

    final = []
    for i in keep:
        x1, y1, x2, y2 = boxes[i]
        final.append({
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "confidence": float(scores[i]),
            "class_id": int(class_ids[i])
        })
    return final


def nms(boxes, scores, iou_thres):
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        remain = np.where(iou < iou_thres)[0]
        order = order[remain + 1]

    return keep


session = ort.InferenceSession("last.onnx")
input_name = session.get_inputs()[0].name

img0 = cv2.imread("11.jpg")
orig_h, orig_w = img0.shape[:2]

img = cv2.resize(img0, (640, 640))
img = img[:, :, ::-1] / 255.0
img = img.transpose(2, 0, 1)[None].astype(np.float32)

outputs = session.run(None, {input_name: img})

results = yolo_postprocess(outputs, orig_w, orig_h)

print(results)
