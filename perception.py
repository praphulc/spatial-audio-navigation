import cv2
import numpy as np
import torch
from ultralytics import YOLO


def load_models():
    """Load YOLOv11n for object detection and MiDaS Small for monocular depth."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo_model = YOLO("yolo11n.pt")
    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    midas.to(device)
    midas.eval()
    return yolo_model, midas, device


def extract_spatial_objects(img, yolo_model, depth_map, conf_threshold=0.35):
    """Detect objects and compute normalized (X, Y) and estimated Z coordinates."""
    H, W = img.shape[:2]
    spatial_objects = []
    results = yolo_model(img)

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            region = depth_map[y1:y2, x1:x2]
            if region.size == 0:
                continue

            median_depth = float(np.median(region))
            x_norm = (cx - W / 2.0) / (W / 2.0)
            y_norm = -(cy - H / 2.0) / (H / 2.0)
            metric_z = 0.4 + (1.0 - median_depth) * 3.1

            cls_id = int(box.cls[0])
            label = yolo_model.names[cls_id]
            spatial_objects.append(
                {
                    "label": label,
                    "confidence": round(conf, 2),
                    "x": round(x_norm, 2),
                    "y": round(y_norm, 2),
                    "z": round(metric_z, 2),
                }
            )

    return spatial_objects
