"""
Detection engine for AI Traffic Analysis System
- Fixes float32 JSON serialization
- Model cached globally (loads once, reuses forever)
- Works fully offline after first model download
"""

import os
import time
from datetime import datetime
from collections import Counter, defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

# ================================================================
# CONFIG
# ================================================================
CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45
MODEL_PATH = "yolov8x.pt"

COCO_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
    5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
    10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
    14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep',
    19: 'cow', 20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe',
    24: 'backpack', 25: 'umbrella', 26: 'handbag', 27: 'tie',
    28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard',
    32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove',
    36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
    40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon',
    45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange',
    50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut',
    55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed',
    60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse',
    65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave',
    69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator',
    73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors',
    77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'
}

VEHICLE_CLASS_IDS = {1, 2, 3, 4, 5, 6, 7, 8}

CLASS_COLORS = {
    'person': (180, 120, 60), 'bicycle': (50, 200, 200),
    'car': (50, 180, 50), 'motorcycle': (0, 165, 255),
    'airplane': (255, 100, 100), 'bus': (0, 100, 255),
    'train': (200, 60, 200), 'truck': (0, 200, 150),
    'boat': (200, 200, 50), 'traffic light': (0, 255, 255),
    'fire hydrant': (0, 0, 200), 'stop sign': (50, 50, 220),
    'bench': (160, 160, 100),
}

# ================================================================
# GLOBAL MODEL
# ================================================================
_model = None
_model_loaded = False


def load_model():
    global _model, _model_loaded
    if _model_loaded:
        return _model
    print("[ENGINE] Loading detection model: {}".format(MODEL_PATH))
    if os.path.exists(MODEL_PATH):
        print("[ENGINE] Model found locally - loading offline")
    else:
        print("[ENGINE] Model not found - downloading (one-time only)...")
    _model = YOLO(MODEL_PATH)
    _model_loaded = True
    print("[ENGINE] Model ready")
    return _model


def get_model():
    global _model, _model_loaded
    if not _model_loaded:
        return load_model()
    return _model


# ================================================================
# SAFE TYPE CONVERSION
# ================================================================
def to_python(val):
    if isinstance(val, (np.integer,)):
        return int(val)
    elif isinstance(val, (np.floating,)):
        return float(val)
    elif isinstance(val, np.ndarray):
        return val.tolist()
    elif isinstance(val, (list, tuple)):
        return [to_python(v) for v in val]
    elif isinstance(val, dict):
        return {k: to_python(v) for k, v in val.items()}
    return val


def safe_float(val, decimals=4):
    return round(float(val), decimals)


def safe_int(val):
    return int(val)


# ================================================================
# DRAWING
# ================================================================
def get_color_for_class(class_name, class_id):
    if class_name in CLASS_COLORS:
        return CLASS_COLORS[class_name]
    np.random.seed(class_id * 7 + 13)
    return tuple(int(c) for c in np.random.randint(80, 220, size=3))


def draw_clean_box(img, box, label, confidence, color):
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = img.shape[:2]
    thickness = 1 if max(h, w) < 800 else 2
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    tick_len = max(6, min(15, int(min(x2 - x1, y2 - y1) * 0.12)))
    tt = thickness + 1
    cv2.line(img, (x1, y1), (x1 + tick_len, y1), color, tt, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + tick_len), color, tt, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - tick_len, y1), color, tt, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + tick_len), color, tt, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + tick_len, y2), color, tt, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - tick_len), color, tt, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - tick_len, y2), color, tt, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - tick_len), color, tt, cv2.LINE_AA)
    text = "{} {:.0f}%".format(label, confidence * 100)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.35 if max(h, w) < 800 else 0.42
    (tw, th_t), _ = cv2.getTextSize(text, font, fs, 1)
    px, py = 4, 2
    ly1 = max(0, y1 - th_t - 2 * py)
    ly2 = y1
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, ly1), (x1 + tw + 2 * px, ly2), color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
    cv2.putText(img, text, (x1 + px, ly2 - py - 1), font, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_summary_panel(img, total_obj, total_veh, veh_counts):
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.33 if max(h, w) < 800 else 0.38
    lh = 16 if max(h, w) < 800 else 18
    lines = []
    lines.append(("Objects: {}".format(total_obj), (200, 230, 255)))
    lines.append(("Vehicles: {}".format(total_veh), (100, 255, 100)))
    for vt, c in sorted(veh_counts.items(), key=lambda x: x[1], reverse=True):
        lines.append(("  {}: {}".format(vt, c), (180, 220, 180)))
    pad = 8
    max_tw = 0
    for t, _ in lines:
        (tw, _), _ = cv2.getTextSize(t, font, fs, 1)
        max_tw = max(max_tw, tw)
    pw = max_tw + 2 * pad + 4
    ph = len(lines) * lh + 2 * pad
    overlay = img.copy()
    cv2.rectangle(overlay, (6, 6), (6 + pw, 6 + ph), (30, 30, 30), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    cv2.rectangle(img, (6, 6), (6 + pw, 6 + ph), (100, 100, 100), 1, cv2.LINE_AA)
    for i, (t, c) in enumerate(lines):
        y = 6 + pad + (i + 1) * lh - 4
        cv2.putText(img, t, (6 + pad, y), font, fs, c, 1, cv2.LINE_AA)
    return img


# ================================================================
# UTILITY
# ================================================================
def calculate_area(box):
    x1, y1, x2, y2 = box
    return float((x2 - x1) * (y2 - y1))


def calculate_aspect_ratio(box):
    x1, y1, x2, y2 = box
    w = float(x2 - x1)
    h = float(y2 - y1)
    return round(w / h, 3) if h > 0 else 0.0


def get_box_center(box):
    x1, y1, x2, y2 = box
    return [round(float((x1 + x2) / 2), 1), round(float((y1 + y2) / 2), 1)]


def get_quadrant(center, img_w, img_h):
    cx, cy = center
    horiz = "Left" if cx < img_w / 3 else ("Center" if cx < 2 * img_w / 3 else "Right")
    vert = "Top" if cy < img_h / 3 else ("Middle" if cy < 2 * img_h / 3 else "Bottom")
    return "{}-{}".format(vert, horiz)


def estimate_relative_size(box_area, img_area):
    ratio = box_area / img_area
    if ratio > 0.25:
        return "Very Large"
    elif ratio > 0.10:
        return "Large"
    elif ratio > 0.03:
        return "Medium"
    elif ratio > 0.01:
        return "Small"
    else:
        return "Very Small"


# ================================================================
# MAIN DETECTION
# ================================================================
def run_detection(input_path, output_dir):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_image_name = "output_{}.jpg".format(timestamp)
    output_image_path = os.path.join(output_dir, output_image_name)
    log_name = "log_{}.txt".format(timestamp)
    log_path = os.path.join(output_dir, log_name)
    vehicle_dir_name = "vehicles_{}".format(timestamp)
    crops_dir_name = "crops_{}".format(timestamp)
    vehicle_dir = os.path.join(output_dir, vehicle_dir_name)
    crops_dir = os.path.join(output_dir, crops_dir_name)
    os.makedirs(vehicle_dir, exist_ok=True)
    os.makedirs(crops_dir, exist_ok=True)

    img = cv2.imread(input_path)
    if img is None:
        return {"error": "Cannot read image file."}

    img_h, img_w, img_ch = img.shape
    img_area = float(img_h * img_w)

    t0 = time.time()
    model = get_model()
    load_time = time.time() - t0

    t0 = time.time()
    results = model.predict(
        source=input_path,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        verbose=False,
        imgsz=1280
    )
    infer_time = time.time() - t0

    result = results[0]
    boxes = result.boxes

    all_detections = []
    vehicle_detections = []
    non_vehicle_detections = []
    class_counter = Counter()
    vehicle_class_counter = Counter()
    confidence_by_class = defaultdict(list)

    for i, box in enumerate(boxes):
        class_id = safe_int(box.cls[0])
        confidence = safe_float(box.conf[0])
        bbox_raw = box.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = [float(v) for v in bbox_raw]
        class_name = COCO_CLASSES.get(class_id, "class_{}".format(class_id))
        area = calculate_area([x1, y1, x2, y2])
        ar = calculate_aspect_ratio([x1, y1, x2, y2])
        center = get_box_center([x1, y1, x2, y2])
        quadrant = get_quadrant(center, img_w, img_h)
        rel_size = estimate_relative_size(area, img_area)
        is_vehicle = class_id in VEHICLE_CLASS_IDS

        det = {
            "id": i + 1,
            "class_id": class_id,
            "class_name": str(class_name),
            "confidence": safe_float(confidence, 4),
            "confidence_pct": safe_float(confidence * 100, 1),
            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "width": round(float(x2 - x1), 1),
            "height": round(float(y2 - y1), 1),
            "area_pixels": round(area, 1),
            "area_percentage": round(float(area / img_area * 100), 3),
            "aspect_ratio": float(ar),
            "center": center,
            "quadrant": str(quadrant),
            "relative_size": str(rel_size),
            "is_vehicle": bool(is_vehicle),
            "crop_file": None,
            "vehicle_crop_file": None
        }

        all_detections.append(det)
        class_counter[class_name] += 1
        confidence_by_class[class_name].append(confidence)

        if is_vehicle:
            vehicle_detections.append(det)
            vehicle_class_counter[class_name] += 1
        else:
            non_vehicle_detections.append(det)

    output_img = img.copy()
    vehicle_idx = defaultdict(int)
    all_idx = defaultdict(int)
    extracted_vehicle_files = []
    extracted_all_files = []

    for det in all_detections:
        color = get_color_for_class(det["class_name"], det["class_id"])
        output_img = draw_clean_box(output_img, det["bbox"], det["class_name"], det["confidence"], color)

        bx = det["bbox"]
        pad = 5
        cx1 = max(0, int(bx[0]) - pad)
        cy1 = max(0, int(bx[1]) - pad)
        cx2 = min(img_w, int(bx[2]) + pad)
        cy2 = min(img_h, int(bx[3]) + pad)
        crop = img[cy1:cy2, cx1:cx2]

        if crop.size > 0:
            all_idx[det["class_name"]] += 1
            fname = "{}_{}_{:.0f}.jpg".format(
                det["class_name"].replace(" ", "_"),
                all_idx[det["class_name"]],
                det["confidence"] * 100)
            fpath = os.path.join(crops_dir, fname)
            cv2.imwrite(fpath, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            extracted_all_files.append(str(fname))
            det["crop_file"] = str(fname)

            if det["is_vehicle"]:
                vehicle_idx[det["class_name"]] += 1
                vfname = "{}_{}_{:.0f}.jpg".format(
                    det["class_name"].replace(" ", "_"),
                    vehicle_idx[det["class_name"]],
                    det["confidence"] * 100)
                vfpath = os.path.join(vehicle_dir, vfname)
                cv2.imwrite(vfpath, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                extracted_vehicle_files.append(str(vfname))
                det["vehicle_crop_file"] = str(vfname)

    output_img = draw_summary_panel(
        output_img, len(all_detections),
        len(vehicle_detections), dict(vehicle_class_counter)
    )
    cv2.imwrite(output_image_path, output_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    class_stats = []
    for cls_name, count in sorted(class_counter.items(), key=lambda x: x[1], reverse=True):
        confs = confidence_by_class[cls_name]
        class_stats.append({
            "name": str(cls_name),
            "count": int(count),
            "avg_conf": safe_float(np.mean(confs), 4),
            "min_conf": safe_float(np.min(confs), 4),
            "max_conf": safe_float(np.max(confs), 4),
            "is_vehicle": bool(cls_name in [COCO_CLASSES.get(vid, "") for vid in VEHICLE_CLASS_IDS])
        })

    vehicle_breakdown = []
    for vtype, cnt in sorted(vehicle_class_counter.items(), key=lambda x: x[1], reverse=True):
        pct = float(cnt) / float(len(vehicle_detections)) * 100.0 if vehicle_detections else 0.0
        vehicle_breakdown.append({
            "type": str(vtype),
            "count": int(cnt),
            "percentage": round(pct, 1)
        })

    all_confs = [d["confidence"] for d in all_detections] if all_detections else [0.0]
    veh_confs = [d["confidence"] for d in vehicle_detections] if vehicle_detections else [0.0]

    _write_log(log_path, all_detections, vehicle_detections, non_vehicle_detections,
               class_counter, vehicle_class_counter, confidence_by_class,
               img_w, img_h, img_ch, img_area, input_path,
               output_image_name, load_time, infer_time,
               extracted_vehicle_files, extracted_all_files)

    traffic_density = "Low"
    veh_count = len(vehicle_detections)
    if veh_count > 15:
        traffic_density = "Very High"
    elif veh_count > 10:
        traffic_density = "High"
    elif veh_count > 5:
        traffic_density = "Moderate"
    elif veh_count > 2:
        traffic_density = "Low"
    else:
        traffic_density = "Minimal"

    fps = safe_float(1.0 / infer_time, 2) if infer_time > 0 else 0.0

    response = {
        "success": True,
        "timestamp": str(datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
        "output_image": str(output_image_name),
        "log_file": str(log_name),
        "vehicle_crops_dir": str(vehicle_dir_name),
        "all_crops_dir": str(crops_dir_name),
        "image_info": {
            "width": int(img_w),
            "height": int(img_h),
            "channels": int(img_ch),
            "total_pixels": int(img_h * img_w),
            "file_size_kb": round(float(os.path.getsize(input_path) / 1024), 1)
        },
        "summary": {
            "total_objects": int(len(all_detections)),
            "total_vehicles": int(len(vehicle_detections)),
            "total_non_vehicles": int(len(non_vehicle_detections)),
            "unique_classes": int(len(class_counter)),
            "unique_vehicle_types": int(len(vehicle_class_counter)),
            "traffic_density": str(traffic_density)
        },
        "performance": {
            "model_load_time": safe_float(load_time, 3),
            "inference_time": safe_float(infer_time, 3),
            "total_time": safe_float(load_time + infer_time, 3),
            "fps": fps
        },
        "confidence_stats": {
            "all": {
                "mean": safe_float(np.mean(all_confs), 4),
                "median": safe_float(np.median(all_confs), 4),
                "min": safe_float(np.min(all_confs), 4),
                "max": safe_float(np.max(all_confs), 4),
                "std": safe_float(np.std(all_confs), 4)
            },
            "vehicles": {
                "mean": safe_float(np.mean(veh_confs), 4),
                "median": safe_float(np.median(veh_confs), 4),
                "min": safe_float(np.min(veh_confs), 4),
                "max": safe_float(np.max(veh_confs), 4),
                "std": safe_float(np.std(veh_confs), 4)
            }
        },
        "vehicle_breakdown": vehicle_breakdown,
        "class_stats": class_stats,
        "detections": all_detections,
        "vehicle_detections": vehicle_detections,
        "extracted_vehicles": [str(f) for f in extracted_vehicle_files],
        "extracted_all": [str(f) for f in extracted_all_files]
    }

    return to_python(response)


def _write_log(log_path, all_det, veh_det, nonveh_det,
               class_counter, veh_counter, conf_by_class,
               img_w, img_h, img_ch, img_area, input_path,
               output_name, load_time, infer_time,
               veh_files, all_files):
    sep = "=" * 80
    sep2 = "-" * 80
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(sep + "\n AI TRAFFIC ANALYSIS - DETECTION LOG\n" + sep + "\n\n")
        f.write(sep2 + "\n RUN INFORMATION\n" + sep2 + "\n")
        f.write(" Timestamp : {}\n".format(datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
        f.write(" Input : {}\n".format(input_path))
        f.write(" Output : {}\n".format(output_name))
        f.write(" Model : YOLOv8x\n")
        f.write(" Confidence Threshold: {}\n".format(CONFIDENCE_THRESHOLD))
        f.write(" IoU Threshold : {}\n".format(IOU_THRESHOLD))
        f.write(" Model Load Time : {:.3f}s\n".format(load_time))
        f.write(" Inference Time : {:.3f}s\n\n".format(infer_time))
        f.write(sep2 + "\n IMAGE\n" + sep2 + "\n")
        f.write(" Size: {}x{} | {} ch | {:,} px | {:.1f} KB\n\n".format(
            img_w, img_h, img_ch, int(img_area), os.path.getsize(input_path) / 1024))
        f.write(sep2 + "\n SUMMARY\n" + sep2 + "\n")
        f.write(" Total Objects : {}\n".format(len(all_det)))
        f.write(" Vehicles : {}\n".format(len(veh_det)))
        f.write(" Non-Vehicles : {}\n".format(len(nonveh_det)))
        f.write(" Unique Classes : {}\n\n".format(len(class_counter)))
        if veh_det:
            f.write(sep2 + "\n VEHICLES\n" + sep2 + "\n")
            for vt, c in sorted(veh_counter.items(), key=lambda x: x[1], reverse=True):
                f.write("  {:<15} {:<8} {:.1f}%\n".format(vt, c, c / len(veh_det) * 100))
            f.write("\n")
        fps = 1.0 / infer_time if infer_time > 0 else 0
        f.write(sep2 + "\n PERFORMANCE\n" + sep2 + "\n")
        f.write(" FPS: {:.2f} | Inference: {:.3f}s\n".format(fps, infer_time))
        f.write(" Vehicle crops: {} | All crops: {}\n\n".format(len(veh_files), len(all_files)))
        f.write(sep + "\n END\n" + sep + "\n")
