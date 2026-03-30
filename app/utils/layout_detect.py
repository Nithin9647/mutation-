import logging
from pathlib import Path
from typing import List, Dict, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

log = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# 1️⃣ Enhanced YOLO model for layout detection
# ----------------------------------------------------------------------
_YOLO_MODEL = None
_YOLO_CONF_THRESH = 0.35
_LABEL_MAP = {
    0: "field", 
    1: "table", 
    2: "signature"
}

def _load_yolo():
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        try:
            from ultralytics import YOLO
            weights_path = Path(__file__).parent / "pretrained" / "yolo_form_layout_text.pt"
            
            if not weights_path.is_file():
                log.info("Using generic YOLOv8x model for layout detection")
                _YOLO_MODEL = YOLO('yolov8x.pt')
                return _YOLO_MODEL
            
            _YOLO_MODEL = YOLO(str(weights_path))
            log.info("YOLO layout detection model loaded")
        except Exception as exc:
            log.error(f"Failed to load YOLO: {exc}")
            # Create dummy model as last resort
            class DummyYOLO:
                def __call__(self, *args, **kwargs):
                    class DummyResult:
                        def __init__(self): 
                            self.boxes = []
                    return [DummyResult()]
            _YOLO_MODEL = DummyYOLO()
    
    return _YOLO_MODEL

def _detect_with_yolo(pil_img: Image.Image) -> List[Dict]:
    model = _load_yolo()
    img_np = np.array(pil_img.convert("RGB"))[:, :, ::-1]  # RGB→BGR
    
    try:
        results = model(img_np, conf=_YOLO_CONF_THRESH, iou=0.45, device="cpu")
        detections: List[Dict] = []
        
        if hasattr(results[0], 'boxes') and results[0].boxes is not None:
            for pred in results[0].boxes:
                x0, y0, x1, y1 = map(int, pred.xyxy[0].tolist())
                cls_id = int(pred.cls[0].item())
                
                # Map to our label system
                if cls_id in _LABEL_MAP:
                    label = _LABEL_MAP[cls_id]
                    detections.append({"bbox": (x0, y0, x1, y1), "label": label})
                else:
                    # Handle any additional classes the model might detect
                    detections.append({"bbox": (x0, y0, x1, y1), "label": "field"})
                    
    except Exception as exc:
        log.warning(f"YOLO detection failed: {exc}")
        return []
    
    return detections

# ----------------------------------------------------------------------
# 2️⃣ Public API
# ----------------------------------------------------------------------
def detect_layout(pil_img: Image.Image, *, use_gpu: bool = False) -> List[Dict]:
    """
    Detect layout elements using YOLO model.
    Returns list of dicts with "bbox" and "label".
    """
    return _detect_with_yolo(pil_img)
