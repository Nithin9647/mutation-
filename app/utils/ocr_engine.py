import base64
import io
import logging
import os
from typing import List, Dict, Literal
from PIL import Image
import numpy as np
import easyocr
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch

log = logging.getLogger(__name__)

# --------------------------------------------------------------
# OCR Models and Initialization
# --------------------------------------------------------------
EASY_OCR_READER = None
HANDWRITTEN_TROCR_MODEL = None
HANDWRITTEN_PROCESSOR = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _init_easy_ocr():
    global EASY_OCR_READER
    if EASY_OCR_READER is None:
        try:
            log.info("Initializing EasyOCR for Telugu text recognition...")
            EASY_OCR_READER = easyocr.Reader(
                ['te'], 
                gpu=True if os.environ.get("USE_GPU", "false").lower() == "true" else False,
                model_storage_directory="./models"
            )
            log.info("EasyOCR initialized with Telugu language support")
        except Exception as exc:
            log.error(f"Failed to initialize EasyOCR: {exc}")
            EASY_OCR_READER = None

def _init_handwritten_ocr():
    global HANDWRITTEN_TROCR_MODEL, HANDWRITTEN_PROCESSOR
    
    if HANDWRITTEN_TROCR_MODEL is not None:
        return
    
    try:
        log.info("Loading TrOCR model for handwritten Telugu text...")
        # Using a Telugu-specific handwritten text model
        model_name = "AKshat/telugu-handwritten-ocr"
        
        # Try to load from Hugging Face
        try:
            HANDWRITTEN_PROCESSOR = TrOCRProcessor.from_pretrained(model_name)
            HANDWRITTEN_TROCR_MODEL = VisionEncoderDecoderModel.from_pretrained(model_name).to(DEVICE).eval()
            log.info("TrOCR handwritten text model loaded")
        except Exception as hf_exc:
            log.warning(f"Failed to load from Hugging Face: {hf_exc}")
            # Fallback to generic handwritten model
            log.info("Falling back to generic TrOCR handwritten model...")
            model_name = "microsoft/trocr-base-handwritten"
            HANDWRITTEN_PROCESSOR = TrOCRProcessor.from_pretrained(model_name)
            HANDWRITTEN_TROCR_MODEL = VisionEncoderDecoderModel.from_pretrained(model_name).to(DEVICE).eval()
            log.info("Generic TrOCR handwritten model loaded")
    except Exception as exc:
        log.error(f"Failed to initialize TrOCR handwritten model: {exc}")
        HANDWRITTEN_TROCR_MODEL = None
        HANDWRITTEN_PROCESSOR = None

def is_handwritten(region: Image.Image) -> bool:
    """Simple heuristic to determine if text is handwritten"""
    # Convert to grayscale
    gray = region.convert('L')
    img_np = np.array(gray)
    
    # Calculate text density (handwritten text often has lower density)
    _, binary = cv2.threshold(img_np, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    text_density = np.sum(binary) / (binary.shape[0] * binary.shape[1])
    
    # Check stroke characteristics (handwritten text has more irregular strokes)
    # Simple edge detection
    edges = cv2.Canny(img_np, 100, 200)
    edge_density = np.sum(edges) / (edges.shape[0] * edges.shape[1])
    
    # Handwritten text typically has lower text density and higher edge density
    return text_density < 0.2 and edge_density > 0.05

def recognize_text(region: Image.Image, region_type: Literal["printed", "handwritten"]) -> str:
    """Text recognition using appropriate model based on text type"""
    # First, try to determine if it's handwritten if not specified
    if region_type == "printed" or region_type == "handwritten":
        text_type = region_type
    else:
        text_type = "handwritten" if is_handwritten(region) else "printed"
    
    if text_type == "handwritten":
        # Use TrOCR for handwritten text
        _init_handwritten_ocr()
        
        if HANDWRITTEN_TROCR_MODEL is None or HANDWRITTEN_PROCESSOR is None:
            log.warning("Falling back to EasyOCR for handwritten text")
            return _recognize_with_easy_ocr(region)
        
        return _recognize_with_trocr(region, "handwritten")
    else:
        # Use EasyOCR for printed text
        return _recognize_with_easy_ocr(region)

def _recognize_with_easy_ocr(region: Image.Image) -> str:
    """Text recognition using EasyOCR"""
    _init_easy_ocr()
    
    if EASY_OCR_READER is None:
        return "[OCR UNAVAILABLE]"
    
    try:
        # Convert PIL image to numpy array
        img_np = np.array(region)
        
        # Process the image
        results = EASY_OCR_READER.readtext(img_np, detail=0)
        
        # Combine all detected text
        text = " ".join(results) if results else ""
        return text.strip()
    except Exception as exc:
        log.error(f"EasyOCR recognition failed: {exc}")
        return "[RECOGNITION FAILED]"

def _recognize_with_trocr(region: Image.Image, model_type: str) -> str:
    """Text recognition using TrOCR model"""
    try:
        # Convert to RGB if needed
        if region.mode != 'RGB':
            region = region.convert('RGB')
            
        # Process image
        pixel_values = HANDWRITTEN_PROCESSOR(images=region, return_tensors="pt").pixel_values.to(DEVICE)
        
        # Generate text
        with torch.no_grad():
            generated_ids = HANDWRITTEN_TROCR_MODEL.generate(
                pixel_values,
                max_length=100,
                num_beams=5,
                early_stopping=True
            )
        
        # Decode the text
        text = HANDWRITTEN_PROCESSOR.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # Clean up the text
        text = text.replace("\n", " ").strip()
        return text
    except Exception as exc:
        log.error(f"TrOCR recognition failed: {exc}")
        return "[RECOGNITION FAILED]"

def encode_signature(pil_image: Image.Image) -> str:
    """Return data-URI PNG of signature."""
    try:
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/png;base64,{b64}"
    except Exception as e:
        log.error(f"Signature encoding failed: {e}")
        return "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="  # 1x1 transparent pixel

# -------------------- Public façade --------------------
def run_ocr(pil_image: Image.Image, region_type: Literal["printed", "handwritten", "signature"]) -> str:
    if region_type == "signature":
        return encode_signature(pil_image)
    
    # For printed/handwritten, use the appropriate vision model
    return recognize_text(pil_image, region_type)

def ocr_page(pil_image: Image.Image) -> List[Dict]:
    """Full-page OCR using EasyOCR → list of tokens with text and bbox."""
    _init_easy_ocr()
    
    if EASY_OCR_READER is None:
        return []
    
    try:
        img_np = np.array(pil_image)
        results = EASY_OCR_READER.readtext(img_np, detail=1)
        
        tokens = []
        for (bbox, text, prob) in results:
            # Convert bbox format from EasyOCR to our format
            # EasyOCR bbox: [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
            x_coords = [point[0] for point in bbox]
            y_coords = [point[1] for point in bbox]
            bbox_final = (min(x_coords), min(y_coords), max(x_coords), max(y_coords))
            
            tokens.append({
                "text": text,
                "bbox": bbox_final,
                "conf": float(prob)
            })
        
        return tokens
    except Exception as exc:
        log.error(f"Page OCR failed: {exc}")
        return []
