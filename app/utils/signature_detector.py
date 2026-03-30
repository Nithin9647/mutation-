# app/utils/signature_detector.py
import logging
from typing import List
import cv2
import numpy as np
from PIL import Image
from .ocr_engine import encode_signature
from ..schemas.page_output import Signature

log = logging.getLogger(__name__)

def detect_signatures(pil_image: Image.Image) -> List[Signature]:
    """
    Very fast signature detector – works for the typical bottom‑right
    handwritten block on vendor forms.
    Returns a list of `Signature` objects (bbox + base64 PNG).
    """
    gray = np.array(pil_image.convert("L"))
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    h, w = gray.shape
    signatures: List[Signature] = []

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if area < 4000:                     # tiny specks ignored
            continue
        if cw / max(ch, 1) < 3.0:            # signatures are wide
            continue
        if y < 0.5 * h:                      # usually in the lower half
            continue

        crop = pil_image.crop((x, y, x + cw, y + ch))
        sig_blob = encode_signature(crop)
        signatures.append(Signature(bbox=(x, y, x + cw, y + ch), image_base64=sig_blob))

    log.info(f"Signature detector found {len(signatures)} region(s)")
    return signatures
