# app/utils/table_extractor.py
import logging
import cv2
import numpy as np
from typing import List, Dict
from PIL import Image
from .ocr_engine import ocr_page   # Re‑use the full‑page OCR for each cell

log = logging.getLogger(__name__)

def _detect_grid(pil_img: Image.Image) -> List[List[Dict]]:
    """
    Detect a simple rectangular grid using morphological line extraction.
    Returns a list of rows → list of cell dicts {bbox, text}
    """
    gray = np.array(pil_img.convert("L"))
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY_INV)

    # Horizontal lines
    horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz, iterations=2)

    # Vertical lines
    vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vert, iterations=2)

    grid = cv2.add(horiz, vert)

    # Find cell contours
    contours, _ = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cells = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 30 or h < 20:   # filter tiny noise
            continue
        cells.append((x, y, x + w, y + h))

    if not cells:
        return []

    # Group cells into rows by y‑coordinate tolerance
    cells = sorted(cells, key=lambda b: (b[1], b[0]))
    rows: List[List[Dict]] = []
    cur_row: List[Dict] = []
    cur_y = cells[0][1]
    y_tol = 12

    for (x0, y0, x1, y1) in cells:
        if abs(y0 - cur_y) <= y_tol:
            cur_row.append({"bbox": (x0, y0, x1, y1)})
        else:
            rows.append(sorted(cur_row, key=lambda c: c["bbox"][0]))
            cur_row = [{"bbox": (x0, y0, x1, y1)}]
            cur_y = y0
    rows.append(sorted(cur_row, key=lambda c: c["bbox"][0]))

    # Pad rows so each has the same column count (optional)
    max_cols = max(len(r) for r in rows)
    for r in rows:
        while len(r) < max_cols:
            r.append({"bbox": (0, 0, 0, 0)})

    return rows


def build_tables_from_tokens(page_img: Image.Image) -> List[Dict]:
    """
    High‑level helper used in `pipeline.py`. Takes the **full page** image,
    detects a grid, runs printed OCR on each cell and returns a list of
    tables compatible with the `PageOutput` schema.
    """
    grid_rows = _detect_grid(page_img)
    tables = []

    for rows in grid_rows:
        table_rows = []
        for cell in rows:
            bbox = cell["bbox"]
            if bbox == (0, 0, 0, 0):
                # padded empty cell
                table_rows.append({"cells": [""]})
                continue
            crop = page_img.crop(bbox)
            # Use printed OCR for the cell (fast & accurate for crisp prints)
            token = ocr_page(crop)
            txt = token[0]["text"] if token else ""
            table_rows.append({"cells": [txt]})
        tables.append({"rows": table_rows})

    return tables
