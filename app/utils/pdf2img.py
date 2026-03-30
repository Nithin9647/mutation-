# app/utils/pdf2img.py
import logging
from pathlib import Path
from typing import List
from pdf2image import convert_from_path

log = logging.getLogger(__name__)

def pdf2png(pdf_path: Path, dpi: int = 300) -> List[Path]:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    images = convert_from_path(str(pdf_path), dpi=dpi)

    out_paths: List[Path] = []
    for i, img in enumerate(images, start=1):
        out_path = pdf_path.parent / f"{pdf_path.stem}_page_{i}.png"
        img.save(out_path, format="PNG")
        out_paths.append(out_path)
    return out_paths
