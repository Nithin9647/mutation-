import logging
from pathlib import Path
from typing import List

from PIL import Image

from app.settings import settings
from .utils.pdf2img import pdf2png
from .utils.cnn_preprocess import enhance_image
from .utils.layout_detect import detect_layout
from .utils.ocr_engine import ocr_page, run_ocr
from .utils.table_extractor import build_tables_from_tokens
from .utils.signature_detector import detect_signatures
from .utils.validation import validate_page_output
from .schemas.page_output import PageOutput, Field, Table, Signature, TableRow
from search.indexer import index_page

log = logging.getLogger(__name__)

def _process_text_regions(enhanced, layout_boxes):
    """Process text regions detected by the enhanced YOLO model"""
    fields = []
    for box in layout_boxes:
        bbox = box["bbox"]
        region_crop = enhanced.crop(bbox)
        region_type = box["label"]
        
        # Skip non-text regions (tables and signatures are handled separately)
        if region_type not in ["field"]:
            continue
            
        # Determine if it's handwritten or printed
        # This will be handled by the OCR engine based on content
        ocr_type = "handwritten" if is_handwritten(region_crop) else "printed"
        
        # Get the text using vision-based OCR
        text = run_ocr(region_crop, region_type=ocr_type)
        
        # Create field name based on position
        field_name = f"field_{len(fields)+1}"
        
        fields.append(Field(
            name=field_name, 
            value=text, 
            bbox=bbox, 
            ocr_type=ocr_type
        ))
    
    return fields

def is_handwritten(region: Image.Image) -> bool:
    """Simple heuristic to determine if text is handwritten (duplicated from ocr_engine)"""
    try:
        # Convert to grayscale
        gray = region.convert('L')
        img_np = np.array(gray)
        
        # Calculate text density (handwritten text often has lower density)
        _, binary = cv2.threshold(img_np, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        text_density = np.sum(binary) / (binary.shape[0] * binary.shape[1])
        
        # Check stroke characteristics (handwritten text has more irregular strokes)
        edges = cv2.Canny(img_np, 100, 200)
        edge_density = np.sum(edges) / (edges.shape[0] * edges.shape[1])
        
        # Handwritten text typically has lower text density and higher edge density
        return text_density < 0.2 and edge_density > 0.05
    except:
        return False  # Default to printed if detection fails

def process_pdf(pdf_path: Path, *, dpi: int = 300, use_gpu: bool = False) -> List[PageOutput]:
    """Main OCR pipeline with vision-based text recognition."""
    png_paths = pdf2png(pdf_path, dpi=dpi)
    pages: List[PageOutput] = []

    for page_number, png_path in enumerate(png_paths, start=1):
        log.info(f"🖼️ Processing page {page_number}/{len(png_paths)} – {png_path.name}")

        # 1️⃣ Load image
        raw_img = Image.open(png_path).convert("RGB")

        # 2️⃣ Optional enhancement
        if getattr(settings, "DISABLE_ENHANCEMENT", False):
            enhanced = raw_img
            log.info("Enhancement disabled – using raw PNG")
        else:
            enhanced = enhance_image(raw_img)

        # 3️⃣ Layout detection
        if getattr(settings, "DISABLE_LAYOUT_DETECTOR", False):
            layout_boxes: List[dict] = []
            log.info("Layout detection disabled – whole page processing")
        else:
            layout_boxes = detect_layout(enhanced, use_gpu=use_gpu)

        # 4️⃣ Process regions
        fields: List[Field] = []
        tables: List[Table] = []
        signatures: List[Signature] = []

        if not layout_boxes:
            # Whole page as single field
            text = run_ocr(enhanced, region_type="printed")
            fields.append(Field(
                name="full_page", 
                value=text, 
                bbox=(0, 0, enhanced.width, enhanced.height), 
                ocr_type="printed"
            ))
        else:
            # Process fields
            fields.extend(_process_text_regions(enhanced, layout_boxes))
            
            # Process tables
            for box in layout_boxes:
                if box["label"] == "table":
                    bbox = box["bbox"]
                    table_crop = enhanced.crop(bbox)
                    extracted_tables = build_tables_from_tokens(table_crop)
                    for tbl_dict in extracted_tables:
                        rows = [TableRow(cells=row["cells"]) for row in tbl_dict["rows"]]
                        tables.append(Table(bbox=bbox, rows=rows))
            
            # Process signatures
            for box in layout_boxes:
                if box["label"] == "signature":
                    bbox = box["bbox"]
                    sig_crop = enhanced.crop(bbox)
                    sig_blob = run_ocr(sig_crop, region_type="signature")
                    signatures.append(Signature(bbox=bbox, image_base64=sig_blob))

        # 5️⃣ Assemble output
        page = PageOutput(
            page_number=page_number,
            fields=fields,
            tables=tables,
            signatures=signatures,
        )
        validate_page_output(page)
        index_page(page)
        pages.append(page)

    return pages
