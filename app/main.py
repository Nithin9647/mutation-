# app/main.py
import logging
from pathlib import Path
# Add this to the existing imports in app/main.py
from fastapi import Response  # Add this line

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# app/main.py - Make sure this import is present
import logging
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Response  # Added Response here
from fastapi.middleware.cors import CORSMiddleware

# ... rest of your imports

# ----------------------------------------------------------------------
# 1️⃣  FastAPI application – **must be defined before any @app.xxx decorator**
# ----------------------------------------------------------------------
app = FastAPI(
    title="Telugu Form OCR – Maximal (Detectron2‑free)",
    version="0.5.0",
    description=(
        "Upload a PDF (Telugu vendor form) → get a structured JSON "
        "with printed/hand‑written fields, tables and signature images. "
        "Also provides a full‑text `/search` endpoint."
    ),
)

# ----------------------------------------------------------------------
# 2️⃣  Optional CORS (useful while developing locally)
# ----------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # change to your domain(s) in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------------------------------------------
# 3️⃣  Import after the `app` object is created (prevents circular imports)
# ----------------------------------------------------------------------
from .pipeline import process_pdf                     # ✅ after `app` exists
from .schemas.page_output import PageOutput
# Use an **absolute** import for the sibling `search` package.
# The repository root is on sys.path, so `search` can be imported directly.
from search.query import search_documents

log = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# 4️⃣  OCR endpoint – POST /ocr/pdf
# ----------------------------------------------------------------------
@app.post(
    "/ocr/pdf",
    response_model=list[PageOutput],
    summary="Convert a PDF form into structured JSON",
    description=(
        "Upload a PDF (must end with `.pdf`). The service runs the full OCR "
        "pipeline (PDF → PNG → enhancement → layout → OCR → tables → signatures) "
        "and returns a list of `PageOutput` objects – one per page."
    ),
)
async def ocr_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    # Store the uploaded file temporarily
    data = await file.read()
    tmp_path = Path("/tmp") / file.filename
    tmp_path.write_bytes(data)

    try:
        pages = process_pdf(tmp_path, dpi=300)   # you can expose `dpi` as a query‑param if you like
    except Exception as exc:
        log.exception("OCR pipeline failed")
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        # Clean‑up the temp file (ignore errors)
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    return pages

# Add this to app/main.py (after the existing ocr_pdf endpoint)
@app.post("/ocr/pdf/text", summary="Convert PDF to raw text")
async def ocr_pdf_text(file: UploadFile = File(...)):
    """Extract raw text from PDF and return as plain text."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    # Store the uploaded file temporarily
    data = await file.read()
    tmp_path = Path("/tmp") / file.filename
    tmp_path.write_bytes(data)

    try:
        pages = process_pdf(tmp_path, dpi=300)
        
        # Extract all text from the JSON response
        all_text = []
        for page in pages:
            # Add page header
            all_text.append(f"\n--- PAGE {page.page_number} ---\n")
            
            # Add field text
            for field in page.fields:
                if field.value.strip():
                    all_text.append(f"{field.name}: {field.value}")
            
            # Add table text
            for table in page.tables:
                all_text.append("\nTABLE:")
                for row in table.rows:
                    all_text.append(" | ".join(cell for cell in row.cells if cell.strip()))
            
            # Add signature indicators (no actual text content)
            for i, sig in enumerate(page.signatures):
                all_text.append(f"[SIGNATURE {i+1} - see base64 image data]")
        
        # Join all text with newlines
        full_text = "\n".join(all_text)
        return Response(content=full_text, media_type="text/plain; charset=utf-8")
        
    except Exception as exc:
        log.exception("OCR pipeline failed")
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        # Clean-up the temp file
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

# ----------------------------------------------------------------------
# 5️⃣  Search endpoint – GET /search?q=keyword
# ----------------------------------------------------------------------
@app.get(
    "/search",
    response_model=list[PageOutput],
    summary="Full‑text search over all indexed pages",
)
async def search(q: str = Query(..., description="Search term (matches any field, table cell, or OCR text)")):
    """
    Returns all `PageOutput` pages that contain the query string.
    The underlying engine is either **SQLite‑FTS5** (default) or **Elasticsearch**
    depending on the `SEARCH_BACKEND` variable in `.env`.
    """
    return search_documents(q)
