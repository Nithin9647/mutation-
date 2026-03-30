# app/schemas/page_output.py
from __future__ import annotations
from typing import List, Tuple, Literal
from pydantic import BaseModel, Field as PydanticField

BBox = Tuple[int, int, int, int]   # (x0, y0, x1, y1) in pixel space


class Field(BaseModel):
    name: str
    value: str
    bbox: BBox
    ocr_type: Literal["printed", "handwritten"] = "printed"


class TableRow(BaseModel):
    cells: List[str]


class Table(BaseModel):
    bbox: BBox
    rows: List[TableRow]


class Signature(BaseModel):
    bbox: BBox
    image_base64: str   # data:image/png;base64,…


class PageOutput(BaseModel):
    page_number: int
    fields: List[Field] = PydanticField(default_factory=list)
    tables: List[Table] = PydanticField(default_factory=list)
    signatures: List[Signature] = PydanticField(default_factory=list)
