# core/utils.py
import os
import uuid
import json
from typing import Dict, Any
from pypdf import PdfReader

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

def save_uploaded_file(uploaded_file) -> str:
    """
    Save a Streamlit UploadedFile and return local path.
    """
    filename = f"{uuid.uuid4().hex}_{uploaded_file.name}"
    out_path = os.path.join(UPLOAD_DIR, filename)
    with open(out_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return out_path

def extract_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = []
    for p in reader.pages:
        pages.append(p.extract_text() or "")
    return "\n\n".join(pages)
