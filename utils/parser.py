import os
import fitz  # PyMuPDF
import pdfplumber
import textract
from docx import Document

def extract_text_pdf(path):
    """Extract text from PDF using PyMuPDF."""
    try:
        doc = fitz.open(path)
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        return text
    except Exception as e:
        print(f"[PDF ERROR] {path}: {e}")
        return ""

def extract_text_pdf_plumber(path):
    """Alternative PDF extraction with pdfplumber (for edge cases)."""
    try:
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception as e:
        print(f"[Plumber ERROR] {path}: {e}")
        return ""

def extract_text_docx(path):
    """Extract text from Word DOCX files."""
    try:
        doc = Document(path)
        return "\n".join(para.text for para in doc.paragraphs if para.text.strip())
    except Exception as e:
        print(f"[DOCX ERROR] {path}: {e}")
        return ""

def extract_text_txt(path):
    """Extract text from plain TXT files."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"[TXT ERROR] {path}: {e}")
        return ""

def extract_with_textract(path):
    """Fallback using textract (supports many formats)."""
    try:
        text = textract.process(path)
        return text.decode('utf-8', errors='ignore')
    except Exception as e:
        print(f"[TEXTRACT ERROR] {path}: {e}")
        return ""

def extract_text(path):
    """
    Master extractor function:
    Tries format-specific handlers first, then falls back to textract.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == '.pdf':
        text = extract_text_pdf(path)
        if not text.strip():
            print(f"[INFO] PyMuPDF failed. Trying pdfplumber...")
            text = extract_text_pdf_plumber(path)
    elif ext == '.docx':
        text = extract_text_docx(path)
    elif ext == '.txt':
        text = extract_text_txt(path)
    else:
        print(f"[INFO] Unknown extension '{ext}' — using textract.")
        text = extract_with_textract(path)

    # Final fallback if text is still empty
    if not text.strip():
        print(f"[INFO] Final fallback to textract for {path}")
        text = extract_with_textract(path)

    return text

