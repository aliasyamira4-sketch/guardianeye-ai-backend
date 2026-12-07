import io
import re
import zipfile
import shutil
from pathlib import Path

import pytesseract
from PIL import Image, ImageOps, UnidentifiedImageError
from pypdf import PdfReader
from docx import Document


# ==========================================
# TESSERACT OCR CONFIGURATION
# ==========================================

# Automatically detect Tesseract.
# Works on Render/Linux when tesseract-ocr is installed.
tesseract_path = shutil.which("tesseract")

if tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_path
else:
    # Windows fallback
    pytesseract.pytesseract.tesseract_cmd = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )


# ==========================================
# FILE CONFIGURATION
# ==========================================

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 200_000
MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".png",
    ".jpg",
    ".jpeg",
}


# ==========================================
# PHISHING DETECTION RULES
# ==========================================

RULES = [
    (
        r"\b(password|verify your account|account suspended|confirm your identity)\b",
        "Requests account credentials or identity verification",
        20,
    ),
    (
        r"\b(urgent|immediately|act now|within 24 hours|final warning)\b",
        "Uses urgent or pressuring language",
        10,
    ),
    (
        r"\b(prize|winner|claim your reward|free money|you have won)\b",
        "Contains a possible prize or reward lure",
        15,
    ),
    (
        r"\b(enable macros|disable antivirus|turn off antivirus)\b",
        "Encourages potentially unsafe security actions",
        25,
    ),
    (
        r"\b(send money|bank details|credit card details|one-time password|OTP)\b",
        "Requests financial or sensitive information",
        20,
    ),
]


# ==========================================
# URL DETECTION
# ==========================================

URL_PATTERN = re.compile(
    r"""https?://[^\s<>"']+|www\.[^\s<>"']+""",
    re.IGNORECASE,
)


# ==========================================
# DOCUMENT TEXT EXTRACTION
# ==========================================

def extract_document_text(filename: str, data: bytes) -> str:

    extension = Path(filename).suffix.lower()

    # TEXT FILE
    if extension == ".txt":

        return data.decode(
            "utf-8-sig",
            errors="replace",
        )[:MAX_TEXT_CHARS]

    # PDF FILE
    if extension == ".pdf":

        try:
            reader = PdfReader(
                io.BytesIO(data),
                strict=False,
            )

            if reader.is_encrypted:
                raise ValueError(
                    "Encrypted PDF is not supported."
                )

            extracted_text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages[:50]
            )

            return extracted_text[:MAX_TEXT_CHARS]

        except ValueError:
            raise

        except Exception as exc:
            raise ValueError(
                "Could not read this PDF file."
            ) from exc

    # WORD DOCUMENT
    if extension == ".docx":

        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:

                names = archive.namelist()

                # Check for macro-related content
                if any(
                    name.lower().endswith("vbaproject.bin")
                    for name in names
                ):
                    raise ValueError(
                        "Macro-related content detected."
                    )

                # Check embedded objects
                if any(
                    name.startswith("word/embeddings/")
                    for name in names
                ):
                    raise ValueError(
                        "Embedded objects detected. Manual review is recommended."
                    )

            document = Document(io.BytesIO(data))

            parts = [
                paragraph.text
                for paragraph in document.paragraphs
            ]

            # Extract table content
            for table in document.tables:

                for row in table.rows:

                    parts.append(
                        " ".join(
                            cell.text for cell in row.cells
                        )
                    )

            return "\n".join(parts)[:MAX_TEXT_CHARS]

        except ValueError:
            raise

        except Exception as exc:
            raise ValueError(
                "Could not read this Word document."
            ) from exc

    raise ValueError(
        "Unsupported document format."
    )


# ==========================================
# IMAGE TEXT EXTRACTION USING OCR
# ==========================================

def extract_image_text(data: bytes):

    try:

        with Image.open(io.BytesIO(data)) as original:

            if original.width * original.height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    "Image dimensions exceed the allowed limit."
                )

            image_format = original.format or "Unknown"

            width, height = original.size

            # Correct image orientation
            image = ImageOps.exif_transpose(
                original
            ).convert("RGB")

            # Resize large images
            image.thumbnail((3000, 3000))

            # Extract text using Tesseract OCR
            text = pytesseract.image_to_string(
                image,
                lang="eng",
                config="--psm 3",
                timeout=20,
            )

            return text[:MAX_TEXT_CHARS], {
                "image_info": {
                    "image_format": image_format,
                    "width": width,
                    "height": height,
                }
            }

    except pytesseract.TesseractNotFoundError as exc:

        raise ValueError(
            "Tesseract OCR was not found. Check its installation."
        ) from exc

    except pytesseract.TesseractError as exc:

        raise ValueError(
            "OCR could not process this image."
        ) from exc

    except (
        UnidentifiedImageError,
        OSError,
    ) as exc:

        raise ValueError(
            "Invalid or unsupported image."
        ) from exc


# ==========================================
# PHISHING TEXT ANALYSIS
# ==========================================

def analyze_text(text: str) -> dict:

    findings = []
    score = 0

    # Check phishing warning patterns
    for pattern, description, points in RULES:

        if re.search(
            pattern,
            text,
            re.IGNORECASE,
        ) and description not in findings:

            findings.append(description)
            score += points

    # Detect URLs
    urls = list(
        dict.fromkeys(
            URL_PATTERN.findall(text)
        )
    )

    if urls:

        findings.append(
            f"Contains {len(urls)} web link(s) that need checking"
        )

        score += min(
            10,
            len(urls) * 5,
        )

    score = min(score, 100)

    # No readable text
    if not text.strip():

        return {
            "risk_level": "Unverified",
            "risk_score": None,
            "findings": [
                "No readable text was extracted."
            ],
            "recommendation": (
                "Review the file manually. "
                "No readable text does not mean the file is safe."
            ),
            "extracted_text_length": 0,
            "detected_links": urls,
        }

    # Determine risk level
    if score >= 40:

        risk = "High"

        recommendation = (
            "Avoid opening links or sharing sensitive information. "
            "Verify the source independently."
        )

    elif score >= 15:

        risk = "Medium"

        recommendation = (
            "Review the findings and verify the source."
        )

    else:

        risk = "Low"

        recommendation = (
            "No strong configured warning patterns were found. "
            "This does not prove the file is safe."
        )

    if not findings:

        findings.append(
            "No configured warning patterns were detected"
        )

    return {
        "risk_level": risk,
        "risk_score": score,
        "findings": findings,
        "recommendation": recommendation,
        "extracted_text_length": len(text),
        "detected_links": urls,
    }


# ==========================================
# MAIN FILE SCANNING FUNCTION
# ==========================================

def scan_uploaded_file(
    filename: str,
    data: bytes,
    message_model=None,
    message_vectorizer=None,
) -> dict:

    extension = Path(filename).suffix.lower()

    # Check supported file types
    if extension not in ALLOWED_EXTENSIONS:

        raise ValueError(
            "Supported formats: PDF, DOCX, TXT, PNG and JPG."
        )

    # Check empty file
    if not data:

        raise ValueError(
            "The selected file is empty."
        )

    # Check file size
    if len(data) > MAX_FILE_BYTES:

        raise ValueError(
            "The maximum file size is 10 MB."
        )

    metadata = {}

    # IMAGE SCANNING
    if extension in {".png", ".jpg", ".jpeg"}:

        text, metadata = extract_image_text(data)

        method = "ocr_plus_rule_based_analysis"

    # DOCUMENT SCANNING
    else:

        text = extract_document_text(
            filename,
            data,
        )

        method = "document_text_plus_rule_based_analysis"

        # Scanned PDF without extractable text
        if extension == ".pdf" and not text.strip():

            return {
                "filename": Path(filename).name,
                "file_type": "PDF",
                "file_size_bytes": len(data),
                "analysis_method": method,
                **analyze_text(""),
                "note": (
                    "This PDF may contain scanned pages. "
                    "PDF page OCR is not enabled yet."
                ),
            }

    # Analyze extracted text
    analysis = analyze_text(text)

    # Return scan results
    return {
        "filename": Path(filename).name,
        "file_type": extension.lstrip(".").upper(),
        "file_size_bytes": len(data),
        "analysis_method": method,
        **metadata,
        **analysis,
    }
