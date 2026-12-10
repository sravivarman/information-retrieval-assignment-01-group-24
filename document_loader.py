from pathlib import Path
from io import BytesIO

import pymupdf
from docx import Document
from openpyxl import load_workbook


SUPPORTED_FORMATS = {".pdf", ".docx", ".xlsx"}


def extract_pdf(data):
    """Extract text from all PDF pages."""
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return "\n".join(
            page.get_text() for page in doc
        )


def extract_docx(data):
    """Extract text from DOCX paragraphs and tables."""
    doc = Document(BytesIO(data))

    parts = [
        paragraph.text
        for paragraph in doc.paragraphs
        if paragraph.text.strip()
    ]

    for table in doc.tables:
        for row in table.rows:
            parts.append(
                " ".join(cell.text for cell in row.cells)
            )

    return "\n".join(parts)


def extract_xlsx(data):
    """Extract worksheet names and spreadsheet cell values."""
    workbook = load_workbook(
        BytesIO(data),
        read_only=True,
        data_only=True
    )

    parts = []

    try:
        for sheet in workbook.worksheets:
            parts.append(f"Worksheet: {sheet.title}")

            for row in sheet.iter_rows(values_only=True):
                values = [
                    str(value)
                    for value in row
                    if value is not None
                ]

                if values:
                    parts.append(" ".join(values))
    finally:
        workbook.close()

    return "\n".join(parts)


def extract_text(filename, data):
    """Select the appropriate document extraction method."""
    extension = Path(filename).suffix.lower()

    extractors = {
        ".pdf": extract_pdf,
        ".docx": extract_docx,
        ".xlsx": extract_xlsx
    }

    if extension not in extractors:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    return extractors[extension](data).strip()


def load_dataset(dataset_path="dataset"):
    """Load supported documents and record extraction errors."""
    documents = []
    errors = []

    root = Path(dataset_path)

    def document_order(path):
        parts = path.relative_to(root).parts
        return tuple(part.lower() for part in parts), parts

    # Preserve the document IDs used by the approved Windows assessment on all platforms.
    for path in sorted(root.rglob("*"), key=document_order):

        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_FORMATS:
            continue

        try:
            text = extract_text(
                path.name,
                path.read_bytes()
            )

            if not text:
                raise ValueError("No extractable text")

            documents.append({
                "doc_id": len(documents) + 1,
                "filename": path.name,
                "path": str(path.relative_to(root)),
                "category": path.relative_to(root).parts[0],
                "format": path.suffix.lower(),
                "size_bytes": path.stat().st_size,
                "text": text,
                "characters": len(text),
                "words": len(text.split())
            })

        except Exception as error:
            errors.append({
                "filename": path.name,
                "error": str(error)
            })

    return documents, errors
