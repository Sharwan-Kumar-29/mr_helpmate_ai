import os
import json
from pathlib import Path
from operator import itemgetter

import pdfplumber
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

RAW_PDF_DIR = BASE_DIR / "data" / "raw_pdfs"
EXTRACTED_TEXT_DIR = BASE_DIR / "data" / "extracted_text"


def check_bboxes(word, table_bbox):
    """Check whether a word is inside a table bounding box."""

    word_box = (
        word["x0"],
        word["top"],
        word["x1"],
        word["bottom"]
    )

    return (
        word_box[0] > table_bbox[0]
        and word_box[1] > table_bbox[1]
        and word_box[2] < table_bbox[2]
        and word_box[3] < table_bbox[3]
    )


def extract_text_from_pdf(pdf_path):
    """Extract text and tables from a single PDF page-wise."""

    full_text = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):

            page_no = f"Page {page_number}"

            tables = page.find_tables()

            table_bboxes = [
                table.bbox
                for table in tables
            ]

            extracted_tables = [
                {
                    "table": table.extract(),
                    "top": table.bbox[1]
                }
                for table in tables
            ]

            non_table_words = [
                word
                for word in page.extract_words()
                if not any(
                    check_bboxes(word, table_bbox)
                    for table_bbox in table_bboxes
                )
            ]

            lines = []

            for cluster in pdfplumber.utils.cluster_objects(
                non_table_words + extracted_tables,
                itemgetter("top"),
                tolerance=5
            ):

                if "text" in cluster[0]:
                    line = " ".join(
                        word["text"]
                        for word in cluster
                        if "text" in word
                    )
                    lines.append(line)

                elif "table" in cluster[0]:
                    table_text = json.dumps(
                        cluster[0]["table"],
                        ensure_ascii=False
                    )
                    lines.append(table_text)

            page_text = " ".join(lines)

            full_text.append([
                page_no,
                page_text
            ])

    return full_text


def process_all_pdfs():
    """Process all PDFs and save extracted text CSV."""

    os.makedirs(EXTRACTED_TEXT_DIR, exist_ok=True)

    data = []

    for pdf_path in RAW_PDF_DIR.glob("*.pdf"):
        print(f"...Processing {pdf_path.name}")

        extracted_text = extract_text_from_pdf(pdf_path)

        extracted_text_df = pd.DataFrame(
            extracted_text,
            columns=["Page No.", "Page_Text"]
        )

        extracted_text_df["Document Name"] = pdf_path.name

        data.append(extracted_text_df)

        print(f"Finished processing {pdf_path.name}")

    if not data:
        print(f"No PDF files found in {RAW_PDF_DIR}")
        return

    insurance_pdfs_data = pd.concat(
        data,
        ignore_index=True
    )

    output_csv_path = EXTRACTED_TEXT_DIR / "insurance_pdf_data.csv"

    insurance_pdfs_data.to_csv(
        output_csv_path,
        index=False,
        encoding="utf-8"
    )

    print("All PDFs have been processed.")
    print(f"CSV saved at: {output_csv_path}")
    print(f"Total pages extracted: {len(insurance_pdfs_data)}")


if __name__ == "__main__":
    process_all_pdfs()