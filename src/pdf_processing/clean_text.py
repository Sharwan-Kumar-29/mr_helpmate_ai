import ast
import re
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

EXTRACTED_CSV_PATH = (
    BASE_DIR / "data" / "extracted_text" / "insurance_pdf_data.csv"
)

CLEANED_TEXT_DIR = BASE_DIR / "data" / "cleaned_text"

CLEANED_CSV_PATH = (
    CLEANED_TEXT_DIR / "insurance_pdf_cleaned.csv"
)


def basic_clean_text(text):
    """Clean extracted page text."""

    if pd.isna(text):
        return ""

    text = str(text)

    text = text.replace("\n", " ")
    text = text.replace("\t", " ")

    text = re.sub(r"\s+", " ", text)

    text = text.strip()

    return text


def create_metadata(row):
    """Create metadata dictionary for each page."""

    policy_name = str(row["Document Name"]).replace(".pdf", "")

    metadata = {
        "Policy_Name": policy_name,
        "Page_No": row["Page No."],
        "Document_Name": row["Document Name"]
    }

    return metadata


def clean_extracted_text():
    """Load extracted CSV, clean text, remove empty pages, create metadata."""

    CLEANED_TEXT_DIR.mkdir(parents=True, exist_ok=True)

    insurance_pdfs_data = pd.read_csv(EXTRACTED_CSV_PATH)

    print(f"Original pages: {len(insurance_pdfs_data)}")

    insurance_pdfs_data["Page_Text"] = (
        insurance_pdfs_data["Page_Text"]
        .apply(basic_clean_text)
    )

    insurance_pdfs_data["Text_Length"] = (
        insurance_pdfs_data["Page_Text"]
        .apply(lambda x: len(str(x).split()))
    )

    insurance_pdfs_data = (
        insurance_pdfs_data[
            insurance_pdfs_data["Text_Length"] >= 10
        ]
        .copy()
    )

    insurance_pdfs_data["Metadata"] = (
        insurance_pdfs_data.apply(
            create_metadata,
            axis=1
        )
    )

    insurance_pdfs_data.to_csv(
        CLEANED_CSV_PATH,
        index=False,
        encoding="utf-8"
    )

    print(f"Remaining pages: {len(insurance_pdfs_data)}")
    print(f"Cleaned CSV saved at: {CLEANED_CSV_PATH}")


if __name__ == "__main__":
    clean_extracted_text()