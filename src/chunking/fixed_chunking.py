from pathlib import Path
import ast

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

CLEANED_CSV_PATH = (
    BASE_DIR / "data" / "cleaned_text" / "insurance_pdf_cleaned.csv"
)

CHUNKED_DATA_DIR = BASE_DIR / "data" / "chunked_data"

FIXED_CHUNKS_PATH = (
    CHUNKED_DATA_DIR / "fixed_chunks.csv"
)


CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


def fixed_chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = str(text).split()

    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk_words = words[start:end]

        chunk_text = " ".join(chunk_words)

        chunks.append(chunk_text)

        start = end - overlap

    return chunks


def create_fixed_chunks():
    CHUNKED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEANED_CSV_PATH)

    all_chunks = []

    for _, row in df.iterrows():
        page_text = row["Page_Text"]

        metadata = ast.literal_eval(row["Metadata"])

        chunks = fixed_chunk_text(page_text)

        for chunk_index, chunk_text in enumerate(chunks):
            chunk_id = (
                f"{metadata['Policy_Name']}_"
                f"{metadata['Page_No']}_"
                f"fixed_chunk_{chunk_index + 1}"
            )

            chunk_metadata = {
                "Policy_Name": metadata["Policy_Name"],
                "Page_No": metadata["Page_No"],
                "Document_Name": metadata["Document_Name"],
                "Chunk_Type": "fixed",
                "Chunk_Index": chunk_index + 1
            }

            all_chunks.append({
                "Chunk_ID": chunk_id,
                "Chunk_Text": chunk_text,
                "Metadata": chunk_metadata,
                "Chunk_Type": "fixed"
            })

    chunks_df = pd.DataFrame(all_chunks)

    chunks_df.to_csv(
        FIXED_CHUNKS_PATH,
        index=False,
        encoding="utf-8"
    )

    print(f"Fixed chunks created: {len(chunks_df)}")
    print(f"Saved at: {FIXED_CHUNKS_PATH}")


if __name__ == "__main__":
    create_fixed_chunks()