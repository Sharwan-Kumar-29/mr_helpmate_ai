from pathlib import Path
import ast

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parents[2]

CLEANED_CSV_PATH = BASE_DIR / "data" / "cleaned_text" / "insurance_pdf_cleaned.csv"
CHUNKED_DATA_DIR = BASE_DIR / "data" / "chunked_data"
RECURSIVE_CHUNKS_PATH = CHUNKED_DATA_DIR / "recursive_chunks.csv"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 50


def create_recursive_splitter():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=lambda text: len(text.split()),
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    return splitter


def create_recursive_chunks():
    """
    Create recursive chunks from cleaned insurance PDF text.
    """

    CHUNKED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEANED_CSV_PATH)

    splitter = create_recursive_splitter()

    all_chunks = []

    for _, row in df.iterrows():
        page_text = row["Page_Text"]

        metadata = ast.literal_eval(row["Metadata"])

        chunks = splitter.split_text(str(page_text))

        for chunk_index, chunk_text in enumerate(chunks):
            chunk_id = (
                f"{metadata['Policy_Name']}_"
                f"{metadata['Page_No']}_"
                f"recursive_chunk_{chunk_index + 1}"
            )

            chunk_metadata = {
                "Policy_Name": metadata["Policy_Name"],
                "Page_No": metadata["Page_No"],
                "Document_Name": metadata["Document_Name"],
                "Chunk_Type": "recursive",
                "Chunk_Index": chunk_index + 1
            }

            all_chunks.append({
                "Chunk_ID": chunk_id,
                "Chunk_Text": chunk_text,
                "Metadata": chunk_metadata,
                "Chunk_Type": "recursive"
            })

    chunks_df = pd.DataFrame(all_chunks)

    chunks_df.to_csv(
        RECURSIVE_CHUNKS_PATH,
        index=False,
        encoding="utf-8"
    )

    print(f"Recursive chunks created: {len(chunks_df)}")
    print(f"Saved at: {RECURSIVE_CHUNKS_PATH}")


if __name__ == "__main__":
    create_recursive_chunks()