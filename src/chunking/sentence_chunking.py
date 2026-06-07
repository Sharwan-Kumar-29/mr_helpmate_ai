from pathlib import Path
import ast

import pandas as pd
import nltk
nltk.download("punkt")
nltk.download("punkt_tab")

from nltk.tokenize import sent_tokenize


BASE_DIR = Path(__file__).resolve().parents[2]

CLEANED_CSV_PATH = (
    BASE_DIR /
    "data" /
    "cleaned_text" /
    "insurance_pdf_cleaned.csv"
)

CHUNKED_DATA_DIR = (
    BASE_DIR /
    "data" /
    "chunked_data"
)

SENTENCE_CHUNKS_PATH = (
    CHUNKED_DATA_DIR /
    "sentence_chunks.csv"
)


MAX_WORDS_PER_CHUNK = 300
CHUNK_OVERLAP_SENTENCES = 1


def sentence_chunk_text(
    text,
    max_words=MAX_WORDS_PER_CHUNK,
    overlap_sentences=CHUNK_OVERLAP_SENTENCES
):
    """
    Split text into sentence-aware chunks.
    """

    sentences = sent_tokenize(str(text))

    chunks = []

    current_chunk = []

    current_word_count = 0

    for sentence in sentences:

        sentence_word_count = len(
            sentence.split()
        )

        if (
            current_word_count
            + sentence_word_count
            <= max_words
        ):

            current_chunk.append(sentence)

            current_word_count += (
                sentence_word_count
            )

        else:

            if current_chunk:

                chunks.append(
                    " ".join(current_chunk)
                )

            overlap = current_chunk[
                -overlap_sentences:
            ]

            current_chunk = (
                overlap + [sentence]
            )

            current_word_count = sum(
                len(sent.split())
                for sent in current_chunk
            )

    if current_chunk:

        chunks.append(
            " ".join(current_chunk)
        )

    return chunks


def create_sentence_chunks():

    CHUNKED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(
        CLEANED_CSV_PATH
    )

    all_chunks = []

    for _, row in df.iterrows():

        page_text = row["Page_Text"]

        metadata = ast.literal_eval(
            row["Metadata"]
        )

        chunks = sentence_chunk_text(
            page_text
        )

        for chunk_index, chunk_text in enumerate(chunks):

            chunk_id = (
                f"{metadata['Policy_Name']}_"
                f"{metadata['Page_No']}_"
                f"sentence_chunk_"
                f"{chunk_index + 1}"
            )

            chunk_metadata = {
                "Policy_Name":
                    metadata["Policy_Name"],

                "Page_No":
                    metadata["Page_No"],

                "Document_Name":
                    metadata["Document_Name"],

                "Chunk_Type":
                    "sentence",

                "Chunk_Index":
                    chunk_index + 1
            }

            all_chunks.append({

                "Chunk_ID":
                    chunk_id,

                "Chunk_Text":
                    chunk_text,

                "Metadata":
                    chunk_metadata,

                "Chunk_Type":
                    "sentence"

            })

    chunks_df = pd.DataFrame(
        all_chunks
    )

    chunks_df.to_csv(
        SENTENCE_CHUNKS_PATH,
        index=False,
        encoding="utf-8"
    )

    print(
        f"Sentence chunks created: {len(chunks_df)}"
    )

    print(
        f"Saved at: {SENTENCE_CHUNKS_PATH}"
    )


if __name__ == "__main__":
    create_sentence_chunks()