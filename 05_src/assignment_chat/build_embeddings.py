from __future__ import annotations

import csv
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI


# Load environment variables used by the course API gateway.
load_dotenv(".env")
load_dotenv(".secrets")


# File and database locations.
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "ai_course_faq.csv"
CHROMA_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "ai_course_knowledge"


# Course gateway configuration.
API_GATEWAY_URL = (
    "https://k7uffyg03f.execute-api.us-east-1.amazonaws.com/"
    "prod/openai/v1"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-3-small",
)


def get_gateway_client() -> OpenAI:
    """
    Create an OpenAI client configured for the course API gateway.

    The course gateway authenticates with the x-api-key header rather
    than a standard OpenAI API key.
    """
    gateway_key = os.getenv("API_GATEWAY_KEY")

    if (
        gateway_key is None
        or not gateway_key.strip()
        or gateway_key.startswith("<")
    ):
        raise ValueError(
            "API_GATEWAY_KEY is missing or contains a placeholder. "
            "Add your course gateway key to the .secrets file."
        )

    return OpenAI(
        base_url=API_GATEWAY_URL,
        api_key="anything",
        default_headers={
            "x-api-key": gateway_key,
        },
    )


def load_dataset() -> list[dict[str, str]]:
    """
    Read and validate the local AI course FAQ dataset.

    The CSV must contain these columns:

    - topic
    - question
    - answer
    """
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"The dataset could not be found at: {DATA_FILE}"
        )

    with DATA_FILE.open(
        mode="r",
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(
            csv.DictReader(file)
        )

    if not rows:
        raise ValueError(
            "The AI course dataset is empty."
        )

    required_columns = {
        "topic",
        "question",
        "answer",
    }

    available_columns = set(
        rows[0].keys()
    )

    missing_columns = required_columns.difference(
        available_columns
    )

    if missing_columns:
        raise ValueError(
            "The dataset is missing the following columns: "
            + ", ".join(
                sorted(missing_columns)
            )
        )

    valid_rows = []

    for row_number, row in enumerate(
        rows,
        start=2,
    ):
        topic = row.get("topic", "").strip()
        question = row.get("question", "").strip()
        answer = row.get("answer", "").strip()

        if not topic or not question or not answer:
            print(
                f"Skipping incomplete CSV row {row_number}."
            )
            continue

        valid_rows.append(
            {
                "topic": topic,
                "question": question,
                "answer": answer,
            }
        )

    if not valid_rows:
        raise ValueError(
            "The dataset does not contain any complete rows."
        )

    return valid_rows


def create_embeddings(
    texts: list[str],
) -> list[list[float]]:
    """
    Generate embeddings for a list of texts through the course gateway.

    Args:
        texts: Course explanations that will be embedded.

    Returns:
        Embedding vectors in the same order as the input texts.
    """
    if not texts:
        raise ValueError(
            "No text was provided for embedding."
        )

    client = get_gateway_client()

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )

    if not response.data:
        raise RuntimeError(
            "The embedding service returned no embedding data."
        )

    # Preserve the input order using the index returned by the API.
    ordered_embedding_data = sorted(
        response.data,
        key=lambda item: item.index,
    )

    embeddings = [
        item.embedding
        for item in ordered_embedding_data
    ]

    if len(embeddings) != len(texts):
        raise RuntimeError(
            "The number of returned embeddings does not match "
            "the number of input documents."
        )

    return embeddings


def create_document_text(
    row: dict[str, str],
) -> str:
    """
    Combine the source question and answer into one embedded document.

    Including the question improves retrieval when the user's wording
    resembles the FAQ question.
    """
    return (
        f"Question: {row['question']}\n"
        f"Answer: {row['answer']}"
    )


def build_collection() -> None:
    """
    Build and persist the ChromaDB semantic-search collection.
    """
    rows = load_dataset()

    documents = [
        create_document_text(row)
        for row in rows
    ]

    print(
        f"Generating embeddings for {len(documents)} documents "
        f"using {EMBEDDING_MODEL}..."
    )

    embeddings = create_embeddings(
        documents
    )

    # Create the persistence directory if it does not exist.
    CHROMA_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    chroma_client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    # Delete the old collection so the script can be rerun safely.
    try:
        chroma_client.delete_collection(
            name=COLLECTION_NAME
        )
        print(
            f"Deleted existing collection: {COLLECTION_NAME}"
        )

    except Exception:
        # The collection may not exist the first time the script runs.
        pass

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description": (
                "Persistent semantic-search collection containing "
                "AI course FAQ explanations for Assignment 2."
            )
        },
    )

    document_ids = [
        f"course-{index:03d}"
        for index in range(len(rows))
    ]

    metadatas = [
        {
            "topic": row["topic"],
            "question": row["question"],
        }
        for row in rows
    ]

    collection.add(
        ids=document_ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(
        f"Successfully indexed {len(rows)} documents."
    )
    print(
        f"Collection name: {COLLECTION_NAME}"
    )
    print(
        f"Persistent database location: {CHROMA_PATH}"
    )


if __name__ == "__main__":
    build_collection()