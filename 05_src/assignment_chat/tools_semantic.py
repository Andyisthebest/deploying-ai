from __future__ import annotations

import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain.tools import tool
from openai import OpenAI
from pydantic import BaseModel, Field


# Load environment variables from the course configuration files.
load_dotenv(".env")
load_dotenv(".secrets")


# File locations and collection settings.
BASE_DIR = Path(__file__).resolve().parent
CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "ai_course_knowledge"


# Course API gateway configuration.
API_GATEWAY_URL = (
    "https://k7uffyg03f.execute-api.us-east-1.amazonaws.com/"
    "prod/openai/v1"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-3-small",
)


class CourseSearchResult(BaseModel):
    """
    Structured result returned by the semantic-search tool.
    """

    question: str = Field(
        description="The original question stored in the course dataset."
    )

    answer: str = Field(
        description="The course explanation retrieved from ChromaDB."
    )

    topic: str = Field(
        description="The AI course topic associated with the result."
    )

    distance: float = Field(
        description=(
            "The ChromaDB distance score. "
            "A smaller distance generally indicates greater similarity."
        )
    )


def get_gateway_client() -> OpenAI:
    """
    Create an OpenAI client configured to use the course API gateway.

    The gateway uses the x-api-key header rather than a standard
    OpenAI API key.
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


def create_query_embedding(query: str) -> list[float]:
    """
    Convert the user's semantic-search query into an embedding.

    The embedding request is sent through the course API gateway so
    that no direct OpenAI API key is required.

    Args:
        query: The user's question or search query.

    Returns:
        A list of floating-point embedding values.
    """
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError(
            "The semantic-search query cannot be empty."
        )

    client = get_gateway_client()

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=cleaned_query,
    )

    if not response.data:
        raise RuntimeError(
            "The embedding service returned no embedding data."
        )

    return response.data[0].embedding


def get_collection():
    """
    Open the persistent ChromaDB collection.

    The collection must be created in advance by running
    build_embeddings.py.
    """
    chroma_client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    try:
        collection = chroma_client.get_collection(
            name=COLLECTION_NAME
        )

    except Exception as error:
        raise RuntimeError(
            "The semantic-search collection could not be found. "
            "Run `python -m assignment_chat.build_embeddings` "
            "before starting the application."
        ) from error

    return collection


def retrieve_course_context(
    query: str,
    n_results: int = 3,
) -> list[CourseSearchResult]:
    """
    Retrieve semantically similar course explanations from ChromaDB.

    Args:
        query: The user's AI course question.
        n_results: Number of results to retrieve, limited to 1–5.

    Returns:
        A list of structured semantic-search results.
    """
    query_embedding = create_query_embedding(query)
    collection = get_collection()

    number_of_results = max(
        1,
        min(n_results, 5),
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=number_of_results,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    documents = results.get(
        "documents",
        [[]],
    )[0]

    metadatas = results.get(
        "metadatas",
        [[]],
    )[0]

    distances = results.get(
        "distances",
        [[]],
    )[0]

    retrieved_results = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances,
    ):
        if metadata is None:
            metadata = {}

        retrieved_results.append(
            CourseSearchResult(
                question=metadata.get(
                    "question",
                    "",
                ),
                answer=document or "",
                topic=metadata.get(
                    "topic",
                    "General",
                ),
                distance=round(
                    float(distance),
                    4,
                ),
            )
        )

    return retrieved_results


@tool
def search_ai_course_knowledge(
    query: str,
    n_results: int = 3,
) -> list[CourseSearchResult]:
    """
    Search the local AI course knowledge base using semantic similarity.

    Use this tool when the user asks about AI course concepts such as:

    - retrieval-augmented generation;
    - prompt engineering;
    - agents;
    - finetuning;
    - PEFT or LoRA;
    - embeddings;
    - model evaluation;
    - function calling;
    - model tools;
    - conversation memory;
    - AI safety.

    Args:
        query: The user's question about an AI course concept.
        n_results: Number of relevant passages to retrieve, from 1 to 5.

    Returns:
        Relevant explanations retrieved from the persistent ChromaDB
        collection.
    """
    return retrieve_course_context(
        query=query,
        n_results=n_results,
    )