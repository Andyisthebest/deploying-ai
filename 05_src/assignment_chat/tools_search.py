from __future__ import annotations

import html
import re
from typing import Any

import requests
from langchain.tools import tool


WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
REQUEST_TIMEOUT = 15


# Wikipedia asks API clients to identify themselves.
REQUEST_HEADERS = {
    "User-Agent": (
        "NovaAIStudyAssistant/1.0 "
        "(educational project; contact: andyxu.chen@mail.utoronto.ca)"
    ),
    "Accept": "application/json",
}


def search_wikipedia_service(
    query: str,
    n_results: int,
) -> requests.Response:
    """
    Search Wikipedia using its public MediaWiki API.
    """
    response = requests.get(
        WIKIPEDIA_API_URL,
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": n_results,
            "format": "json",
            "utf8": 1,
        },
        headers=REQUEST_HEADERS,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    return response


def clean_search_snippet(snippet: str) -> str:
    """
    Remove HTML tags and decode HTML entities.
    """
    cleaned_snippet = re.sub(
        r"<[^>]+>",
        "",
        snippet,
    )

    cleaned_snippet = html.unescape(
        cleaned_snippet
    )

    return cleaned_snippet.strip()


def transform_search_response(
    response: requests.Response,
) -> list[dict[str, Any]]:
    """
    Convert the Wikipedia API response into simplified search results.
    """
    response_data = response.json()

    search_results = (
        response_data
        .get("query", {})
        .get("search", [])
    )

    transformed_results = []

    for result in search_results:
        page_id = result.get("pageid")

        transformed_results.append(
            {
                "title": result.get(
                    "title",
                    "Untitled result",
                ),
                "summary": clean_search_snippet(
                    result.get(
                        "snippet",
                        "",
                    )
                ),
                "page_url": (
                    "https://en.wikipedia.org/"
                    f"?curid={page_id}"
                ),
            }
        )

    return transformed_results


@tool
def search_web(
    query: str,
    n_results: int = 3,
) -> list[dict[str, Any]]:
    """
    Search Wikipedia for general factual information.

    Use this tool for general factual questions that are not current
    weather questions and are not covered by the local AI course
    knowledge base.

    Args:
        query: Search terms describing the requested information.
        n_results: Number of results to return, from 1 to 5.

    Returns:
        Simplified search results containing titles, summaries, and URLs.
    """
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError(
            "The web-search query cannot be empty."
        )

    limited_results = max(
        1,
        min(n_results, 5),
    )

    try:
        response = search_wikipedia_service(
            query=cleaned_query,
            n_results=limited_results,
        )

    except requests.HTTPError as error:
        status_code = (
            error.response.status_code
            if error.response is not None
            else "unknown"
        )

        raise RuntimeError(
            "Wikipedia search failed with HTTP status "
            f"{status_code}."
        ) from error

    except requests.RequestException as error:
        raise RuntimeError(
            "Wikipedia could not be reached."
        ) from error

    results = transform_search_response(
        response
    )

    if not results:
        return [
            {
                "title": "No results",
                "summary": (
                    "Wikipedia did not return any results "
                    "for this query."
                ),
                "page_url": "",
            }
        ]

    return results

