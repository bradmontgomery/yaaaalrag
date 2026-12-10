"""Search the index. Both the MCP server and the command line go through here."""

import logging
from dataclasses import dataclass
from threading import Lock
from typing import Any

from yaaaalrag.backends import SearchHit, get_backend
from yaaaalrag.config import Config
from yaaaalrag.embeddings import Embedder, load_embedder
from yaaaalrag.errors import IndexMismatchError, IndexNotReadyError, YaaaalragError
from yaaaalrag.index_info import IndexInfo, check_compatible
from yaaaalrag.retrieval import reciprocal_rank_fusion

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 5
MAX_LIMIT = 50
PREVIEW_LENGTH = 500
MIN_SIMILARITY = 1e-6  # zero, allowing for rounding


@dataclass(frozen=True)
class SearchResults:
    """Ranked hits, and what their scores mean.

    The label is 'Score' for hybrid search (rank-based, about 0.03 at best) and 'Similarity'
    for vector-only search (cosine similarity).
    """

    hits: list[SearchHit]
    score_label: str


class Searcher:
    """Runs searches, keeping the embedder loaded between them."""

    def __init__(self, config: Config) -> None:
        """Create a searcher. Nothing is loaded until the first search."""
        self._config = config
        self._backend = get_backend(config)
        self._embedder: Embedder | None = None
        self._lock = Lock()

    def search(self, query: str, limit: int = DEFAULT_LIMIT) -> SearchResults:
        """Find the chunks most relevant to a query.

        Args:
            query: Words or a phrase to look for
            limit: Number of results, from 1 to MAX_LIMIT

        Raises:
            YaaaalragError: If the query is invalid, or the index isn't usable as configured
        """
        if not query.strip():
            raise YaaaalragError("The search query is empty.")
        if not 1 <= limit <= MAX_LIMIT:
            raise YaaaalragError(f"The limit must be from 1 to {MAX_LIMIT}.")

        logger.debug("Searching for %r (limit %d)", query, limit)
        with self._lock:
            conn = self._backend.connect()
            try:
                return self._search(conn, query, limit)
            finally:
                self._backend.close(conn)

    def _search(self, conn: Any, query: str, limit: int) -> SearchResults:
        info = self._backend.get_index_info(conn)
        check_compatible(info, self._config)
        if info.fingerprint is None:
            raise IndexNotReadyError("The index is empty. Run 'yaaaalrag ingest' to add your documents.")

        hybrid = self._config.hybrid_search
        # For hybrid, fetch extra from each list so chunks ranked moderately by both can surface
        fetch = limit * 3 if hybrid else limit
        [embedding] = self._embedder_for(info).embed_many([query])
        # Nearest-neighbour search always fills its quota, even with chunks that have nothing in common
        dense = [hit for hit in self._backend.search(conn, embedding, fetch) if hit.score > MIN_SIMILARITY]
        if not hybrid:
            return SearchResults(dense, "Similarity")

        lexical = self._backend.search_lexical(conn, query, fetch)
        return SearchResults(reciprocal_rank_fusion(dense, lexical, k=self._config.rrf_k, limit=limit), "Score")

    def _embedder_for(self, info: IndexInfo) -> Embedder:
        """Return an embedder for the index's vector space, reloading it if an ingest has replaced it."""
        if self._embedder is None or self._embedder.fingerprint != info.fingerprint:
            self._embedder = load_embedder(self._config)
            logger.info("Loaded the %s embedder", self._config.embedder_model)
        if self._embedder.fingerprint != info.fingerprint:
            raise IndexMismatchError(
                "The saved embedder doesn't match the index, probably because an ingest was interrupted. "
                "Run 'yaaaalrag ingest' to repair it."
            )
        return self._embedder


def format_results(results: SearchResults) -> str:
    """Render results as plain text, with a preview of each chunk."""
    if not results.hits:
        return "No results found"
    return "\n\n".join(
        f"File: {hit.file_path}\n{results.score_label}: {hit.score:.3f}\n"
        f"{hit.content[:PREVIEW_LENGTH]}{'...' if len(hit.content) > PREVIEW_LENGTH else ''}"
        for hit in results.hits
    )
