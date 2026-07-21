#!/usr/bin/env python3
import asyncio
import logging
from pathlib import Path

import mcp.server.stdio
from mcp.server import Server
from mcp.types import CallToolResult, TextContent, Tool

from yaaaalrag.backends import get_backend
from yaaaalrag.config import Config
from yaaaalrag.embeddings import load_embedder
from yaaaalrag.retrieval import reciprocal_rank_fusion

logger = logging.getLogger(__name__)

# Load configuration
config_path = Path.home() / ".yaaaalrag" / "config.ini"
_cfg = Config(config_path)

BACKEND_TYPE = _cfg.backend_type
SERVER_NAME = _cfg.server_name
EMBEDDER_MODEL = _cfg.embedder_model
EMBEDDER_PATH = _cfg.embedder_path
LOG_FILE = str(_cfg.log_file)
HYBRID_SEARCH = _cfg.hybrid_search
RRF_K = _cfg.rrf_k

if EMBEDDER_MODEL == "ollama":
    EMBEDDER_MODEL_IDENTIFIER = _cfg.ollama_model
elif EMBEDDER_MODEL == "sbert":
    EMBEDDER_MODEL_IDENTIFIER = _cfg.sbert_model
else:
    EMBEDDER_MODEL_IDENTIFIER = EMBEDDER_MODEL


# Configure logging
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger.debug(f"Loading configuration from: {config_path}")
logger.info(f"Starting MCP RAG server: {SERVER_NAME}")
logger.info(f"Backend type: {BACKEND_TYPE}")
logger.info(f"Embedder model: {EMBEDDER_MODEL}")
logger.info(f"Embedder path: {EMBEDDER_PATH}")

app = Server(SERVER_NAME)


embedder = None
_backend = None


def get_backend_instance():
    """Lazy-load database backend."""
    global _backend  # noqa: PLW0603
    if _backend is None:
        _backend = get_backend(BACKEND_TYPE, _cfg)
        logger.info(f"Backend ({BACKEND_TYPE}) loaded successfully")
    return _backend


def check_embedder_identity(backend, conn) -> None:
    """Refuse to search if the DB's recorded embedder differs from the configured one.

    A dimension match alone doesn't mean the vectors are comparable (e.g.
    TF-IDF and SBERT can share a dimension by coincidence), so mismatched
    embedder/model similarity scores would be meaningless.

    Raises:
        RuntimeError: If a recorded embedder identity exists and disagrees
            with the configured embedder/model.
    """
    info = backend.get_embedder_info(conn)
    if info is not None and (info["embedder"] != EMBEDDER_MODEL or info["model"] != EMBEDDER_MODEL_IDENTIFIER):
        message = (
            f"Embedder mismatch: this database was ingested with '{info['embedder']}' "
            f"(model: {info['model']}), but config.ini specifies '{EMBEDDER_MODEL}' "
            f"(model: {EMBEDDER_MODEL_IDENTIFIER}). Run 'ingest-notes' after fixing the config, "
            "or 'reset-db --recreate' to switch embedders."
        )
        logger.error(message)
        raise RuntimeError(message)


def get_embedding(text: str) -> list[float]:
    """Get embedding for text using configured embedder.

    Args:
        text: Text to embed

    Returns:
        List of floats representing the embedding

    Raises:
        RuntimeError: If embedder fails to load or embed
    """
    global embedder  # noqa: PLW0603
    if embedder is None:
        try:
            embedder = load_embedder(EMBEDDER_MODEL, EMBEDDER_PATH)
            logger.info(f"Embedder ({EMBEDDER_MODEL}) loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedder: {e}")
            raise
    return embedder.embed(text)


@app.list_tools()
async def list_tools():
    logger.info("list_tools called")
    return [
        Tool(
            name="search_notes",
            description="Semantic search across ingested documents using RAG",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {
                        "type": "integer",
                        "description": "Number of results",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        )
    ]


@app.call_tool()
async def search_notes(name: str, arguments: dict) -> CallToolResult | None:
    logger.info(f"call_tool invoked: {name} with args: {arguments}")
    if name == "search_notes":
        query = arguments["query"]
        limit = arguments.get("limit", 5)

        logger.info(f"Searching for: {query} (limit: {limit})")

        try:
            embedding = get_embedding(query)

            backend = get_backend_instance()
            conn = backend.connect()
            try:
                check_embedder_identity(backend, conn)

                if HYBRID_SEARCH:
                    over_fetch = max(limit * 3, limit)
                    dense_results = backend.search(conn, embedding, over_fetch)
                    lexical_results = backend.search_lexical(conn, query, over_fetch)
                    results = reciprocal_rank_fusion(dense_results, lexical_results, k=RRF_K, limit=limit)
                    score_label = "Score"
                else:
                    results = backend.search(conn, embedding, limit)
                    score_label = "Similarity"
            finally:
                backend.close(conn)

            logger.info(f"Found {len(results)} results")

            if not results:
                return CallToolResult(content=[TextContent(type="text", text="No results found")])

            output = "\n\n".join(
                [
                    f"File: {r[0]}\n{score_label}: {r[2]:.3f}\n{r[1][:500]}{('...' if len(r[1]) > 500 else '')}"
                    for r in results
                ]
            )
            return CallToolResult(content=[TextContent(type="text", text=output)])
        except Exception as e:
            logger.error(f"Error during search: {e}")
            return CallToolResult(content=[TextContent(type="text", text=f"Error: {str(e)}")])


async def async_main():
    logger.info("Starting stdio server")
    try:
        async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
            logger.info("Server initialized, running...")
            await app.run(read_stream, write_stream, app.create_initialization_options())
    except Exception as e:
        logger.error(f"Server error: {e}")
        raise


def main():
    """Sync wrapper for script entry point"""
    logger.info("MCP RAG server starting...")
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
