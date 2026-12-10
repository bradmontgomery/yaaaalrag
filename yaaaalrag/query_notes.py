#!/usr/bin/env python3
"""Standalone CLI for querying the yaaaalrag index without going through MCP.

Mirrors yaaaalrag.server's search_notes tool logic exactly, for use when
an MCP client can't connect to the stdio server directly (e.g. a coding
agent that only has shell access).
"""

import argparse
import logging
import sys
from pathlib import Path

from yaaaalrag.backends import get_backend
from yaaaalrag.config import Config
from yaaaalrag.embeddings import load_embedder
from yaaaalrag.retrieval import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


def run_query(query: str, limit: int, config_path: Path) -> str:
    cfg = Config(config_path)

    embedder_model = cfg.embedder_model
    embedder_identifier = (
        cfg.ollama_model
        if embedder_model == "ollama"
        else (cfg.sbert_model if embedder_model == "sbert" else embedder_model)
    )

    embedder = load_embedder(embedder_model, cfg.embedder_path)
    embedding = embedder.embed(query)

    backend = get_backend(cfg.backend_type, cfg)
    conn = backend.connect()
    try:
        info = backend.get_embedder_info(conn)
        if info is not None and (info["embedder"] != embedder_model or info["model"] != embedder_identifier):
            return (
                f"Error: Embedder mismatch: this database was ingested with '{info['embedder']}' "
                f"(model: {info['model']}), but config.ini specifies '{embedder_model}' "
                f"(model: {embedder_identifier}). Run 'ingest-notes' after fixing the config, "
                "or 'reset-db --recreate' to switch embedders."
            )

        if cfg.hybrid_search:
            over_fetch = max(limit * 3, limit)
            dense_results = backend.search(conn, embedding, over_fetch)
            lexical_results = backend.search_lexical(conn, query, over_fetch)
            results = reciprocal_rank_fusion(dense_results, lexical_results, k=cfg.rrf_k, limit=limit)
            score_label = "Score"
        else:
            results = backend.search(conn, embedding, limit)
            score_label = "Similarity"
    finally:
        backend.close(conn)

    if not results:
        return "No results found"

    return "\n\n".join(
        f"File: {r[0]}\n{score_label}: {r[2]:.3f}\n{r[1][:500]}{('...' if len(r[1]) > 500 else '')}" for r in results
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the yaaaalrag local RAG index")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--limit", type=int, default=5, help="Number of results (default: 5)")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path.home() / ".yaaaalrag" / "config.ini",
        help="Path to config.ini",
    )
    args = parser.parse_args()

    try:
        print(run_query(args.query, args.limit, args.config))
    except Exception as e:
        logger.error(f"Error during search: {e}")
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
