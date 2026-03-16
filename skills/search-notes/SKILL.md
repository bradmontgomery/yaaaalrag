---
name: search-notes
description: >
  Search the user's local knowledge base using yaaaalrag.
  Activate when the user asks questions that could be answered
  by their personal notes, documentation, or ingested files,
  or when context from local documents would improve a response.
allowed-tools: mcp__yaaaalrag__notes-rag__search_notes
---

# Search Notes

Use the `search_notes` tool to find relevant content from the user's locally
ingested documents.

## When to search

- The user asks about their own notes, documentation, or project files
- The user references something that sounds like it could be in their knowledge base
- You need context from the user's local documents to give a better answer
- The user explicitly asks you to look something up in their notes

## How to formulate queries

- Use concise keyword phrases, not full sentences
- Focus on the key terms that would appear in the document
- Example: instead of "What did I write about deploying to AWS?", search for
  "AWS deployment" or "deploy AWS"

## Interpreting results

- **Similarity score**: higher is better (range 0–1). Scores above 0.3 are
  usually relevant; below 0.1 are likely noise.
- **File path**: shows the source document so you can reference it
- **Content preview**: first 500 characters of the matching chunk

## Multi-query strategy

If the first search returns low-similarity results (all below 0.2), try
reformulating the query with different keywords or breaking it into multiple
targeted searches.

## Limitations

- The default embedding model is TF-IDF (keyword-based). Exact keyword overlap
  matters more than semantic meaning unless the user has configured
  sentence-transformers (`sbert`) or Ollama embeddings.
- Only documents that have been ingested (via `uv run ingest-notes`) are
  searchable. Recently created files may not be indexed yet.
- Results are capped at the requested limit (default 5).
