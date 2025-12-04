# yet another attempt at a local RAG / MCP server

## Setup

1. Install pgvector: `sudo apt-get install postgresql-16-pgvector`
2. Setup database: `psql -f ~/setup_rag.sql`
3. Install Python deps: `pip install -r ~/requirements.txt`
5. Ingest notes: `python3 ~/ingest_notes.py` (one-time or periodic)
6. Restart Kiro CLI - the MCP server will auto-start

## How it works

- Your markdown files are embedded and stored in PostgreSQL with pgvector
- The MCP server provides a search_notes tool that does semantic search
- When you ask questions, I'll automatically search your notes for relevant context
- Only relevant snippets are loaded into context, not everything

### Notes on embedding

We're using TF-IDF (Term Frequency-Inverse Document Frequency) for embeddings because the `sentence-transformers` python package depends on the `all-MiniLM-L6-v2` model (from [HuggingFace](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)), and we block access to that.

Anyway... It:

- Works completely offline - no downloads needed
- Uses scikit-learn which we can install.
- Creates a 384-dimensional vector just like before
- Saves the fitted vectorizer to vectorizer.pkl so the MCP server can use the same vocabulary

TF-IDF is keyword-based rather than semantic, so it won't understand synonyms as well as transformer models, but it's fast, reliable, and works entirely offline.

## Optional improvements

- Chunk large documents before embedding
- Add incremental updates instead of full re-ingestion
- Use better embedding models (text-embedding-3-large)
- Add metadata filtering (by date, directory, etc.)