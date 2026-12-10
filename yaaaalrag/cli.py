"""The yaaaalrag command."""

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from urllib.parse import urlsplit

from yaaaalrag import __version__
from yaaaalrag.config import CONFIG_FILE, Config
from yaaaalrag.console import error, say, warn
from yaaaalrag.errors import ConfigError, YaaaalragError

# Commands import what they need when they run, so --help and errors don't wait for scikit-learn


def _load_config(args: argparse.Namespace) -> Config:
    if not args.config.exists():
        raise ConfigError(f"{args.config} doesn't exist. Run 'yaaaalrag setup' first.")
    config = Config(args.config)
    config.validate()
    for setting in config.unknown_settings():
        warn(f"Unknown setting in {args.config}: {setting}")
    if config.embedder_model == "ollama" and not _is_local(config.ollama_base_url):
        warn(
            f"ollama_base_url isn't on this computer. Your documents and searches are sent to {config.ollama_base_url}."
        )
    return config


def _is_local(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    return host in ("localhost", "::1") or host.startswith("127.")


def _setup(args: argparse.Namespace) -> int:
    from yaaaalrag.setup import setup

    setup(args.config)
    return 0


def _ingest(args: argparse.Namespace) -> int:
    from yaaaalrag.ingest import ingest

    result = ingest(_load_config(args), allow_empty=args.allow_empty)
    if result.changed:
        say(f"Done: {result.added} added, {result.modified} modified, {result.deleted} deleted.", style="green")
    else:
        say("No changes. The index is up to date.", style="green")
    if result.failed:
        error(f"{result.failed} documents couldn't be embedded. They'll be retried on the next ingest.")
        return 1
    return 0


def _search(args: argparse.Namespace) -> int:
    from yaaaalrag.search import Searcher, format_results

    print(format_results(Searcher(_load_config(args)).search(args.query, args.limit)))
    return 0


def _status(args: argparse.Namespace) -> int:
    from yaaaalrag.backends import get_backend
    from yaaaalrag.index_info import check_compatible

    config = _load_config(args)
    say(f"Config:      {config.config_path}")
    say(f"Backend:     {config.backend_type}")
    say(f"Embedder:    {config.embedder_model} ({config.model_identifier})")
    for directory in config.ingestion_directories:
        say(f"Directory:   {directory}{'' if directory.is_dir() else '  (not found)'}")

    backend = get_backend(config)
    conn = backend.connect()
    try:
        info = backend.get_index_info(conn)
        check_compatible(info, config)
        say(f"Documents:   {len(backend.get_existing_hashes(conn))}")
        say(f"Last change: {f'{info.updated_at} UTC' if info.updated_at else 'never'}")
    finally:
        backend.close(conn)
    return 0


def _reset(args: argparse.Namespace) -> int:
    from yaaaalrag.reset import reset

    config = _load_config(args)
    if not args.yes:
        say(f"This removes every document from the {config.backend_type} index. Your files aren't touched.")
        if not sys.stdin.isatty():
            raise YaaaalragError("Confirmation needed. Use --yes to reset without asking.")
        if input("Type 'yes' to continue: ").strip().lower() != "yes":
            say("Cancelled.")
            return 1
    reset(config, recreate=args.recreate)
    say("The index is empty. Run 'yaaaalrag ingest' to fill it again.", style="green")
    return 0


def _serve(args: argparse.Namespace) -> int:
    from yaaaalrag.server import serve

    serve(_load_config(args))
    return 0


def _limit(value: str) -> int:
    from yaaaalrag.search import MAX_LIMIT

    if not value.isdecimal() or not 1 <= int(value) <= MAX_LIMIT:
        raise argparse.ArgumentTypeError(f"must be from 1 to {MAX_LIMIT}")
    return int(value)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="yaaaalrag", description="Private, offline search over your own documents.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        type=Path,
        default=CONFIG_FILE,
        metavar="PATH",
        help="config file (default: ~/.yaaaalrag/config.ini)",
    )
    commands = parser.add_subparsers(title="commands", required=True, metavar="COMMAND")

    def add(name: str, run: Callable[[argparse.Namespace], int], description: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, parents=[common], help=description, description=description)
        command.set_defaults(run=run)
        return command

    add("setup", _setup, "Create the config file and an empty index")

    ingest = add("ingest", _ingest, "Index new and changed documents")
    ingest.add_argument(
        "--allow-empty", action="store_true", help="allow a run that removes every document from the index"
    )

    search = add("search", _search, "Search the index")
    search.add_argument("query", help="words or a phrase to search for")
    search.add_argument("--limit", type=_limit, default=5, metavar="N", help="number of results (default: 5)")

    add("status", _status, "Show the configuration and what's indexed")

    reset = add("reset", _reset, "Empty the index; your files aren't touched")
    reset.add_argument(
        "--recreate",
        action="store_true",
        help="also rebuild the tables, needed after switching embedders or upgrading from before 0.7",
    )
    reset.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation")

    add("serve", _serve, "Run the MCP server on stdin and stdout")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    try:
        return args.run(args)
    except YaaaalragError as e:
        error(str(e))
        return 1
    except KeyboardInterrupt:
        error("Interrupted.")
        return 130
    except Exception as e:
        if type(e).__module__.partition(".")[0] not in ("sqlite3", "psycopg2"):
            raise
        error(f"Database error: {str(e).strip()}")
        return 1
