"""Console output for the command-line tools. Never use this in the MCP server."""

import sys

from rich.console import Console
from rich.text import Text


def say(message: str, style: str = "") -> None:
    """Print a message. File names are printed literally, not read as rich markup."""
    Console(soft_wrap=True, highlight=False).print(Text(message, style=style))


def warn(message: str) -> None:
    """Print a warning to stderr."""
    Console(file=sys.stderr, soft_wrap=True, highlight=False).print(Text(message, style="yellow"))


def error(message: str) -> None:
    """Print an error to stderr."""
    Console(file=sys.stderr, soft_wrap=True, highlight=False).print(Text(f"Error: {message}", style="red"))
