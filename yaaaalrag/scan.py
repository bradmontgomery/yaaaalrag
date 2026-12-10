"""Find and read the files to index."""

import hashlib
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from yaaaalrag.config import Config
from yaaaalrag.console import warn
from yaaaalrag.errors import IngestError
from yaaaalrag.extractors import ExtractionError, extract_text, supported_extensions


@dataclass
class Document:
    """A file's extracted text."""

    path: str
    content: str
    content_hash: str


@dataclass
class ScanResult:
    """Everything found in the ingestion directories."""

    documents: list[Document] = field(default_factory=list)
    unreadable: set[str] = field(default_factory=set)
    unreadable_dirs: list[Path] = field(default_factory=list)

    def may_still_exist(self, path: str) -> bool:
        """Whether an indexed file is absent from documents only because it couldn't be read."""
        return path in self.unreadable or any(Path(path).is_relative_to(d) for d in self.unreadable_dirs)


def content_hash(content: str, chunk_size: int, chunk_overlap: int) -> str:
    """Hash a document with its chunking settings, so changing either re-indexes the file."""
    return hashlib.sha256(f"{chunk_size}:{chunk_overlap}\0{content}".encode()).hexdigest()


def check_directories(directories: list[Path]) -> None:
    """Make sure every configured directory is there.

    An unmounted drive or a typo would otherwise look like all its notes had been deleted.

    Raises:
        IngestError: If none are configured or any is missing
    """
    if not directories:
        raise IngestError("No directories to index. List them under [ingestion] directories in config.ini.")
    missing = [str(d) for d in directories if not d.is_dir()]
    if missing:
        raise IngestError(
            f"Directory not found: {', '.join(missing)}. Nothing was changed. "
            "Reconnect the drive, or fix [ingestion] directories in config.ini."
        )


def iter_files(directories: list[Path], extensions: list[str], unreadable_dirs: list[Path]) -> Iterator[Path]:
    """Yield matching files in a stable order, each once.

    Skips hidden files and folders (such as .git, .obsidian and .trash) and symlinks that lead
    outside the directory being indexed.

    Args:
        directories: Directories to search
        extensions: Lowercase extensions with leading dots
        unreadable_dirs: Subdirectories that can't be listed are appended here
    """
    seen: set[Path] = set()

    def on_error(e: OSError) -> None:
        warn(f"Can't read directory {e.filename}: {e.strerror}")
        unreadable_dirs.append(Path(e.filename))

    for root in directories:
        resolved_root = root.resolve()
        for parent, dir_names, file_names in os.walk(root, onerror=on_error):
            dir_names[:] = sorted(name for name in dir_names if not name.startswith("."))
            for name in sorted(file_names):
                path = Path(parent, name)
                if name.startswith(".") or path.suffix.lower() not in extensions or path in seen:
                    continue
                if path.is_symlink() and not path.resolve().is_relative_to(resolved_root):
                    warn(f"Skipping {path}: it links outside {root}")
                    continue
                seen.add(path)
                yield path


def scan(config: Config) -> ScanResult:
    """Read every file to index.

    Raises:
        IngestError: If a configured directory is missing
    """
    directories = config.ingestion_directories
    check_directories(directories)

    extensions = config.ingestion_extensions
    for extension in sorted(set(extensions) - supported_extensions()):
        warn(f"'{extension}' files aren't supported and will be skipped")

    result = ScanResult()
    supported = [e for e in extensions if e in supported_extensions()]
    for path in iter_files(directories, supported, result.unreadable_dirs):
        try:
            size = path.stat().st_size
            if size > config.max_file_size:
                warn(f"Skipping {path}: it's larger than max_file_size_mb")
                continue
            content = extract_text(path).replace("\x00", "")
        except ExtractionError as e:
            warn(f"Skipping {path}: {e.reason}")
            result.unreadable.add(str(path))
            continue
        except OSError as e:
            warn(f"Skipping {path}: {e.strerror}")
            result.unreadable.add(str(path))
            continue
        if content.strip():
            digest = content_hash(content, config.chunk_size, config.chunk_overlap)
            result.documents.append(Document(str(path), content, digest))
    return result
