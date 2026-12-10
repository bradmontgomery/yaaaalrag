"""Exceptions whose messages are written for the user and shown without a traceback."""


class YaaaalragError(Exception):
    """Base class for expected, user-facing errors."""


class ConfigError(YaaaalragError):
    """A setting in config.ini is missing or invalid."""


class MissingDependencyError(YaaaalragError):
    """An optional package needed by the current configuration isn't installed."""


class IndexNotReadyError(YaaaalragError):
    """The index doesn't exist yet, is empty, or was built by an incompatible version."""


class IndexMismatchError(YaaaalragError):
    """The index was built with different settings from the ones now configured."""


class IngestError(YaaaalragError):
    """Ingestion was refused or couldn't continue."""
