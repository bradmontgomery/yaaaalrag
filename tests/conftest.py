"""Shared pytest configuration and fixtures."""

import pytest

# Check if psycopg2 is available
try:
    import psycopg2  # noqa: F401

    HAS_PSYCOPG2 = True
except ImportError:
    HAS_PSYCOPG2 = False

# Marker for tests that require psycopg2
requires_psycopg2 = pytest.mark.skipif(not HAS_PSYCOPG2, reason="psycopg2 not installed")
