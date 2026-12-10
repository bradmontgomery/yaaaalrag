"""Tests for the checks that stop an index being used with the wrong settings."""

from dataclasses import replace

import pytest

from yaaaalrag.errors import IndexMismatchError, IndexNotReadyError
from yaaaalrag.files import atomic_write_text
from yaaaalrag.index_info import SCHEMA_VERSION, IndexInfo, check_compatible

INFO = IndexInfo(SCHEMA_VERSION, 384, embedder="tfidf", model="tfidf", fingerprint="f")


def test_matching_and_empty_indexes_are_accepted(project):
    check_compatible(INFO, project.config)
    check_compatible(IndexInfo(SCHEMA_VERSION, 384), project.config)


def test_other_schema_versions_are_refused(project):
    with pytest.raises(IndexNotReadyError, match="reset --recreate"):
        check_compatible(replace(INFO, schema_version=SCHEMA_VERSION + 1), project.config)


def test_same_embedder_with_another_model_is_refused(project):
    project.configure(embedding="model = sbert\nsbert_model = new")
    with pytest.raises(IndexMismatchError, match="model: old"):
        check_compatible(replace(INFO, embedder="sbert", model="old"), project.config)


def test_quantization_only_matters_for_sqlite(project):
    project.configure(database="backend = postgresql\nvector_quantization = int8")
    check_compatible(INFO, project.config)


def test_a_failed_write_keeps_the_old_file_and_leaves_no_debris(tmp_path):
    path = tmp_path / "file"
    atomic_write_text(path, "old")
    with pytest.raises(UnicodeEncodeError):
        atomic_write_text(path, "\udc80")
    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]
