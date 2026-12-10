"""Tests for the embedders."""

import json
import pickle
import stat
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests

from yaaaalrag.embeddings import OllamaEmbedder, SBERTEmbedder, TfidfEmbedder, create_embedder, load_embedder
from yaaaalrag.embeddings.ollama import OllamaError
from yaaaalrag.errors import ConfigError, IndexNotReadyError, MissingDependencyError

CORPUS = ["zebra apple", "mango apple kiwi"]


class TestTfidf:
    @pytest.fixture
    def embedder(self):
        instance = TfidfEmbedder(max_features=8)
        instance.fit(CORPUS)
        return instance

    def test_vectors_are_padded_to_the_dimension(self, embedder):
        vectors = embedder.embed_many(["apple", "unknown"])
        assert [len(v) for v in vectors] == [8, 8]
        assert any(vectors[0])
        assert not any(vectors[1])
        assert embedder.embed_many([]) == []

    def test_survives_saving_exactly(self, embedder, tmp_path):
        path = tmp_path / "new" / "embedder.json"
        embedder.save(path)
        loaded = TfidfEmbedder.load(path)
        assert loaded.embed_many(CORPUS) == embedder.embed_many(CORPUS)
        assert loaded.fingerprint == embedder.fingerprint
        assert loaded.dimension == 8
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    def test_fingerprint_follows_the_corpus(self, embedder):
        same, different = TfidfEmbedder(8), TfidfEmbedder(8)
        same.fit(CORPUS)
        different.fit([*CORPUS, "papaya"])
        assert same.fingerprint == embedder.fingerprint != different.fingerprint
        embedder.fit([*CORPUS, "papaya"])
        assert embedder.fingerprint == different.fingerprint

    def test_must_be_fitted_first(self):
        with pytest.raises(RuntimeError, match="fit"):
            TfidfEmbedder().embed_many(["x"])

    def test_unexpected_fit_errors_are_not_disguised(self):
        with pytest.raises(ValueError, match="raw text documents"):
            TfidfEmbedder().fit("a bare string")

    # Bug 10: loading used to unpickle the file, which can run arbitrary code
    def test_never_unpickles(self, tmp_path):
        marker = tmp_path / "executed"

        class Exploit:
            def __reduce__(self):
                return (marker.touch, ())

        path = tmp_path / "vectorizer.pkl"
        path.write_bytes(pickle.dumps(Exploit()))
        with pytest.raises(IndexNotReadyError, match="older version"):
            TfidfEmbedder.load(path)
        assert not marker.exists()

    @pytest.mark.parametrize("content", ["", "[]", "{}", '{"format": "other"}'])
    def test_damaged_files_are_rejected(self, tmp_path, content):
        path = tmp_path / "embedder.json"
        path.write_text(content)
        with pytest.raises(IndexNotReadyError, match="damaged"):
            TfidfEmbedder.load(path)

    def test_missing_file(self, tmp_path):
        with pytest.raises(IndexNotReadyError, match="doesn't exist"):
            TfidfEmbedder.load(tmp_path / "embedder.json")


class TestSbert:
    @pytest.fixture
    def model_class(self, fake_sentence_transformers):
        model = MagicMock()
        model.encode.side_effect = lambda texts, **kwargs: np.ones((len(texts), 4))
        fake_sentence_transformers.SentenceTransformer = MagicMock(return_value=model)
        return fake_sentence_transformers.SentenceTransformer

    def test_embeds_without_touching_the_network_when_cached(self, model_class):
        embedder = SBERTEmbedder("some-model")
        model_class.assert_not_called()
        assert embedder.embed_many(["a", "b"]) == [[1.0] * 4] * 2
        assert embedder.embed_many([]) == []
        assert embedder.dimension == 4
        model_class.assert_called_once_with("some-model", local_files_only=True)

    def test_downloads_when_not_cached(self, model_class):
        model_class.side_effect = [OSError("not cached"), model_class.return_value]
        SBERTEmbedder("some-model").embed_many(["a"])
        assert model_class.call_args.kwargs == {}

    def test_missing_package(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
        with pytest.raises(MissingDependencyError, match=r"yaaaalrag\[sbert\]"):
            SBERTEmbedder().embed_many(["a"])


class TestOllama:
    @pytest.fixture
    def post(self, monkeypatch):
        mock = MagicMock()
        mock.return_value.json.return_value = {"embeddings": [[0.1, 0.2]]}
        monkeypatch.setattr(requests, "post", mock)
        return mock

    def test_request_and_response(self, post):
        embedder = OllamaEmbedder("nomic", "http://host:1/", timeout=7)
        assert embedder.embed_many(["hi"]) == [[0.1, 0.2]]
        post.assert_called_once_with("http://host:1/api/embed", json={"model": "nomic", "input": ["hi"]}, timeout=7)
        assert embedder.dimension == 2
        assert embedder.fingerprint == "ollama:nomic"
        assert embedder.embed_many([]) == []

    @pytest.mark.parametrize(
        ("failure", "message"),
        [
            (requests.ConnectionError(), "Is it running"),
            (requests.Timeout(), "ollama_timeout"),
            (requests.TooManyRedirects(), "unexpected response"),
        ],
    )
    def test_connection_problems(self, post, failure, message):
        post.side_effect = failure
        with pytest.raises(OllamaError, match=message):
            OllamaEmbedder("nomic").embed_many(["hi"])

    @pytest.mark.parametrize(("status", "message"), [(404, "ollama pull nomic"), (500, "HTTP 500")])
    def test_http_errors(self, post, status, message):
        response = requests.Response()
        response.status_code = status
        post.return_value.raise_for_status.side_effect = requests.HTTPError(response=response)
        with pytest.raises(OllamaError, match=message):
            OllamaEmbedder("nomic").embed_many(["hi"])

    @pytest.mark.parametrize("body", [{}, None, {"embeddings": []}, {"embeddings": [[]]}, {"embeddings": [[1], [2]]}])
    def test_unusable_responses(self, post, body):
        post.return_value.json.return_value = body
        with pytest.raises(OllamaError):
            OllamaEmbedder("nomic").embed_many(["hi"])

    def test_invalid_json(self, post):
        post.return_value.json.side_effect = json.JSONDecodeError("bad", "", 0)
        with pytest.raises(OllamaError, match="unexpected response"):
            OllamaEmbedder("nomic").embed_many(["hi"])


def test_embedders_are_created_from_config(project):
    assert isinstance(create_embedder(project.config), TfidfEmbedder)
    with pytest.raises(IndexNotReadyError):
        load_embedder(project.config)

    project.configure(embedding="model = sbert\nsbert_model = m")
    assert load_embedder(project.config).fingerprint == "sbert:m"

    project.configure(embedding="model = ollama\nollama_model = o")
    assert load_embedder(project.config).fingerprint == "ollama:o"

    project.configure(embedding="model = ollama")
    with pytest.raises(ConfigError, match="ollama_model"):
        create_embedder(project.config)
