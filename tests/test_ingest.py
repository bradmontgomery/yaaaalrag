"""Ingestion tests, using real files and a real SQLite index."""

import subprocess

import pytest

from yaaaalrag.backends.sqlite import SQLiteBackend
from yaaaalrag.embeddings import TfidfEmbedder
from yaaaalrag.errors import IndexMismatchError, IndexNotReadyError, IngestError
from yaaaalrag.search import Searcher


def vectors(project):
    """Return each indexed file's stored vector."""
    conn = SQLiteBackend(project.config).connect()
    rows = conn.execute("SELECT d.file_path, v.embedding FROM vec_documents v JOIN documents d ON d.id = v.rowid")
    result = dict(rows.fetchall())
    conn.close()
    return result


def test_add_modify_and_delete(project):
    result = project.ingest()
    assert (result.added, result.modified, result.deleted) == (2, 0, 0)
    assert project.search("sourdough") == ["bread.md"]

    project.write("bread.md", "# Pasta\nRolling fresh tagliatelle")
    (project.notes / "aws.md").unlink()
    project.write("gcp.md", "# GCP\nRunning things on google cloud")
    result = project.ingest()

    assert (result.added, result.modified, result.deleted) == (1, 1, 1)
    assert project.indexed() == {"bread.md", "gcp.md"}
    assert project.search("tagliatelle") == ["bread.md"]
    assert project.search("sourdough") == []


def test_unchanged_files_are_not_reindexed(project):
    project.ingest()
    before = vectors(project)
    assert not project.ingest().changed
    assert vectors(project) == before


# Bug 1: refitting TF-IDF used to leave existing vectors in the old vocabulary
def test_every_vector_matches_the_saved_embedder_after_an_incremental_ingest(project):
    project.ingest()
    project.write("animals.md", "aardvark badger capybara dingo elephant")
    project.ingest()

    embedder = TfidfEmbedder.load(project.config.embedder_path)
    backend = SQLiteBackend(project.config)
    conn = backend.connect()
    for path, stored in vectors(project).items():
        [chunk] = backend.get_chunks(conn, path)
        assert stored == backend._encode(embedder.embed_many([chunk.content])[0])
    conn.close()


# Bug 2: an unmounted drive or unreadable file used to look like a deletion
def test_missing_directory_aborts_without_touching_the_index(project):
    project.ingest()
    project.notes.rename(project.root / "elsewhere")
    with pytest.raises(IngestError, match="Directory not found"):
        project.ingest()
    assert project.indexed() == {"aws.md", "bread.md"}


def test_no_directories_aborts_without_touching_the_index(project):
    project.ingest()
    project.configure(ingestion="directories =")
    with pytest.raises(IngestError, match="No directories"):
        project.ingest()
    assert project.indexed() == {"aws.md", "bread.md"}


def test_emptying_the_index_needs_permission(project):
    project.ingest()
    for note in project.notes.iterdir():
        note.unlink()

    with pytest.raises(IngestError, match="--allow-empty"):
        project.ingest()
    assert project.indexed() == {"aws.md", "bread.md"}

    assert project.ingest(allow_empty=True).deleted == 2
    assert project.indexed() == set()
    with pytest.raises(IndexNotReadyError, match="empty"):
        project.search("bread")


def test_ingesting_nothing_into_an_empty_index_is_fine(project):
    for note in project.notes.iterdir():
        note.unlink()
    assert not project.ingest().changed


def test_unreadable_files_keep_their_indexed_content(project):
    project.ingest()
    (project.notes / "bread.md").write_bytes(b"\xff\xfe broken \x80")
    project.write("new.md", "something about zebras")

    result = project.ingest()

    assert (result.added, result.deleted) == (1, 0)
    assert project.search("sourdough") == ["bread.md"]


def test_files_in_unreadable_directories_keep_their_indexed_content(project):
    project.write("private/diary.md", "dear diary")
    project.ingest()
    (project.notes / "private").chmod(0)
    try:
        assert not project.ingest().changed
    finally:
        (project.notes / "private").chmod(0o700)
    assert "diary.md" in project.indexed()


# Bug 3: a crash or failure midway used to leave files partly indexed for good
def test_crash_during_a_rebuild_keeps_the_old_index(project, monkeypatch):
    project.ingest()
    project.write("new.md", "something about zebras")
    real_embed, calls = TfidfEmbedder.embed_many, []

    def crash_on_second_call(self, texts):
        calls.append(texts)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real_embed(self, texts)

    with monkeypatch.context() as patch:
        patch.setattr(TfidfEmbedder, "embed_many", crash_on_second_call)
        with pytest.raises(KeyboardInterrupt):
            project.ingest()

    assert project.search("sourdough") == ["bread.md"]
    assert project.ingest().added == 1
    assert project.search("zebras") == ["new.md"]


def test_crash_before_the_embedder_is_saved_is_detected_and_repaired(project, monkeypatch):
    project.ingest()
    project.write("new.md", "something about zebras")

    def crash(self, path):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(TfidfEmbedder, "save", crash)
        with pytest.raises(KeyboardInterrupt):
            project.ingest()

    with pytest.raises(IndexMismatchError, match="yaaaalrag ingest"):
        project.search("zebras")
    project.ingest()
    assert project.search("zebras") == ["new.md"]


def test_missing_embedder_file_is_rebuilt(project):
    project.ingest()
    project.config.embedder_path.unlink()
    project.ingest()
    assert project.search("sourdough") == ["bread.md"]


def test_file_that_fails_to_embed_keeps_old_content_and_is_retried(semantic_project):
    project, model = semantic_project
    project.ingest()
    project.write("bread.md", "POISON but also updated")
    project.write("new.md", "a fine file")
    model.fail_on = "POISON"

    result = project.ingest()

    assert result.failed == 1
    assert project.search("sourdough", 1) == ["bread.md"]
    assert "new.md" in project.indexed()

    model.fail_on = None
    result = project.ingest()
    assert (result.modified, result.failed) == (1, 0)


def test_pretrained_embedders_only_embed_what_changed(semantic_project):
    project, model = semantic_project
    project.ingest()
    model.embedded.clear()
    project.write("new.md", "a fine file")
    (project.notes / "aws.md").unlink()

    result = project.ingest()

    assert (result.added, result.deleted) == (1, 1)
    assert model.embedded == ["a fine file"]
    assert project.indexed() == {"bread.md", "new.md"}


def test_model_with_a_different_dimension_is_refused(semantic_project):
    project, model = semantic_project
    model.letters = "abc"
    with pytest.raises(IndexMismatchError, match="3-dimension"):
        project.ingest()


# Bug 7: settings that don't fit the index used to go unnoticed, or fail with a database error
@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"embedding": "model = sbert"}, "Embedder mismatch"),
        ({"embedding": "tfidf_max_features = 10"}, "384-dimension"),
        ({"database": "vector_quantization = int8"}, "vector_quantization = none"),
    ],
)
def test_changed_settings_are_refused(project, settings, message):
    project.ingest()
    project.configure(**settings)
    with pytest.raises(IndexMismatchError, match=message):
        project.ingest()
    with pytest.raises(IndexMismatchError, match=message):
        project.search("bread")


def test_long_documents_are_chunked_and_searchable_throughout(project):
    filler = "\n\n".join(f"Paragraph {i} is ordinary filler text." for i in range(500))
    project.write("long.md", f"{filler}\n\nThe treasure is under the rhododendron.")
    project.ingest()
    hits = Searcher(project.config).search("rhododendron").hits
    assert "treasure" in hits[0].content
    assert len(hits[0].content) <= 1000


def test_changing_chunk_settings_reindexes(project):
    project.ingest()
    project.configure(ingestion=f"directories =\n    {project.notes}\nchunk_size = 0")
    assert project.ingest().modified == 2


def test_documents_without_usable_words(project):
    for note in project.notes.iterdir():
        note.write_text("the and of")
    with pytest.raises(IngestError, match="no words"):
        project.ingest()


def test_file_names_that_look_like_markup_are_handled(project):
    path = project.write("[/red] notes [bold].md", "about penguins")  # the folder is named "["
    project.ingest()
    assert Searcher(project.config).search("penguins").hits[0].file_path == str(path)


# Bug 13: ingest used to run 'git pull' without being asked
class TestGitPull:
    @pytest.fixture
    def pulls(self, project, monkeypatch):
        (project.notes / ".git").mkdir()
        calls = []

        def run(command, **kwargs):
            calls.append((command, kwargs))
            return subprocess.CompletedProcess(command, self.returncode, "", "conflict")

        self.returncode = 0
        monkeypatch.setattr(subprocess, "run", run)
        return calls

    def enable(self, project):
        project.configure(ingestion=f"directories =\n    {project.notes}\ngit_pull = true")

    def test_is_off_by_default(self, project, pulls):
        project.ingest()
        assert pulls == []

    def test_only_fast_forwards_and_never_prompts(self, project, pulls):
        self.enable(project)
        project.ingest()
        [(command, kwargs)] = pulls
        assert command == ["git", "pull", "--ff-only"]
        assert kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"

    def test_failure_is_only_a_warning(self, project, pulls, capsys):
        self.enable(project)
        self.returncode = 1
        assert project.ingest().added == 2
        assert "conflict" in capsys.readouterr().err

    def test_timeout_is_only_a_warning(self, project, pulls, capsys, monkeypatch):
        def time_out(command, **kwargs):
            raise subprocess.TimeoutExpired(command, 60)

        monkeypatch.setattr(subprocess, "run", time_out)
        self.enable(project)
        assert project.ingest().added == 2
        assert "timed out" in capsys.readouterr().err

    def test_plain_directories_are_left_alone(self, project, pulls):
        (project.notes / ".git").rmdir()
        self.enable(project)
        project.ingest()
        assert pulls == []
