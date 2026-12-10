"""Tests for the command line, run through its real entry point."""

import sqlite3
import stat
import sys

import pytest

from yaaaalrag import __version__, cli, setup
from yaaaalrag.backends.sqlite import SQLiteBackend


@pytest.fixture
def run(project, capsys):
    """Run a command against the project. Returns its exit code, stdout and stderr."""

    def _run(command, *args):
        code = cli.main([command, "--config", str(project.config_path), *args])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return _run


def test_first_run(tmp_path, capsys):
    path = tmp_path / "new" / "config.ini"
    assert cli.main(["setup", "--config", str(path)]) == 0
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert (tmp_path / "new" / "notes.db").exists()

    path.write_text("# mine\n")
    assert cli.main(["setup", "--config", str(path)]) == 0
    assert path.read_text() == "# mine\n"

    # Still listing the template's example directories
    path.unlink()
    cli.main(["setup", "--config", str(path)])
    capsys.readouterr()
    assert cli.main(["ingest", "--config", str(path)]) == 1
    assert "Directory not found: /path/to/your/notes" in capsys.readouterr().err


def test_setup_tightens_permissions_on_the_default_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "CONFIG_DIR", tmp_path / "home")
    (tmp_path / "home").mkdir(mode=0o755)
    setup.setup(tmp_path / "home" / "config.ini")
    assert stat.S_IMODE((tmp_path / "home").stat().st_mode) == 0o700


def test_ingest_search_status_reset(run):
    code, out, _ = run("ingest")
    assert code == 0
    assert "2 added" in out
    assert "up to date" in run("ingest")[1]

    code, out, _ = run("search", "sourdough", "--limit", "1")
    assert code == 0
    assert out.startswith("File: ")
    assert "bread.md" in out

    code, out, _ = run("status")
    assert code == 0
    assert "Documents:   2" in out

    assert run("reset", "--yes")[0] == 0
    assert "Documents:   0" in run("status")[1]
    assert "never" in run("status")[1]


def test_reset_recreate_upgrades_an_old_index(run, project):
    with sqlite3.connect(project.config.sqlite_path) as conn:
        conn.execute("DROP TABLE index_info")
        conn.execute("CREATE TABLE embedder_info (id INTEGER)")
    conn.close()
    code, _, err = run("ingest")
    assert code == 1
    assert "yaaaalrag reset --recreate" in err

    assert run("reset", "--recreate", "--yes")[0] == 0
    assert run("ingest")[0] == 0


def test_reset_asks_first(run, project, monkeypatch):
    run("ingest")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    assert run("reset")[0] == 1
    assert len(project.indexed()) == 2
    monkeypatch.setattr("builtins.input", lambda prompt: "YES ")
    assert run("reset")[0] == 0
    assert project.indexed() == set()


def test_reset_without_a_terminal_needs_yes(run, project, monkeypatch):
    run("ingest")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    code, _, err = run("reset")
    assert code == 1
    assert "--yes" in err
    assert len(project.indexed()) == 2


def test_failed_documents_give_a_nonzero_exit(semantic_project, run):
    _, model = semantic_project
    model.fail_on = "sourdough"
    code, _, err = run("ingest")
    assert code == 1
    assert "1 documents couldn't be embedded" in err


def test_missing_config_says_what_to_do(tmp_path, capsys):
    assert cli.main(["ingest", "--config", str(tmp_path / "none.ini")]) == 1
    assert "yaaaalrag setup" in capsys.readouterr().err


def test_warnings_about_config(run, project):
    project.configure(
        ingestion=f"directories =\n    {project.notes}\ntypo = 1",
        embedding="model = ollama\nollama_model = m\nollama_base_url = http://example.com:11434",
    )
    _, _, err = run("status")
    assert "Unknown setting" in err
    assert "sent to http://example.com:11434" in err


@pytest.mark.parametrize(
    ("url", "local"),
    [("http://localhost:1", True), ("http://127.0.0.1:1", True), ("http://[::1]:1", True), ("http://10.0.0.5", False)],
)
def test_is_local(url, local):
    assert cli._is_local(url) is local


def test_status_flags_missing_directories(run, project):
    project.notes.rename(project.root / "moved")
    assert "(not found)" in run("status")[1]


def test_database_errors_are_reported_without_a_traceback(run, project):
    project.config.sqlite_path.write_bytes(b"not a database" * 100)
    code, _, err = run("status")
    assert code == 1
    assert "Database error" in err


def test_unexpected_errors_are_not_hidden(run, monkeypatch):
    def broken(self):
        raise ZeroDivisionError

    monkeypatch.setattr(SQLiteBackend, "connect", broken)
    with pytest.raises(ZeroDivisionError):
        run("status")


def test_interrupt(run, monkeypatch):
    def interrupt(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(SQLiteBackend, "connect", interrupt)
    assert run("ingest")[0] == 130


def test_serve_passes_on_the_config(run, project, monkeypatch):
    served = []
    monkeypatch.setattr("yaaaalrag.server.serve", served.append)
    assert run("serve")[0] == 0
    assert served[0].config_path == project.config_path


@pytest.mark.parametrize("limit", ["0", "51", "x", "-1"])
def test_bad_limits_are_usage_errors(limit):
    with pytest.raises(SystemExit) as e:
        cli.main(["search", "x", f"--limit={limit}"])
    assert e.value.code == 2


# Bug 16: 'ingest-notes --help' used to run an ingest
@pytest.mark.parametrize("args", [["--help"], ["ingest", "--help"], ["reset", "--help"], ["--version"]])
def test_help_and_version_do_nothing_else(args, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_load_config", lambda args: pytest.fail("command ran"))
    with pytest.raises(SystemExit) as e:
        cli.main(args)
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert __version__ in out if args == ["--version"] else "usage: yaaaalrag" in out
