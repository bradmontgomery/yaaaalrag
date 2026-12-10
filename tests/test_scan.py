"""Tests for finding and reading files."""

import pytest

from yaaaalrag.scan import scan


def names(project):
    return sorted(str(d.path).removeprefix(f"{project.notes}/") for d in scan(project.config).documents)


def test_finds_nested_files_with_configured_extensions_in_any_case(project):
    project.write("deep/er/NOTE.MD", "x")
    project.write("script.py", "x")
    assert names(project) == ["aws.md", "bread.md", "deep/er/NOTE.MD"]


@pytest.mark.parametrize("hidden", [".hidden.md", ".git/x.md", ".obsidian/x.md", "ok/.trash/x.md"])
def test_skips_hidden_files_and_folders(project, hidden):
    project.write(hidden, "secret")
    assert names(project) == ["aws.md", "bread.md"]


def test_a_configured_directory_may_itself_be_hidden(project):
    project.write(".private/note.md", "x")
    project.configure(ingestion=f"directories =\n    {project.notes}/.private")
    assert names(project) == [".private/note.md"]


def test_symlinks_may_not_leave_the_directory(project, capsys):
    outside = project.root / "outside.md"
    outside.write_text("secret")
    (project.notes / "escape.md").symlink_to(outside)
    (project.notes / "alias.md").symlink_to(project.notes / "aws.md")
    assert names(project) == ["alias.md", "aws.md", "bread.md"]
    assert "links outside" in capsys.readouterr().err


def test_overlapping_directories_are_read_once(project):
    project.write("sub/note.md", "x")
    project.configure(ingestion=f"directories =\n    {project.notes}\n    {project.notes}/sub")
    assert names(project) == ["aws.md", "bread.md", "sub/note.md"]


def test_skips_empty_and_oversized_files(project, capsys):
    project.write("empty.md", "  \n")
    project.write("huge.md", "x" * (1024 * 1024 + 1))
    project.configure(ingestion=f"directories =\n    {project.notes}\nmax_file_size_mb = 1")
    assert names(project) == ["aws.md", "bread.md"]
    assert "max_file_size_mb" in capsys.readouterr().err


def test_reports_unsupported_extensions(project, capsys):
    project.configure(ingestion=f"directories =\n    {project.notes}\nextensions = .md .xyz")
    scan(project.config)
    assert "'.xyz' files aren't supported" in capsys.readouterr().err


def test_vanished_files_count_as_unreadable(project):
    (project.notes / "dangling.md").symlink_to(project.notes / "gone.md")
    result = scan(project.config)
    assert result.unreadable == {f"{project.notes}/dangling.md"}
