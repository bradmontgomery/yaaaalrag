"""Checks on files that have to agree with each other."""

import json
import re
from pathlib import Path

import pytest

from yaaaalrag import __version__
from yaaaalrag.cli import build_parser
from yaaaalrag.config import Config

ROOT = Path(__file__).parent.parent
DOCS = ["README.md", "docs/plugin.md", "docs/index.html", "skills/search-notes/SKILL.md", "CONTRIBUTING.md"]


def test_plugin_version_matches_the_package():
    manifest = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())
    assert manifest["version"] == __version__
    assert f"## [{__version__}]" in (ROOT / "CHANGELOG.md").read_text()


@pytest.mark.parametrize("name", DOCS)
def test_documented_commands_exist(name):
    text = (ROOT / name).read_text()
    commands = set(re.findall(r"`yaaaalrag (\w+)", text))
    for block in re.findall(r"```bash\n.*?```|<pre>.*?</pre>", text, re.DOTALL):
        commands |= set(re.findall(r"^(?:<pre><code>)?(?:uv run )?yaaaalrag (\w+)", block, re.MULTILINE))
    assert commands
    help_text = build_parser().format_help()
    for command in commands:
        assert re.search(rf"^    {command} ", help_text, re.MULTILINE), command


def test_readme_config_examples_are_valid(tmp_path):
    examples = re.findall(r"```ini\n(.*?)```", (ROOT / "README.md").read_text(), re.DOTALL)
    assert examples
    for example in examples:
        path = tmp_path / "config.ini"
        path.write_text(example)
        config = Config(path)
        config.validate()
        assert config.unknown_settings() == []
