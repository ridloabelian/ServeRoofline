"""The commands and Python snippets of docs/examples.md and docs/usage.md print what the pages show.

Examples marked "needs the Hugging Face Hub" read a config.json from the Hub; they run only when SERVEROOFLINE_ONLINE=1.
"""
import contextlib
import io
import os
import re
from pathlib import Path

import pytest

from serveroofline import cli

ROOT = Path(__file__).resolve().parents[1]
TEXT = "\n".join((ROOT / f"docs/{page}.md").read_text() for page in ("examples", "usage"))
ONLINE = os.environ.get("SERVEROOFLINE_ONLINE") == "1"
COMMANDS = re.findall(r"(<!-- needs the Hugging Face Hub -->\n\n)?    serveroofline ([^\n]+)\n\n```text\n(.*?)```", TEXT, re.S)
SNIPPETS = re.findall(r"```python\n(.*?)```\n\n```text\n(.*?)```", TEXT, re.S)


def test_the_page_has_its_examples():
    assert len(COMMANDS) == 21 and len(SNIPPETS) == 3


@pytest.mark.parametrize("hub, command, shown", COMMANDS, ids=[c[1] for c in COMMANDS])
def test_command_prints_what_the_page_shows(hub, command, shown, monkeypatch):
    if hub and not ONLINE:
        pytest.skip("needs the Hugging Face Hub; set SERVEROOFLINE_ONLINE=1")
    monkeypatch.chdir(ROOT)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        cli.main(command.split())
    assert out.getvalue() + err.getvalue() == shown


@pytest.mark.parametrize("code, shown", SNIPPETS)
def test_snippet_prints_what_the_page_shows(code, shown, monkeypatch):
    monkeypatch.chdir(ROOT)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(code, {})
    assert out.getvalue() == shown
