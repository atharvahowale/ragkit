"""CLI smoke tests."""

import json

import pytest

from ragkit import __version__
from ragkit.cli import main


def test_add_then_query(tmp_path, capsys):
    doc = tmp_path / "notes.md"
    doc.write_text(
        "The scheduler runs jobs on a cron expression. "
        "Retries use exponential backoff capped at thirty seconds.",
        encoding="utf-8",
    )
    idx = str(tmp_path / "idx.json")
    assert main(["add", str(doc), "--index", idx]) == 0
    code = main(["query", "backoff policy", "--index", idx, "--top", "2"])
    assert code == 0
    out = capsys.readouterr().out
    assert "notes.md" in out


def test_query_missing_index(tmp_path, capsys):
    code = main(["query", "x", "--index", str(tmp_path / "nope.json")])
    assert code == 2
    assert "no index" in capsys.readouterr().err


def test_query_json_output(tmp_path, capsys):
    doc = tmp_path / "a.txt"
    doc.write_text("alpha beta gamma delta content about networks.", encoding="utf-8")
    idx = str(tmp_path / "idx.json")
    main(["add", str(doc), "--index", idx])
    capsys.readouterr()  # discard 'add' output
    main(["query", "networks", "--index", idx, "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["source"] == "a.txt"


def test_add_directory(tmp_path):
    pkg = tmp_path / "docs"
    pkg.mkdir()
    (pkg / "one.md").write_text("first document about compilers.", encoding="utf-8")
    (pkg / "two.txt").write_text("second document about interpreters.", encoding="utf-8")
    (pkg / "skip.bin").write_bytes(b"\x00\x01")
    assert main(["add", str(pkg), "--index", str(tmp_path / "idx.json")]) == 0


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])

    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"ragkit {__version__}"
