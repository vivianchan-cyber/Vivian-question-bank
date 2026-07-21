"""Tests for Vivian's question bank."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qbank import ANSWERED, OPEN, QuestionBank, main  # noqa: E402


@pytest.fixture()
def bank(tmp_path):
    b = QuestionBank(db_path=tmp_path / "qbank.db")
    yield b
    b.close()


def test_add_and_get(bank):
    qid = bank.add("When is the dividend?", asker="Alice", topic="Tencent")
    row = bank.get(qid)
    assert row["question"] == "When is the dividend?"
    assert row["asker"] == "Alice"
    assert row["topic"] == "Tencent"
    assert row["status"] == OPEN
    assert row["created_at"]


def test_add_rejects_empty(bank):
    with pytest.raises(ValueError):
        bank.add("   ")


def test_blank_asker_and_topic_stored_as_null(bank):
    qid = bank.add("Plain question", asker="  ", topic="")
    row = bank.get(qid)
    assert row["asker"] is None
    assert row["topic"] is None


def test_answer_marks_answered_with_note(bank):
    qid = bank.add("Q?")
    assert bank.answer(qid, note="Replied by email")
    row = bank.get(qid)
    assert row["status"] == ANSWERED
    assert row["answer"] == "Replied by email"
    assert row["answered_at"]


def test_answer_missing_id_returns_false(bank):
    assert bank.answer(999) is False


def test_reopen(bank):
    qid = bank.add("Q?")
    bank.answer(qid)
    assert bank.reopen(qid)
    row = bank.get(qid)
    assert row["status"] == OPEN
    assert row["answered_at"] is None


def test_list_defaults_to_open_only(bank):
    open_id = bank.add("still open")
    done_id = bank.add("done one")
    bank.answer(done_id)
    open_ids = [r["id"] for r in bank.list(status=OPEN)]
    assert open_id in open_ids
    assert done_id not in open_ids


def test_list_all_includes_everything(bank):
    a = bank.add("one")
    b = bank.add("two")
    bank.answer(b)
    all_ids = {r["id"] for r in bank.list(status=None)}
    assert all_ids == {a, b}


def test_search_matches_across_fields(bank):
    bank.add("What about margins?", asker="Bob", topic="Banks")
    bank.add("Unrelated", asker="Cara")
    assert len(bank.search("margins")) == 1
    assert len(bank.search("Bob")) == 1
    assert len(bank.search("Banks")) == 1
    assert len(bank.search("nothingmatches")) == 0


def test_search_finds_answer_text(bank):
    qid = bank.add("Q?")
    bank.answer(qid, note="the special reply")
    assert len(bank.search("special")) == 1


def test_remove(bank):
    qid = bank.add("delete me")
    assert bank.remove(qid)
    assert bank.get(qid) is None
    assert bank.remove(qid) is False


def test_counts(bank):
    bank.add("a")
    b = bank.add("b")
    bank.answer(b)
    c = bank.counts()
    assert c[OPEN] == 1
    assert c[ANSWERED] == 1


def test_persists_across_reopen(tmp_path):
    path = tmp_path / "qbank.db"
    b1 = QuestionBank(db_path=path)
    qid = b1.add("persist?", asker="Dana")
    b1.close()

    b2 = QuestionBank(db_path=path)
    row = b2.get(qid)
    assert row is not None
    assert row["asker"] == "Dana"
    b2.close()


def test_cli_add_and_list(tmp_path, capsys):
    db = str(tmp_path / "qbank.db")
    assert main(["--db", db, "add", "CLI question", "--from", "Eve"]) == 0
    out = capsys.readouterr().out
    assert "Added question #1" in out

    assert main(["--db", db, "list"]) == 0
    out = capsys.readouterr().out
    assert "CLI question" in out
    assert "from Eve" in out
    assert "1 open" in out


def test_cli_answer_then_hidden_from_open(tmp_path, capsys):
    db = str(tmp_path / "qbank.db")
    main(["--db", db, "add", "answer me"])
    capsys.readouterr()
    assert main(["--db", db, "answer", "1", "--note", "done"]) == 0
    capsys.readouterr()

    main(["--db", db, "list"])
    out = capsys.readouterr().out
    assert "answer me" not in out
    assert "0 open, 1 answered" in out


def test_cli_answer_unknown_id_returns_1(tmp_path, capsys):
    db = str(tmp_path / "qbank.db")
    assert main(["--db", db, "answer", "42"]) == 1
