#!/usr/bin/env python3
"""Vivian's question bank — a tiny CLI to jot down questions people ask
you so you can reply later.

Self-contained: standard library only, one SQLite file, no dependencies.

Usage:

    python qbank.py add "When is the next dividend?" --from Alice --topic Tencent
    python qbank.py list
    python qbank.py answer 3 --note "Told her: ex-date is 12 Aug"
    python qbank.py show 3
    python qbank.py search dividend

The database lives at ~/.vivian-qbank.db by default. Override with the
--db option or the QBANK_DB environment variable. Run
`python qbank.py --help` for the full command list.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import textwrap
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

# Vivian's timezone — timestamps are recorded in local Singapore time.
TZ = ZoneInfo("Asia/Singapore")

DEFAULT_DB = Path.home() / ".vivian-qbank.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asker TEXT,
    topic TEXT,
    question TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    answer TEXT,
    created_at TEXT NOT NULL,
    answered_at TEXT
);
"""

OPEN = "open"
ANSWERED = "answered"


def _now() -> str:
    """Current local timestamp (Asia/Singapore) as an ISO-ish string."""
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M")


def _default_db_path() -> Path:
    """Resolve the database path: QBANK_DB env var, else the home default."""
    env = os.environ.get("QBANK_DB")
    return Path(env) if env else DEFAULT_DB


class QuestionBank:
    """SQLite-backed store for questions. All SQL lives here so the file
    format can be changed later without touching the CLI."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else _default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- writes ---------------------------------------------------------
    def add(self, question: str, asker: str | None = None,
            topic: str | None = None) -> int:
        question = question.strip()
        if not question:
            raise ValueError("question text cannot be empty")
        cur = self._conn.execute(
            "INSERT INTO questions (asker, topic, question, status, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                (asker or "").strip() or None,
                (topic or "").strip() or None,
                question,
                OPEN,
                _now(),
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def answer(self, qid: int, note: str | None = None) -> bool:
        if self.get(qid) is None:
            return False
        self._conn.execute(
            "UPDATE questions SET status = ?, answer = ?, answered_at = ? "
            "WHERE id = ?",
            (ANSWERED, (note or "").strip() or None, _now(), qid),
        )
        self._conn.commit()
        return True

    def reopen(self, qid: int) -> bool:
        if self.get(qid) is None:
            return False
        self._conn.execute(
            "UPDATE questions SET status = ?, answered_at = NULL WHERE id = ?",
            (OPEN, qid),
        )
        self._conn.commit()
        return True

    def remove(self, qid: int) -> bool:
        cur = self._conn.execute("DELETE FROM questions WHERE id = ?", (qid,))
        self._conn.commit()
        return cur.rowcount > 0

    # -- reads ----------------------------------------------------------
    def get(self, qid: int) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM questions WHERE id = ?", (qid,)
        ).fetchone()

    def list(self, status: str | None = OPEN) -> list[sqlite3.Row]:
        if status is None:
            rows = self._conn.execute(
                "SELECT * FROM questions ORDER BY status = 'answered', "
                "created_at DESC, id DESC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM questions WHERE status = ? "
                "ORDER BY created_at DESC, id DESC",
                (status,),
            ).fetchall()
        return list(rows)

    def search(self, term: str) -> list[sqlite3.Row]:
        like = f"%{term.strip()}%"
        rows = self._conn.execute(
            "SELECT * FROM questions WHERE question LIKE ? OR asker LIKE ? "
            "OR topic LIKE ? OR answer LIKE ? ORDER BY created_at DESC, id DESC",
            (like, like, like, like),
        ).fetchall()
        return list(rows)

    def counts(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS n FROM questions GROUP BY status"
        ).fetchall()
        out = {OPEN: 0, ANSWERED: 0}
        for r in rows:
            out[r["status"]] = r["n"]
        return out


# ----------------------------------------------------------------------
# CLI rendering
# ----------------------------------------------------------------------
def _fmt_row(row: sqlite3.Row, wrap: int = 70) -> str:
    mark = "[ ]" if row["status"] == OPEN else "[x]"
    header_bits = [f"#{row['id']:>3} {mark}"]
    if row["asker"]:
        header_bits.append(f"from {row['asker']}")
    if row["topic"]:
        header_bits.append(f"({row['topic']})")
    header_bits.append(f"· {row['created_at']}")
    header = "  ".join(header_bits)

    q = textwrap.fill(
        row["question"], width=wrap,
        initial_indent="      ", subsequent_indent="      ",
    )
    lines = [header, q]
    if row["status"] == ANSWERED and row["answer"]:
        ans = textwrap.fill(
            f"↳ {row['answer']}", width=wrap,
            initial_indent="      ", subsequent_indent="        ",
        )
        lines.append(ans)
    return "\n".join(lines)


def _print_list(rows: list[sqlite3.Row], empty_msg: str) -> None:
    if not rows:
        print(empty_msg)
        return
    for row in rows:
        print(_fmt_row(row))
        print()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="qbank",
        description="Vivian's question bank — mark down questions to reply later.",
    )
    p.add_argument("--db", help="path to the question-bank database file")
    sub = p.add_subparsers(dest="command")

    a = sub.add_parser("add", help="add a new question")
    a.add_argument("question", help="the question text")
    a.add_argument("--from", dest="asker", help="who asked")
    a.add_argument("--topic", help="a tag / topic, e.g. a ticker or theme")

    ls = sub.add_parser("list", help="list questions (open by default)")
    grp = ls.add_mutually_exclusive_group()
    grp.add_argument("--all", action="store_true", help="show every question")
    grp.add_argument("--answered", action="store_true",
                     help="show only answered questions")

    ans = sub.add_parser("answer", help="mark a question answered")
    ans.add_argument("id", type=int)
    ans.add_argument("--note", help="optional: what you replied")

    ro = sub.add_parser("reopen", help="mark an answered question open again")
    ro.add_argument("id", type=int)

    sh = sub.add_parser("show", help="show one question in full")
    sh.add_argument("id", type=int)

    se = sub.add_parser("search", help="search across all questions")
    se.add_argument("term")

    rm = sub.add_parser("rm", help="delete a question")
    rm.add_argument("id", type=int)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        args.command = "list"
        args.all = False
        args.answered = False

    bank = QuestionBank(db_path=getattr(args, "db", None))
    try:
        return _dispatch(bank, args)
    finally:
        bank.close()


def _dispatch(bank: QuestionBank, args: argparse.Namespace) -> int:
    if args.command == "add":
        qid = bank.add(args.question, asker=args.asker, topic=args.topic)
        print(f"Added question #{qid}.")
        return 0

    if args.command == "list":
        if args.all:
            _print_list(bank.list(status=None), "No questions yet.")
        elif args.answered:
            _print_list(bank.list(status=ANSWERED), "No answered questions yet.")
        else:
            _print_list(
                bank.list(status=OPEN),
                "No open questions — you're all caught up! 🎉",
            )
        c = bank.counts()
        print(f"— {c[OPEN]} open, {c[ANSWERED]} answered —")
        return 0

    if args.command == "answer":
        if bank.answer(args.id, note=args.note):
            print(f"Marked #{args.id} answered.")
            return 0
        print(f"No question #{args.id}.")
        return 1

    if args.command == "reopen":
        if bank.reopen(args.id):
            print(f"Reopened #{args.id}.")
            return 0
        print(f"No question #{args.id}.")
        return 1

    if args.command == "show":
        row = bank.get(args.id)
        if row is None:
            print(f"No question #{args.id}.")
            return 1
        print(_fmt_row(row))
        if row["status"] == ANSWERED and row["answered_at"]:
            print(f"      answered {row['answered_at']}")
        return 0

    if args.command == "search":
        _print_list(bank.search(args.term), f"Nothing matches '{args.term}'.")
        return 0

    if args.command == "rm":
        if bank.remove(args.id):
            print(f"Deleted #{args.id}.")
            return 0
        print(f"No question #{args.id}.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
