#!/usr/bin/env python3
"""Vivian's answer pipeline — a three-stage LLM assembly line.

    [ question / topic ]
            │
            ▼
    1. Perplexity (Sonar)   ── fetches live, cited, up-to-date facts
            │
            ▼
    2. OpenAI o3-mini/o1    ── reasons hard, stress-tests with edge cases
            │
            ▼
    3. OpenAI GPT-4o        ── rewrites it in Vivian's own voice
            │
            ▼
    [ final answer / questions ]

Self-contained: standard library only (uses urllib for HTTP), no pip installs.

Usage:

    export PERPLEXITY_API_KEY=pplx-...
    export OPENAI_API_KEY=sk-...

    # Draft an answer to a question (default mode):
    python pipeline.py "When does Tencent go ex-dividend this year?"

    # Generate sharp questions about a topic instead:
    python pipeline.py "Hong Kong stamp duty on stock trades" --mode questions

    # Pull a saved question from the question bank and draft a reply:
    python pipeline.py --qid 3
    python pipeline.py --qid 3 --save        # also store the draft as the answer

    # See each stage's intermediate output:
    python pipeline.py "..." --verbose

Your writing style lives in style.md next to this file (optional but
recommended) — the more samples of your own writing you paste there, the
more stage 3 sounds like you.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

# ----------------------------------------------------------------------
# Configuration — swap these model names freely; the logic doesn't change.
# ----------------------------------------------------------------------
RESEARCH_MODEL = "sonar"       # Perplexity: "sonar" or "sonar-pro"
REASONING_MODEL = "o3-mini"    # OpenAI: "o3-mini", "o1", "o1-mini", ...
STYLE_MODEL = "gpt-4o"         # OpenAI

PERPLEXITY_URL = "https://api.perplexity.ai/chat/completions"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"

REQUEST_TIMEOUT = 120          # seconds per API call
STYLE_FILE = Path(__file__).with_name("style.md")


class PipelineError(RuntimeError):
    """A stage failed in a way worth showing the user plainly."""


# ----------------------------------------------------------------------
# Tiny HTTP helper (OpenAI-compatible chat completions, used by both APIs)
# ----------------------------------------------------------------------
def _chat(url: str, api_key: str, payload: dict) -> dict:
    """POST an OpenAI-style chat-completions request and return the JSON."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        msg = body
        try:  # surface the provider's own error message when there is one
            msg = json.loads(body)["error"]["message"]
        except Exception:
            pass
        raise PipelineError(f"API error ({exc.code}) from {url}:\n  {msg}") from exc
    except urllib.error.URLError as exc:
        raise PipelineError(
            f"Could not reach {url}: {exc.reason}. "
            "Check your network / that outbound HTTPS is allowed."
        ) from exc


def _content(resp: dict) -> str:
    """Pull the assistant text out of a chat-completions response."""
    try:
        return resp["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, AttributeError) as exc:
        raise PipelineError(f"Unexpected API response shape: {resp!r}") from exc


def _require_key(name: str) -> str:
    key = os.environ.get(name)
    if not key:
        raise PipelineError(
            f"Missing {name}. Set it first, e.g.:\n"
            f"    export {name}=your-key-here"
        )
    return key


# ----------------------------------------------------------------------
# The three stages
# ----------------------------------------------------------------------
def stage1_research(query: str) -> str:
    """Perplexity Sonar → live, cited facts."""
    key = _require_key("PERPLEXITY_API_KEY")
    resp = _chat(PERPLEXITY_URL, key, {
        "model": RESEARCH_MODEL,
        "messages": [
            {"role": "system", "content":
                "You are a meticulous research assistant. Given a question or "
                "topic, return the key up-to-date facts needed to answer it "
                "accurately. Be concise and specific: include figures, dates, "
                "and named sources. Prioritise the latest information and flag "
                "anything that may have changed recently."},
            {"role": "user", "content": query},
        ],
    })
    facts = _content(resp)
    # Perplexity returns its sources alongside the message; append them so
    # later stages (and you) can see where the facts came from.
    citations = resp.get("citations") or []
    if citations:
        facts += "\n\nSources:\n" + "\n".join(
            f"  [{i}] {c}" for i, c in enumerate(citations, start=1)
        )
    return facts


def stage2_analyze(query: str, facts: str, mode: str) -> str:
    """OpenAI reasoning model → rigorous analysis + edge cases."""
    key = _require_key("OPENAI_API_KEY")
    if mode == "questions":
        instruction = (
            "You are a rigorous question designer. Using the research below, "
            "generate a set of sharp, non-trivial questions about the topic "
            "that probe real understanding and cover important edge cases. "
            "For each question, add a short note on what makes it good or which "
            "edge case it targets. Ignore tone and personal style for now."
        )
        body = f"TOPIC:\n{query}\n\nRESEARCH:\n{facts}"
    else:  # "answer"
        instruction = (
            "You are a rigorous analyst. Using ONLY the research below (and "
            "explicitly noting any gaps), work out how to answer the question "
            "completely and correctly. Produce a structured brief:\n"
            "  1. The core answer.\n"
            "  2. Key supporting facts.\n"
            "  3. Edge cases, caveats, and common misconceptions.\n"
            "  4. Anything to double-check before relying on this.\n"
            "Ignore tone and personal style for now."
        )
        body = f"QUESTION:\n{query}\n\nRESEARCH:\n{facts}"

    # Reasoning models (o1/o3) reject a custom temperature and use
    # max_completion_tokens, so we keep the payload minimal here.
    resp = _chat(OPENAI_URL, key, {
        "model": REASONING_MODEL,
        "messages": [{"role": "user", "content": f"{instruction}\n\n{body}"}],
    })
    return _content(resp)


def stage3_style(analysis: str, mode: str, style_samples: str) -> str:
    """OpenAI GPT-4o → rewrite in Vivian's voice."""
    key = _require_key("OPENAI_API_KEY")
    if style_samples.strip():
        style_block = (
            "Match these samples of my writing exactly — my vocabulary, "
            "sentence length, level of formality, punctuation habits, and any "
            "signature phrases:\n\n=== MY WRITING SAMPLES ===\n"
            f"{style_samples.strip()}\n=== END SAMPLES ==="
        )
    else:
        style_block = (
            "No writing samples were provided, so use a warm, clear, concise "
            "voice — friendly but precise."
        )

    if mode == "questions":
        task = ("Rewrite the following as a clean, final list of questions in "
                "my voice. Keep them sharp; drop the design notes.")
    else:
        task = ("Rewrite the following into a final answer I can send as-is, "
                "in my voice. Keep it accurate and self-contained; don't invent "
                "anything that isn't supported above.")

    resp = _chat(OPENAI_URL, key, {
        "model": STYLE_MODEL,
        "temperature": 0.7,
        "messages": [
            {"role": "system", "content":
                "You rewrite content in the user's personal voice. You never "
                "add new facts — you only re-express what you are given.\n\n"
                + style_block},
            {"role": "user", "content": f"{task}\n\n{analysis}"},
        ],
    })
    return _content(resp)


def run_pipeline(query: str, mode: str = "answer", *,
                 verbose: bool = False) -> str:
    """Run all three stages and return the final text."""
    style_samples = STYLE_FILE.read_text(encoding="utf-8") if STYLE_FILE.exists() else ""

    def note(label: str) -> None:
        if verbose:
            print(f"\n{'─' * 60}\n{label}\n{'─' * 60}", file=sys.stderr)

    note("Stage 1 · Perplexity Sonar — researching…")
    facts = stage1_research(query)
    if verbose:
        print(facts, file=sys.stderr)

    note(f"Stage 2 · {REASONING_MODEL} — analysing ({mode})…")
    analysis = stage2_analyze(query, facts, mode)
    if verbose:
        print(analysis, file=sys.stderr)

    note(f"Stage 3 · {STYLE_MODEL} — putting it in your voice…")
    final = stage3_style(analysis, mode, style_samples)
    return final


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pipeline",
        description="Research → reason → rewrite: a three-stage answer pipeline.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("query", nargs="?", help="the question or topic")
    src.add_argument("--qid", type=int,
                     help="pull the question with this id from the question bank")

    p.add_argument("--mode", choices=("answer", "questions"), default="answer",
                   help="draft an answer (default) or generate questions")
    p.add_argument("--verbose", action="store_true",
                   help="print each stage's intermediate output to stderr")
    p.add_argument("--save", action="store_true",
                   help="with --qid: store the final draft back as the answer")
    p.add_argument("--db", help="question-bank database path (with --qid/--save)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    bank = None
    query = args.query
    if args.qid is not None:
        try:
            from qbank import QuestionBank
        except ImportError:
            print("Could not import qbank.py (must sit next to this file).",
                  file=sys.stderr)
            return 2
        bank = QuestionBank(db_path=args.db)
        row = bank.get(args.qid)
        if row is None:
            print(f"No question #{args.qid} in the bank.", file=sys.stderr)
            bank.close()
            return 1
        query = row["question"]
        print(f"Question #{args.qid}: {query}\n", file=sys.stderr)

    try:
        final = run_pipeline(query, mode=args.mode, verbose=args.verbose)
    except PipelineError as exc:
        print(f"\n✗ {exc}", file=sys.stderr)
        if bank:
            bank.close()
        return 1

    print(final)

    if args.save and bank is not None:
        bank.answer(args.qid, note=final)
        print(f"\n(Saved as the answer for #{args.qid}.)", file=sys.stderr)
    if bank is not None:
        bank.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
