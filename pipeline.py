#!/usr/bin/env python3
"""Vivian's answer pipeline — a two-stage LLM assembly line.

    [ question / topic ]
            │
            ▼
    1. Perplexity Sonar   ── live web research  (Chat Completions API)
            │   ├─ facts (prose)  ──────────────┐
            │   └─ sources (structured list) ────┼─►  held aside by code;
            │                                     │    NEVER sent back through
            ▼                                     │    an LLM to be edited
    2. OpenAI GPT-5.6      ── reasons over the    │
            │   facts AND writes the final        │    (Responses API)
            │   answer in Vivian's voice          │
            │   (told to output no URLs)          │
            ▼                                      │
    [ final answer ]  ◄──── code appends ─────────┘
         + [ Sources ]  (verbatim from stage 1)

Why two stages? Current OpenAI GPT-5.6 models are *unified* — one model
reasons rigorously AND writes well — so a separate "reasoning" and "style"
model is no longer needed. (Set OPENAI_STYLE_MODEL to split them back into
two calls if you ever want to.)

Which OpenAI API? The OpenAI stage uses the current **Responses API**
(POST /v1/responses), not the older Chat Completions endpoint. Perplexity is
still called through its OpenAI-compatible Chat Completions endpoint.

Self-contained: standard library only (urllib for HTTP), no pip installs.

Everything is configured through environment variables — nothing is
hard-coded:

    # --- secrets ---
    export PERPLEXITY_API_KEY=pplx-...
    export OPENAI_API_KEY=sk-...

    # --- model choices (these are the defaults; override any of them) ---
    export PERPLEXITY_MODEL=sonar-pro        # or sonar, sonar-reasoning-pro, ...
    export OPENAI_MODEL=gpt-5.6-terra        # balanced default; gpt-5.6-sol for hard ones
    export OPENAI_STYLE_MODEL=               # optional: if set, style is a 2nd call

    # --- endpoint overrides (rarely needed) ---
    export OPENAI_BASE_URL=https://api.openai.com/v1
    export PERPLEXITY_BASE_URL=https://api.perplexity.ai

Usage:

    python pipeline.py --check                       # credentials + reachability + models
    python pipeline.py "When is Tencent ex-dividend?" --dry-run   # show prompts, no calls
    python pipeline.py "When is Tencent ex-dividend?"             # draft an answer
    python pipeline.py "hard question" --model gpt-5.6-sol        # per-run model override
    python pipeline.py "HK stamp duty" --mode questions           # generate questions
    python pipeline.py --qid 3                        # draft a reply to a saved question
    python pipeline.py --qid 3 --save                 # ...and store it as the answer
    python pipeline.py "..." --verbose                # show each stage's output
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
# Configuration — every value comes from the environment, with a current
# (July 2026) default. Nothing here is hard-coded beyond the fallback.
# ----------------------------------------------------------------------
def _env(name: str, default: str = "") -> str:
    return os.environ.get(name) or default


PERPLEXITY_BASE_URL = _env("PERPLEXITY_BASE_URL", "https://api.perplexity.ai")
OPENAI_BASE_URL = _env("OPENAI_BASE_URL", "https://api.openai.com/v1")

RESEARCH_MODEL = _env("PERPLEXITY_MODEL", "sonar-pro")
REASONING_MODEL = _env("OPENAI_MODEL", "gpt-5.6-terra")
STYLE_MODEL = _env("OPENAI_STYLE_MODEL")  # empty => single unified stage-2 call

REQUEST_TIMEOUT = 180          # seconds per API call
STYLE_FILE = Path(__file__).with_name("style.md")


class PipelineError(RuntimeError):
    """A stage failed in a way worth showing the user plainly."""


# ----------------------------------------------------------------------
# HTTP helpers
# ----------------------------------------------------------------------
def _request(method: str, url: str, api_key: str,
             payload: dict | None = None) -> tuple[int, str]:
    """Make one HTTP request. Returns (status_code, body_text).

    HTTP error *statuses* (401/404/...) are returned, not raised, so callers
    like --check can inspect them. Only genuine network failures raise.
    """
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {api_key}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")
    except urllib.error.URLError as exc:
        raise PipelineError(
            f"Could not reach {url}: {exc.reason}. "
            "Check your network / that outbound HTTPS is allowed."
        ) from exc


def _post_json(url: str, api_key: str, payload: dict) -> dict:
    """POST JSON and return parsed JSON; raise PipelineError on any non-2xx."""
    code, body = _request("POST", url, api_key, payload)
    if code // 100 != 2:
        msg = body
        try:
            msg = json.loads(body)["error"]["message"]
        except Exception:
            pass
        raise PipelineError(f"API error ({code}) from {url}:\n  {msg}")
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"Non-JSON response from {url}: {body[:200]!r}") from exc


def _require_key(name: str) -> str:
    key = os.environ.get(name)
    if not key:
        raise PipelineError(
            f"Missing {name}. Set it first, e.g.:\n    export {name}=your-key-here"
        )
    return key


# -- Perplexity: OpenAI-compatible Chat Completions -------------------------
def _perplexity_chat(messages: list[dict]) -> dict:
    key = _require_key("PERPLEXITY_API_KEY")
    return _post_json(PERPLEXITY_BASE_URL + "/chat/completions", key,
                      {"model": RESEARCH_MODEL, "messages": messages})


def _chat_content(resp: dict) -> str:
    """Extract assistant text from a Chat Completions response."""
    try:
        return resp["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise PipelineError(f"Unexpected chat response shape: {resp!r}") from exc


# -- OpenAI: current Responses API ------------------------------------------
def _openai_responses(model: str, instructions: str | None,
                      input_text: str) -> str:
    """Call POST /v1/responses and return the assistant's text."""
    key = _require_key("OPENAI_API_KEY")
    payload: dict = {"model": model, "input": input_text}
    if instructions:
        payload["instructions"] = instructions
    resp = _post_json(OPENAI_BASE_URL + "/responses", key, payload)
    return _responses_text(resp)


def _responses_text(resp: dict) -> str:
    """Parse text out of a Responses API payload.

    The raw HTTP JSON has no top-level `output_text` convenience field (that
    only exists in the SDKs), so we walk output[].content[] for the first
    `output_text` item. We still accept a top-level `output_text` if some
    gateway provides one.
    """
    try:
        for item in resp.get("output", []) or []:
            if item.get("type") == "message":
                for chunk in item.get("content", []) or []:
                    if chunk.get("type") == "output_text" and chunk.get("text"):
                        return chunk["text"].strip()
    except (AttributeError, TypeError) as exc:
        raise PipelineError(f"Unexpected Responses shape: {resp!r}") from exc
    text = resp.get("output_text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    raise PipelineError(f"No output_text found in Responses payload: {resp!r}")


# ----------------------------------------------------------------------
# Citations are kept structured and separate from any generated prose, so
# the writing model can never invent or modify a source. (Requirement #6.)
# ----------------------------------------------------------------------
def _extract_sources(resp: dict) -> list[dict]:
    """Pull structured sources out of a Perplexity response.

    Prefers the rich `search_results` (title + url + date); falls back to the
    plain `citations` URL list. Returns a list of {title, url, date} dicts.
    """
    results = resp.get("search_results")
    if isinstance(results, list) and results:
        return [
            {
                "title": (r.get("title") or "").strip() or None,
                "url": (r.get("url") or "").strip() or None,
                "date": (r.get("date") or "").strip() or None,
            }
            for r in results if isinstance(r, dict)
        ]
    citations = resp.get("citations")
    if isinstance(citations, list) and citations:
        return [{"title": None, "url": str(u).strip(), "date": None}
                for u in citations if u]
    return []


def render_sources(sources: list[dict]) -> str:
    """Build the human-readable Sources block — in code, never via an LLM."""
    if not sources:
        return "Sources: (none returned by the research step)"
    lines = ["Sources:"]
    for i, s in enumerate(sources, start=1):
        title, url, date = s.get("title"), s.get("url"), s.get("date")
        label = title or url or "(untitled)"
        bit = f"  [{i}] {label}"
        if title and url:
            bit += f" — {url}"
        if date:
            bit += f" ({date})"
        lines.append(bit)
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Stage 1 — Perplexity research
# ----------------------------------------------------------------------
def stage1_research(query: str) -> tuple[str, list[dict]]:
    """Return (facts_prose, structured_sources)."""
    resp = _perplexity_chat([
        {"role": "system", "content":
            "You are a meticulous research assistant. Given a question or "
            "topic, return the key up-to-date facts needed to answer it "
            "accurately. Be concise and specific: include figures, dates, "
            "and named sources. Prioritise the latest information and flag "
            "anything that may have changed recently."},
        {"role": "user", "content": query},
    ])
    return _chat_content(resp), _extract_sources(resp)


# ----------------------------------------------------------------------
# Stage 2 — OpenAI GPT-5.6: reason + write (one unified call by default)
# ----------------------------------------------------------------------
_NO_URLS = ("Do NOT include any URLs, links, footnote markers, or a "
            "'Sources' section — a verified source list is attached "
            "separately by the program. Never invent a reference.")


def _reason_and_write(query: str, facts: str, mode: str, model: str,
                      style_samples: str) -> str:
    """Single GPT-5.6 call that reasons rigorously, then writes in voice."""
    if mode == "questions":
        task = (
            "Using ONLY the research below, first reason privately about the "
            "topic — what matters, what's subtle, which edge cases are worth "
            "probing — then output ONLY a clean list of sharp, non-trivial "
            "questions in my voice. " + _NO_URLS)
        body = f"TOPIC:\n{query}\n\nRESEARCH:\n{facts}"
    else:
        task = (
            "Using ONLY the research below, first reason privately and "
            "rigorously about the correct, complete answer — cover edge cases, "
            "caveats, and common misconceptions — then output ONLY the final "
            "answer, written in my voice, ready to send. If something isn't "
            "supported by the research, say what you'd need to check rather "
            "than guessing. " + _NO_URLS)
        body = f"QUESTION:\n{query}\n\nRESEARCH:\n{facts}"

    instructions = "You answer as me, in my voice.\n\n" + _style_block(style_samples)
    return _openai_responses(model, instructions, f"{task}\n\n{body}")


def _reason_only(query: str, facts: str, mode: str, model: str) -> str:
    """Optional split: reasoning pass (no style), used when OPENAI_STYLE_MODEL set."""
    if mode == "questions":
        instructions = (
            "You are a rigorous question designer. Using the research given, "
            "produce sharp, non-trivial questions covering important edge cases, "
            "each with a one-line note on what it targets. Ignore tone/style. "
            + _NO_URLS)
        body = f"TOPIC:\n{query}\n\nRESEARCH:\n{facts}"
    else:
        instructions = (
            "You are a rigorous analyst. Using ONLY the research given (noting "
            "gaps), produce a structured brief: 1) core answer, 2) key facts, "
            "3) edge cases & caveats, 4) what to double-check. Ignore tone/style. "
            + _NO_URLS)
        body = f"QUESTION:\n{query}\n\nRESEARCH:\n{facts}"
    return _openai_responses(model, instructions, body)


def _style_only(analysis: str, mode: str, style_samples: str) -> str:
    """Optional split: styling pass on OPENAI_STYLE_MODEL."""
    if mode == "questions":
        task = ("Rewrite the following as a clean, final list of questions in "
                "my voice; drop the design notes. " + _NO_URLS)
    else:
        task = ("Rewrite the following into a final answer I can send as-is, in "
                "my voice; keep it accurate and self-contained. " + _NO_URLS)
    instructions = ("You rewrite content in the user's personal voice. You never "
                    "add new facts.\n\n" + _style_block(style_samples))
    return _openai_responses(STYLE_MODEL, instructions, f"{task}\n\n{analysis}")


def _style_block(style_samples: str) -> str:
    if style_samples.strip():
        return ("Match these samples of my writing exactly — vocabulary, "
                "sentence length, formality, punctuation habits, signature "
                "phrases:\n\n=== MY WRITING SAMPLES ===\n"
                f"{style_samples.strip()}\n=== END SAMPLES ===")
    return ("No writing samples were provided, so use a warm, clear, concise "
            "voice — friendly but precise.")


# ----------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------
def run_pipeline(query: str, mode: str = "answer", *,
                 model: str | None = None, verbose: bool = False) -> str:
    model = model or REASONING_MODEL
    style_samples = STYLE_FILE.read_text(encoding="utf-8") if STYLE_FILE.exists() else ""

    def note(label: str) -> None:
        if verbose:
            print(f"\n{'─' * 60}\n{label}\n{'─' * 60}", file=sys.stderr)

    note(f"Stage 1 · Perplexity {RESEARCH_MODEL} — researching…")
    facts, sources = stage1_research(query)
    if verbose:
        print(facts, file=sys.stderr)
        print("\n" + render_sources(sources), file=sys.stderr)

    if STYLE_MODEL:  # optional two-call split
        note(f"Stage 2a · {model} — reasoning ({mode})…")
        analysis = _reason_only(query, facts, mode, model)
        if verbose:
            print(analysis, file=sys.stderr)
        note(f"Stage 2b · {STYLE_MODEL} — writing in your voice…")
        prose = _style_only(analysis, mode, style_samples)
    else:            # default: one unified reason+write call
        note(f"Stage 2 · {model} — reasoning + writing ({mode})…")
        prose = _reason_and_write(query, facts, mode, model, style_samples)

    # Sources are appended here, in code, from stage 1's structured data —
    # the writing model never produced them and cannot have altered them.
    return f"{prose}\n\n{render_sources(sources)}"


def dry_run(query: str, mode: str, model: str) -> None:
    """Print the models and prompts that WOULD be used. No API calls, no cost."""
    style_samples = STYLE_FILE.read_text(encoding="utf-8") if STYLE_FILE.exists() else ""
    split = f"{model} → {STYLE_MODEL}" if STYLE_MODEL else f"{model} (unified)"
    print("DRY RUN — no API calls will be made.\n")
    print(f"Mode:            {mode}")
    print(f"Stage 1 model:   {RESEARCH_MODEL}   @ {PERPLEXITY_BASE_URL}  (Chat Completions)")
    print(f"Stage 2 model:   {split}   @ {OPENAI_BASE_URL}  (Responses API)")
    print(f"Style file:      {STYLE_FILE}  ({'loaded' if style_samples.strip() else 'empty/default voice'})")
    print("\n--- Stage 1 request (Perplexity chat/completions) ---")
    print(f"[system] meticulous research assistant …\n[user] {query}")
    print("\n--- Stage 2 request (OpenAI /responses) ---")
    facts_placeholder = "<facts + sources returned by stage 1 go here>"
    if STYLE_MODEL:
        print(f"2a [instructions] rigorous analyst … {_NO_URLS}\n2a [input] {facts_placeholder}")
        print(f"2b [instructions] rewrite in my voice …\n2b [input] <stage-2a brief>")
    else:
        print(f"[instructions] answer as me, in my voice … (style.md)\n"
              f"[input] reason privately then write final {mode} … {_NO_URLS}\n"
              f"        {facts_placeholder}")
    print("\nSources will be appended verbatim from stage 1 — not generated by the model.")


# ----------------------------------------------------------------------
# Credentials / reachability / model-availability check (Requirement #5).
# No paid calls are made.
# ----------------------------------------------------------------------
def _check_openai() -> bool:
    """OpenAI: genuine model-availability check via the free GET /models."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        print("  ✗ OPENAI_API_KEY not set")
        return False
    try:
        code, body = _request("GET", OPENAI_BASE_URL + "/models", key)
    except PipelineError as exc:
        print(f"  ✗ {exc}")
        return False
    if code == 401:
        print("  ✗ OpenAI key rejected (401) — check the key")
        return False
    if code // 100 != 2:
        print(f"  ✗ OpenAI /models returned {code}")
        return False
    try:
        ids = {m["id"] for m in json.loads(body).get("data", [])}
    except Exception:
        print("  ✗ Could not parse OpenAI /models response")
        return False
    print(f"  ✓ OpenAI reachable, key valid ({len(ids)} models available)")
    ok = True
    wanted = [("OPENAI_MODEL", REASONING_MODEL)]
    if STYLE_MODEL:
        wanted.append(("OPENAI_STYLE_MODEL", STYLE_MODEL))
    for label, model in wanted:
        if model in ids:
            print(f"  ✓ {label}={model} is available")
        else:
            print(f"  ✗ {label}={model} NOT in your available models")
            ok = False
    return ok


def _check_perplexity() -> bool:
    """Perplexity: credential + reachability only.

    Perplexity exposes no free model-list endpoint, so this does NOT verify
    that PERPLEXITY_MODEL exists — only that the host is reachable and the key
    is accepted. The model name is validated on the first real query.
    """
    key = os.environ.get("PERPLEXITY_API_KEY")
    if not key:
        print("  ✗ PERPLEXITY_API_KEY not set")
        return False
    try:
        code, _ = _request("GET", PERPLEXITY_BASE_URL + "/models", key)
    except PipelineError as exc:
        print(f"  ✗ {exc}")
        return False
    if code == 401:
        print("  ✗ Perplexity key rejected (401) — check the key")
        return False
    if code in (200, 400, 404, 405):
        # 200 = it happens to list; 400/404/405 = reachable + key accepted,
        # just no free listing. Either way: connected and authorised.
        print(f"  ✓ Perplexity reachable, key accepted (HTTP {code})")
        print(f"  • PERPLEXITY_MODEL={RESEARCH_MODEL} — NOT verified here "
              "(no free model list); validated on first real query")
        return True
    print(f"  ✗ Perplexity /models returned {code}")
    return False


def cmd_check() -> int:
    print("Checking credentials, reachability and model availability…\n")
    print("Perplexity (stage 1 — credential + reachability check):")
    ppx = _check_perplexity()
    print("\nOpenAI (stage 2 — credential + model-availability check):")
    oai = _check_openai()
    print()
    if ppx and oai:
        print("All good — the pipeline is ready to run.")
        return 0
    print("Some checks failed — fix the above before running the pipeline.")
    return 1


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pipeline",
        description="Research → reason+write: a two-stage answer pipeline.",
    )
    p.add_argument("query", nargs="?", help="the question or topic")
    p.add_argument("--qid", type=int,
                   help="pull the question with this id from the question bank")
    p.add_argument("--mode", choices=("answer", "questions"), default="answer",
                   help="draft an answer (default) or generate questions")
    p.add_argument("--model",
                   help="override OPENAI_MODEL for this run, e.g. gpt-5.6-sol")
    p.add_argument("--check", action="store_true",
                   help="test credentials, reachability + model availability, then exit")
    p.add_argument("--dry-run", action="store_true",
                   help="print the models and prompts that would be used; no API calls")
    p.add_argument("--verbose", action="store_true",
                   help="print each stage's intermediate output to stderr")
    p.add_argument("--save", action="store_true",
                   help="with --qid: store the final draft back as the answer")
    p.add_argument("--db", help="question-bank database path (with --qid/--save)")
    return p


def _load_question_from_bank(qid: int, db: str | None):
    try:
        from qbank import QuestionBank
    except ImportError:
        raise PipelineError("Could not import qbank.py (must sit next to this file).")
    bank = QuestionBank(db_path=db)
    row = bank.get(qid)
    if row is None:
        bank.close()
        raise PipelineError(f"No question #{qid} in the bank.")
    return bank, row["question"]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.check:
        return cmd_check()

    model = args.model or REASONING_MODEL
    bank = None
    query = args.query
    if args.qid is not None:
        try:
            bank, query = _load_question_from_bank(args.qid, args.db)
        except PipelineError as exc:
            print(f"✗ {exc}", file=sys.stderr)
            return 1
        print(f"Question #{args.qid}: {query}\n", file=sys.stderr)
    if not query:
        print("Nothing to do: give a question/topic, or --qid N, or --check.",
              file=sys.stderr)
        if bank:
            bank.close()
        return 2

    if args.dry_run:
        dry_run(query, args.mode, model)
        if bank:
            bank.close()
        return 0

    try:
        final = run_pipeline(query, mode=args.mode, model=model,
                             verbose=args.verbose)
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
