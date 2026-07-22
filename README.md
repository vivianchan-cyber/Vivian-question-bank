# Vivian's Question Bank

A tiny command-line tool to jot down questions people ask you, so you can
reply later and never lose track of who's waiting on you.

- **No dependencies** — pure Python standard library (needs Python 3.9+).
- **One file** — `qbank.py`. Copy it anywhere and run it.
- **Your data stays local** — saved to `~/.vivian-qbank.db` (a SQLite file).

## Quick start

```bash
python qbank.py add "When does Tencent go ex-dividend?" --from Alice --topic Tencent
python qbank.py list                 # your open questions (the default)
python qbank.py answer 1 --note "Ex-date 12 Aug, told her on WeChat"
python qbank.py list --all           # open + answered
python qbank.py search dividend      # searches asker / topic / question / answer
python qbank.py show 1
python qbank.py reopen 1             # need to follow up again
python qbank.py rm 1
```

Run `python qbank.py --help` for the full command list.

### Optional: make it a shorter command

```bash
chmod +x qbank.py                    # then run ./qbank.py ...
# or add an alias to your shell profile:
alias qbank='python /path/to/qbank.py'
```

## Commands

| Command | What it does |
|---------|--------------|
| `add "<question>" [--from NAME] [--topic TAG]` | Record a new question |
| `list` | Show open questions (default). `--answered` or `--all` to change the view |
| `answer <id> [--note "<reply>"]` | Mark a question answered, optionally noting what you said |
| `reopen <id>` | Move an answered question back to open |
| `show <id>` | Show one question in full |
| `search <term>` | Search across asker, topic, question and answer text |
| `rm <id>` | Delete a question |

## Where's my data?

By default in `~/.vivian-qbank.db`. To use a different location:

```bash
python qbank.py --db /path/to/my.db list
# or set it once for your shell:
export QBANK_DB=/path/to/my.db
```

## The answer pipeline (optional)

`pipeline.py` is a separate, two-stage "assembly line" that turns a
question into a polished draft — research it, then reason over it and write
it in your voice:

```
[ question ] → Perplexity Sonar → OpenAI GPT-5.6 → [ final answer + Sources ]
                (live facts +        (reasons AND writes
                 sources, kept        in your voice — a
                 separate)            unified model does both)
```

Why two stages? Current OpenAI GPT-5.6 models are *unified* — one model
reasons rigorously **and** writes well — so a separate "reasoning" and
"style" model is no longer needed. The OpenAI stage uses the current
**Responses API** (`POST /v1/responses`); Perplexity is called through its
OpenAI-compatible Chat Completions endpoint.

It needs two paid API keys:

```bash
export PERPLEXITY_API_KEY=pplx-...     # https://www.perplexity.ai/settings/api
export OPENAI_API_KEY=sk-...           # https://platform.openai.com/api-keys
```

Everything else is configured through environment variables (these are the
defaults — override any of them, nothing is hard-coded):

```bash
export PERPLEXITY_MODEL=sonar-pro      # or sonar, sonar-reasoning-pro, ...
export OPENAI_MODEL=gpt-5.6-terra      # balanced default; gpt-5.6-sol for hard questions
export OPENAI_STYLE_MODEL=             # optional: if set, styling becomes a 2nd call
export OPENAI_BASE_URL=https://api.openai.com/v1        # override if needed
export PERPLEXITY_BASE_URL=https://api.perplexity.ai    # override if needed
```

`gpt-5.6-terra` is the balanced everyday default. For a hard question, bump
to the frontier model just for that run — no need to change the env var:

```bash
python pipeline.py "a genuinely tricky question" --model gpt-5.6-sol
```

Then:

```bash
python pipeline.py --check                                   # credentials, reachability + models
python pipeline.py "When is Tencent ex-dividend?" --dry-run  # show prompts, no API calls
python pipeline.py "When is Tencent ex-dividend?"            # draft an answer
python pipeline.py "Hong Kong stamp duty" --mode questions   # generate questions instead
python pipeline.py --qid 3                                    # draft a reply to a saved question
python pipeline.py --qid 3 --save                             # ...and store it as the answer
python pipeline.py "..." --verbose                            # show each stage's output
```

> ⚠️ **Perplexity Agent API migration.** Perplexity's docs note that Sonar
> Chat Completions is migrating to a new **Agent API**. Pointing
> `PERPLEXITY_BASE_URL` at that new API is **not** sufficient on its own — the
> Agent API uses a different request and response format, so `pipeline.py`
> would need code changes to its stage-1 request building and its
> citation/response parsing before it works against it. Treat the base-URL
> override as an escape hatch for compatible endpoints only.

- **Your voice** lives in `style.md` next to the script — paste real samples
  of your own writing there and stage 2 will mimic them.
- **Sources stay honest**: Perplexity's citations are captured as structured
  data and the `Sources:` block is built in code and appended *after* the
  writing model runs — the model is told to emit no URLs, so it can't invent
  or alter a reference.
- **Swap models** with the environment variables above — no code edits.
- **`--check`** confirms credentials and reachability for both providers and,
  for OpenAI, that your chosen model actually exists (via the free
  `GET /v1/models`). Perplexity has no free model-list endpoint, so `--check`
  only verifies its key + reachability — the model name is validated on the
  first real query. **`--dry-run`** prints the exact prompts and models with
  zero API calls.
- No pip installs — it uses only the Python standard library.

## Running the tests

```bash
pip install pytest
pytest
```
