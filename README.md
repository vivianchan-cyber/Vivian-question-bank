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

## Running the tests

```bash
pip install pytest
pytest
```
