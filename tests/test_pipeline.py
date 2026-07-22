"""Fixture-based tests for the answer pipeline.

No network: we stub ``pipeline._request`` with realistic saved Perplexity
(Chat Completions) and OpenAI (Responses API) payloads, and assert on
citation parsing, malformed responses, and API errors. No live/paid calls.
"""

import json

import pytest

import pipeline


# ---------------------------------------------------------------------------
# Realistic saved responses (trimmed but shape-accurate)
# ---------------------------------------------------------------------------

# Perplexity Chat Completions, modern shape with rich `search_results`.
PPLX_WITH_SEARCH_RESULTS = {
    "id": "cmpl-abc123",
    "model": "sonar-pro",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "Tencent (0700.HK) went ex-dividend on 2026-05-21 "
                           "for its FY2025 final dividend of HKD 4.50/share.",
            },
        }
    ],
    "citations": [
        "https://www.hkexnews.hk/tencent-dividend-2026",
        "https://www.tencent.com/en-us/investors.html",
    ],
    "search_results": [
        {
            "title": "Tencent 2026 Dividend Announcement — HKEXnews",
            "url": "https://www.hkexnews.hk/tencent-dividend-2026",
            "date": "2026-05-01",
        },
        {
            "title": "Tencent Investor Relations",
            "url": "https://www.tencent.com/en-us/investors.html",
            "date": None,
        },
    ],
}

# Older/leaner Perplexity shape: only `citations` (URL strings), no search_results.
PPLX_WITH_CITATIONS_ONLY = {
    "model": "sonar",
    "choices": [
        {"message": {"role": "assistant", "content": "Some grounded facts."}}
    ],
    "citations": [
        "https://example.com/a",
        "https://example.com/b",
    ],
}

# Perplexity with no sources at all.
PPLX_NO_SOURCES = {
    "choices": [
        {"message": {"role": "assistant", "content": "Facts without sources."}}
    ]
}

# Malformed Perplexity: no `choices`.
PPLX_MALFORMED = {"id": "cmpl-x", "model": "sonar-pro", "error_note": "no choices"}

# OpenAI Responses API — canonical shape (no top-level output_text in raw JSON).
OPENAI_RESPONSES_OK = {
    "id": "resp_123",
    "object": "response",
    "model": "gpt-5.6-terra",
    "output": [
        {
            "id": "msg_1",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [
                {
                    "type": "output_text",
                    "text": "Hi! Tencent went ex-dividend on 21 May this year — "
                            "you'd have needed to hold before then. 😊",
                    "annotations": [],
                }
            ],
        }
    ],
}

# OpenAI Responses with a reasoning item before the message (must be skipped).
OPENAI_RESPONSES_WITH_REASONING = {
    "object": "response",
    "output": [
        {"id": "rs_1", "type": "reasoning", "summary": []},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Final styled answer."}],
        },
    ],
}

# Malformed OpenAI Responses: empty output.
OPENAI_RESPONSES_EMPTY = {"object": "response", "output": []}

# Error body shape used by both providers.
OPENAI_ERROR_BODY = {
    "error": {
        "message": "The model `gpt-5.6-nope` does not exist or you do not have access to it.",
        "type": "invalid_request_error",
        "code": "model_not_found",
    }
}


# ---------------------------------------------------------------------------
# Helpers to stub the single network chokepoint, pipeline._request
# ---------------------------------------------------------------------------
def stub_request(monkeypatch, *, perplexity=None, openai=None, calls=None):
    """Route by URL: /chat/completions -> perplexity, /responses -> openai.

    Each of `perplexity`/`openai` is (status_code, dict-or-text).
    """
    def fake(method, url, api_key, payload=None):
        if calls is not None:
            calls.append({"method": method, "url": url, "payload": payload})
        if url.endswith("/chat/completions"):
            code, body = perplexity
        elif url.endswith("/responses"):
            code, body = openai
        elif url.endswith("/models"):
            code, body = openai if "openai" in url or "api.openai" in url else perplexity
        else:  # pragma: no cover - unexpected
            raise AssertionError(f"unexpected URL {url}")
        if not isinstance(body, str):
            body = json.dumps(body)
        return code, body
    monkeypatch.setattr(pipeline, "_request", fake)


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")


# ---------------------------------------------------------------------------
# Citation parsing
# ---------------------------------------------------------------------------
def test_extract_sources_prefers_search_results():
    sources = pipeline._extract_sources(PPLX_WITH_SEARCH_RESULTS)
    assert len(sources) == 2
    assert sources[0] == {
        "title": "Tencent 2026 Dividend Announcement — HKEXnews",
        "url": "https://www.hkexnews.hk/tencent-dividend-2026",
        "date": "2026-05-01",
    }
    # Missing date is normalised to None, not "".
    assert sources[1]["date"] is None


def test_extract_sources_falls_back_to_citations():
    sources = pipeline._extract_sources(PPLX_WITH_CITATIONS_ONLY)
    assert [s["url"] for s in sources] == ["https://example.com/a",
                                           "https://example.com/b"]
    assert all(s["title"] is None for s in sources)


def test_extract_sources_none():
    assert pipeline._extract_sources(PPLX_NO_SOURCES) == []
    assert pipeline._extract_sources(PPLX_MALFORMED) == []


def test_render_sources_numbers_and_formats():
    out = pipeline.render_sources(pipeline._extract_sources(PPLX_WITH_SEARCH_RESULTS))
    assert out.startswith("Sources:")
    assert "[1] Tencent 2026 Dividend Announcement" in out
    assert "https://www.hkexnews.hk/tencent-dividend-2026" in out
    assert "(2026-05-01)" in out


def test_render_sources_empty():
    assert "none returned" in pipeline.render_sources([])


# ---------------------------------------------------------------------------
# Response parsing (Chat Completions + Responses API)
# ---------------------------------------------------------------------------
def test_chat_content_ok():
    assert pipeline._chat_content(PPLX_NO_SOURCES) == "Facts without sources."


def test_chat_content_malformed_raises():
    with pytest.raises(pipeline.PipelineError, match="Unexpected chat response"):
        pipeline._chat_content(PPLX_MALFORMED)


def test_responses_text_ok():
    assert pipeline._responses_text(OPENAI_RESPONSES_OK).startswith("Hi! Tencent")


def test_responses_text_skips_reasoning_item():
    assert pipeline._responses_text(OPENAI_RESPONSES_WITH_REASONING) == "Final styled answer."


def test_responses_text_empty_raises():
    with pytest.raises(pipeline.PipelineError, match="No output_text"):
        pipeline._responses_text(OPENAI_RESPONSES_EMPTY)


# ---------------------------------------------------------------------------
# API errors surface the provider's message
# ---------------------------------------------------------------------------
def test_post_json_raises_with_provider_message(monkeypatch):
    stub_request(monkeypatch, openai=(400, OPENAI_ERROR_BODY), perplexity=(200, {}))
    with pytest.raises(pipeline.PipelineError) as exc:
        pipeline._openai_responses("gpt-5.6-nope", None, "hi")
    assert "does not exist" in str(exc.value)
    assert "400" in str(exc.value)


def test_post_json_non_json_body(monkeypatch):
    stub_request(monkeypatch, openai=(200, "<html>gateway timeout</html>"),
                 perplexity=(200, {}))
    with pytest.raises(pipeline.PipelineError, match="Non-JSON response"):
        pipeline._openai_responses("gpt-5.6-terra", None, "hi")


def test_network_error_raises_pipeline_error(monkeypatch):
    import urllib.error

    def boom(*a, **k):
        raise urllib.error.URLError("name resolution failed")
    monkeypatch.setattr(pipeline.urllib.request, "urlopen", boom)
    with pytest.raises(pipeline.PipelineError, match="Could not reach"):
        pipeline._request("POST", "https://api.openai.com/v1/responses", "k", {})


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(pipeline.PipelineError, match="Missing OPENAI_API_KEY"):
        pipeline._openai_responses("gpt-5.6-terra", None, "hi")


# ---------------------------------------------------------------------------
# Stage + end-to-end orchestration (all stubbed)
# ---------------------------------------------------------------------------
def test_stage1_research_returns_facts_and_sources(monkeypatch):
    stub_request(monkeypatch, perplexity=(200, PPLX_WITH_SEARCH_RESULTS),
                 openai=(200, OPENAI_RESPONSES_OK))
    facts, sources = pipeline.stage1_research("When is Tencent ex-dividend?")
    assert "ex-dividend" in facts
    assert len(sources) == 2


def test_run_pipeline_appends_sources_in_code(monkeypatch):
    calls = []
    stub_request(monkeypatch, perplexity=(200, PPLX_WITH_SEARCH_RESULTS),
                 openai=(200, OPENAI_RESPONSES_OK), calls=calls)
    final = pipeline.run_pipeline("When is Tencent ex-dividend?", mode="answer")

    # The model's own text has no URL, but the code-appended Sources block does.
    assert "Hi! Tencent went ex-dividend" in final
    assert "Sources:" in final
    assert "https://www.hkexnews.hk/tencent-dividend-2026" in final

    # Requirement #6: the source URLs are NOT sent to the OpenAI stage.
    openai_call = next(c for c in calls if c["url"].endswith("/responses"))
    assert "hkexnews.hk" not in json.dumps(openai_call["payload"])
    # And the OpenAI stage really is the Responses API, not chat/completions.
    assert openai_call["url"].endswith("/v1/responses")
    assert "input" in openai_call["payload"]


def test_run_pipeline_model_override_is_used(monkeypatch):
    calls = []
    stub_request(monkeypatch, perplexity=(200, PPLX_NO_SOURCES),
                 openai=(200, OPENAI_RESPONSES_OK), calls=calls)
    pipeline.run_pipeline("q", mode="answer", model="gpt-5.6-sol")
    openai_call = next(c for c in calls if c["url"].endswith("/responses"))
    assert openai_call["payload"]["model"] == "gpt-5.6-sol"


def test_run_pipeline_handles_no_sources_gracefully(monkeypatch):
    stub_request(monkeypatch, perplexity=(200, PPLX_NO_SOURCES),
                 openai=(200, OPENAI_RESPONSES_OK))
    final = pipeline.run_pipeline("q", mode="answer")
    assert "none returned" in final
