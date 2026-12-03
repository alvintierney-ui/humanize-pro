"""Automated tests for HumanizePro. Run:  python run_tests.py

Covers: compile checks, chunking, local fallback, settings round-trip,
provider resolution, history, Win32 clipboard, file IO, and the full
humanize pipeline against a mock OpenAI-compatible server.
"""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))

import py_compile  # noqa: E402

import main  # noqa: E402

PASS, FAIL = [], []


def check(name, fn):
    try:
        fn()
        PASS.append(name)
        print(f"  PASS  {name}")
    except Exception as exc:  # noqa: BLE001
        FAIL.append((name, exc))
        print(f"  FAIL  {name}: {exc}")


# ---------------------------------------------------------------- compile

def test_compile():
    for f in ("main.py", "engine.py", "prompt.py", "clipboard_win.py"):
        py_compile.compile(str(APP / f), doraise=True)


# ---------------------------------------------------------------- imports

def test_imports():
    import engine, main, prompt  # noqa: F401


# ---------------------------------------------------------------- chunking

def test_chunking():
    from engine import _chunks, CHUNK_SIZE
    assert _chunks("short text") == ["short text"]
    big = "\n\n".join("para " + "x" * 200 for _ in range(60))
    parts = _chunks(big)
    assert len(parts) > 1
    assert all(len(p) <= CHUNK_SIZE + 250 for p in parts)  # small slack
    assert sum(len(p) for p in parts) >= len(big) - 1000  # nothing lost


# ---------------------------------------------------------------- local fallback

def test_local_fallback():
    import engine
    from engine import humanize
    # hermetic: force a hosted provider with no key so the rule-based
    # fallback triggers (builtin would try the local server instead)
    sp = engine.SETTINGS_FILE
    backup = sp.read_text(encoding="utf-8") if sp.exists() else None
    try:
        sp.write_text(json.dumps({"provider": "openai"}), encoding="utf-8")
        r = humanize("Furthermore, it is important to note that AI will "
                     "delve into the realm of art.", "balanced")
    finally:
        if backup is not None:
            sp.write_text(backup, encoding="utf-8")
        else:
            sp.unlink()
    assert r["provider"] == "local"
    assert "Furthermore" not in r["text"]
    assert "delve" not in r["text"].lower()
    assert r["text"][0].isupper()


def test_empty_input():
    from engine import humanize
    try:
        humanize("   ", "balanced")
        raise AssertionError("should have raised EngineError")
    except Exception as exc:
        assert "empty" in str(exc).lower()


# ---------------------------------------------------------------- settings

def test_settings_roundtrip():
    import engine
    sp = engine.SETTINGS_FILE
    backup = sp.read_text(encoding="utf-8") if sp.exists() else None
    try:
        engine.save_settings("groq", "llama-3.3-70b-versatile",
                             "gsk_test_123", "")
        s = engine.load_settings()
        assert s["provider"] == "groq"
        assert s["keys"]["groq"] == "gsk_test_123"
        provider, model, key, base = engine.resolve_provider()
        assert provider == "groq" and key == "gsk_test_123"
        assert base == "https://api.groq.com/openai/v1"

        # custom base url: trailing slash stripped
        engine.save_settings("custom", "my-model", "k",
                             "http://localhost:9999/v1/")
        provider, model, key, base = engine.resolve_provider()
        assert provider == "custom"
        assert base == "http://localhost:9999/v1"
    finally:
        if backup is not None:
            sp.write_text(backup, encoding="utf-8")
        elif sp.exists():
            sp.unlink()


# ---------------------------------------------------------------- mock server

class MockHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        sys_content = ""
        for m in body.get("messages", []):
            if m["role"] == "system":
                sys_content = m["content"]
        auth = self.headers.get("Authorization", "")
        ok = "AUTH-OK" if "mockkey" in auth else "NO-AUTH"
        out = f"MOCK({len(body['messages'])}msg){ok}"
        resp = {"choices": [{"message": {"content": out}}]}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(resp).encode())

    def log_message(self, *a):  # silence request logs
        pass


def test_mock_pipeline():
    import engine

    server = HTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        sp = engine.SETTINGS_FILE
        backup = sp.read_text(encoding="utf-8") if sp.exists() else None
        try:
            engine.save_settings("custom", "mock-model", "mockkey",
                                 f"http://127.0.0.1:{port}/v1")
            r = engine.humanize("Some plain text that needs humanizing.",
                                "subtle")
            assert r["provider"] == "custom"
            assert r["passes"] == 1
            assert r["text"].startswith("MOCK(")
            assert "AUTH-OK" in r["text"]  # Authorization header was sent

            r3 = engine.humanize("Balanced mode text.", "balanced")
            assert r3["passes"] == 2
        finally:
            if backup is not None:
                sp.write_text(backup, encoding="utf-8")
            elif sp.exists():
                sp.unlink()
    finally:
        server.shutdown()


def test_http_error_mapping():
    from engine import _friendly_http_error
    assert "key" in _friendly_http_error("X", 401, "").lower()
    assert "model" in _friendly_http_error("X", 404, "").lower()
    assert "429" in _friendly_http_error("X", 429, "")
    msg = _friendly_http_error("X", 500, '{"error": {"message": "boom"}}')
    assert "boom" in msg


def test_provider_registry():
    from engine import PROVIDERS
    # 17 providers: 14 hosted + 2 local + custom
    assert len(PROVIDERS) == 17, f"got {len(PROVIDERS)}: {sorted(PROVIDERS)}"
    for name, meta in PROVIDERS.items():
        assert meta["kind"] in ("openai", "anthropic", "google", "azure")
        assert "label" in meta and "needs_key" in meta
    # hosted providers must declare an env var; local ones must not need keys
    for name in ("openai", "anthropic", "google", "groq", "deepseek",
                 "mistral", "together", "xai", "perplexity", "fireworks",
                 "cerebras", "huggingface", "azure"):
        assert PROVIDERS[name]["env"], f"{name} missing env var"
    for name in ("ollama", "lmstudio"):
        assert not PROVIDERS[name]["needs_key"]


def test_free_failover_chain():
    """Resilient call retries 429s and fails over across free models."""
    from engine import FREE_MODEL_FALLBACKS, _is_rate_limit
    assert len(FREE_MODEL_FALLBACKS) >= 3
    assert all(m.endswith(":free") for m in FREE_MODEL_FALLBACKS)
    assert _is_rate_limit(EngineError("Server rate limit / quota hit (429)."))
    assert not _is_rate_limit(EngineError("rejected the API key (401)."))


class ModelsHandler(BaseHTTPRequestHandler):
    """Mock OpenAI-compatible server exposing /models + /chat/completions."""
    def do_GET(self):
        if self.path.endswith("/models"):
            auth = self.headers.get("Authorization", "")
            if "mockkey" not in auth:
                self.send_response(401); self.end_headers()
                self.wfile.write(b'{"error":{"message":"bad key"}}')
                return
            resp = {"data": [{"id": "zeta"}, {"id": "alpha"},
                             {"id": "mid"}]}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode())
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        self.rfile.read(n)
        resp = {"choices": [{"message": {"content": "MOCKCHAT"}}]}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(resp).encode())

    def log_message(self, *a):
        pass


def test_list_models_and_local_providers():
    import engine

    server = HTTPServer(("127.0.0.1", 0), ModelsHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sp = engine.SETTINGS_FILE
    backup = sp.read_text(encoding="utf-8") if sp.exists() else None
    try:
        # hosted-style: key checked via Authorization header
        engine.save_settings("custom", "m", "mockkey",
                             f"http://127.0.0.1:{port}/v1")
        res = engine.list_models()
        assert res["ok"], res.get("error")
        assert res["models"] == ["alpha", "mid", "zeta"]  # sorted

        # local-style: no key, still lists
        engine.save_settings("custom", "m", "", f"http://127.0.0.1:{port}/v1")
        res = engine.list_models()
        assert res["ok"] and len(res["models"]) == 3

        # unreachable local server -> friendly error
        engine.save_settings("lmstudio", "", "", "")
        engine.PROVIDERS["lmstudio"]["base"] = f"http://127.0.0.1:1/v1"
        try:
            res = engine.list_models()
            assert not res["ok"]
            assert "running" in res["error"].lower() or "reach" in res["error"].lower()
        finally:
            engine.PROVIDERS["lmstudio"]["base"] = "http://localhost:1234/v1"
    finally:
        if backup is not None:
            sp.write_text(backup, encoding="utf-8")
        elif sp.exists():
            sp.unlink()
        server.shutdown()


def test_azure_call_shape():
    import engine

    seen = {}

    class AzureHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["api_key_header"] = self.headers.get("api-key")
            n = int(self.headers.get("Content-Length", 0))
            self.rfile.read(n)
            resp = {"choices": [{"message": {"content": "AZURE-OK"}}]}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode())

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), AzureHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sp = engine.SETTINGS_FILE
    backup = sp.read_text(encoding="utf-8") if sp.exists() else None
    try:
        engine.save_settings("azure", "my-deployment", "az-key",
                             f"http://127.0.0.1:{port}")
        r = engine.humanize("Test text for azure.", "subtle")
        assert r["text"] == "AZURE-OK"
        assert "/openai/deployments/my-deployment/chat/completions" in seen["path"]
        assert "api-version=" in seen["path"]
        assert seen["api_key_header"] == "az-key"  # Azure uses api-key header
    finally:
        if backup is not None:
            sp.write_text(backup, encoding="utf-8")
        elif sp.exists():
            sp.unlink()
        server.shutdown()


# ---------------------------------------------------------------- history

def test_history():
    api = main.Api()
    main.HISTORY_FILE.unlink(missing_ok=True)
    # append directly so the test is independent of provider configuration
    api._append_history({"id": "test123", "ts": "t", "mode": "subtle",
                         "input": "History test text for the engine.",
                         "output": "out", "provider": "local", "model": ""})
    items = api.get_history()
    assert len(items) == 1
    assert items[0]["preview"].startswith("History test")
    entry = api.get_history_entry("test123")
    assert entry["output"] == "out"
    api.clear_history()
    assert api.get_history() == []


# ---------------------------------------------------------------- clipboard

class Recorder:
    """Capture progress dicts from the pipeline."""
    def __init__(self):
        self.events = []
    def __call__(self, info):
        self.events.append(info)


def test_options_and_progress():
    import engine

    server = HTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sp = engine.SETTINGS_FILE
    backup = sp.read_text(encoding="utf-8") if sp.exists() else None
    try:
        engine.save_settings("custom", "mock-model", "mockkey",
                             f"http://127.0.0.1:{port}/v1")

        # subtle = 1 pass -> exactly 1 progress event
        rec = Recorder()
        engine.humanize("Options and progress test text.", "subtle",
                        options={"temperature": 0.5, "length": "shorter",
                                 "extra_instructions": "keep it playful"},
                        progress=rec)
        assert len(rec.events) == 1
        ev = rec.events[0]
        assert ev["pass"] == 1 and ev["total_passes"] == 1
        assert ev["chunk"] == 1 and ev["stage"] == "rewriting"

        # balanced = 2 passes -> 2 events with correct stages
        rec = Recorder()
        engine.humanize("Two pass test text.", "balanced", progress=rec)
        assert [e["stage"] for e in rec.events] == ["rewriting", "line-editing"]
        assert rec.events[1]["pass"] == 2

        # temperature clamping: absurd values must not crash
        engine.humanize("clamp test", "subtle", options={"temperature": 99})
        engine.humanize("clamp test", "subtle", options={"temperature": "junk"})

        # ui defaults round-trip
        engine.save_settings("custom", "m", "k", "", ui={"default_mode": "subtle",
                                                          "history_limit": 12})
        ui = engine.get_ui_settings()
        assert ui["default_mode"] == "subtle"
        assert ui["history_limit"] == 12
        assert ui["auto_copy"] is False  # default filled in
    finally:
        if backup is not None:
            sp.write_text(backup, encoding="utf-8")
        elif sp.exists():
            sp.unlink()
        server.shutdown()


def test_history_limit_respected():
    api = main.Api()
    main.HISTORY_FILE.unlink(missing_ok=True)
    import engine
    sp = engine.SETTINGS_FILE
    backup = sp.read_text(encoding="utf-8") if sp.exists() else None
    try:
        engine.save_settings("openai", "", "", "", ui={"history_limit": 5})
        for i in range(8):
            api._append_history({"id": f"e{i}", "ts": "t", "mode": "subtle",
                                 "input": f"item {i}", "output": "o",
                                 "provider": "local", "model": ""})
        assert len(api.get_history()) == 5
    finally:
        main.HISTORY_FILE.unlink(missing_ok=True)
        if backup is not None:
            sp.write_text(backup, encoding="utf-8")
        elif sp.exists():
            sp.unlink()


def test_get_settings_with_broken_custom():
    """Regression: get_settings must not raise when custom has no base URL."""
    import engine
    sp = engine.SETTINGS_FILE
    backup = sp.read_text(encoding="utf-8") if sp.exists() else None
    try:
        engine.save_settings("custom", "", "", "")
        # resolve_provider raises here, but Api.get_settings must not
        s = main.Api().get_settings()
        assert s["provider"] == "custom"
        assert s["has_key"] is False
    finally:
        if backup is not None:
            sp.write_text(backup, encoding="utf-8")
        elif sp.exists():
            sp.unlink()


def test_clipboard():
    import clipboard_win
    marker = f"HumanizePro test {time.time()}"
    ok, err = clipboard_win.set_text(marker)
    assert ok, err
    got, err = clipboard_win.get_text()
    assert err is None, err
    assert got == marker
    # also via the Api surface used by the UI
    api = main.Api()
    r = api.copy_to_clipboard(marker + " v2")
    assert r["ok"], r.get("error")
    got, _ = clipboard_win.get_text()
    assert got == marker + " v2"


# ------------------------------------------- resilience regressions

class _ChatHandler(BaseHTTPRequestHandler):
    """Scripted chat-completions endpoint. `responder(payload, n)` returns
    (status, body) and every request payload is recorded on the class."""

    responder = None
    payloads: list = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw)
        except Exception:  # noqa: BLE001
            payload = {}
        self.payloads.append(payload)
        status, data = self.responder(payload, len(self.payloads))
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class _MockChat:
    """Context manager around _ChatHandler on a free port."""

    def __init__(self, responder):
        handler = type("Handler", (_ChatHandler,),
                       {"responder": staticmethod(responder), "payloads": []})
        self.server = HTTPServer(("127.0.0.1", 0), handler)
        self.handler = handler
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        return False

    @property
    def payloads(self):
        return self.handler.payloads

    @property
    def base(self):
        return f"http://127.0.0.1:{self.port}/v1"


class _TempSettings:
    """Context manager that restores settings.json afterwards."""

    def __enter__(self):
        self.path = None
        self.backup = None
        return self

    def write(self, data: dict):
        import engine
        self.path = engine.SETTINGS_FILE
        self.backup = (self.path.read_text(encoding="utf-8")
                       if self.path.exists() else None)
        engine.SETTINGS_FILE.write_text(json.dumps(data), encoding="utf-8")

    def __exit__(self, *exc):
        if self.path is None:
            return False
        if getattr(self, "backup", None) is not None:
            self.path.write_text(self.backup, encoding="utf-8")
        elif self.path.exists():
            self.path.unlink()
        return False


def _ok(text, finish="stop", usage=None):
    data = {"choices": [{"message": {"content": text},
                         "finish_reason": finish}]}
    if usage:
        data["usage"] = usage
    return (200, data)


def test_http_error_classification():
    """Transient vs model-specific vs our-fault, so retries do the right thing."""
    from engine import _classify_http
    assert _classify_http(401, "bad key") == (False, False)
    assert _classify_http(402, "no credit") == (False, False)
    assert _classify_http(404, "not found") == (False, True)
    assert _classify_http(403, "gone") == (False, True)
    assert _classify_http(429, "slow down") == (True, True)
    assert _classify_http(503, "overloaded") == (True, True)
    assert _classify_http(400, "reasoning is mandatory") == (True, False)
    # a raise carries the same classification
    from engine import EngineError, _raise_http
    try:
        _raise_http("Groq", 401, "")
        raise AssertionError("should have raised")
    except EngineError as exc:
        assert not exc.retryable and not exc.model_fault


def test_free_model_chain():
    """Free OpenRouter models get a real fallback chain; paid ones do not."""
    import engine
    real_pool = engine._free_pool
    engine._free_pool = lambda key: ["pool-a:free", "pool-b:free"]
    try:
        chain = engine._model_chain("openrouter", "google/gemma-4-31b-it:free")
        assert chain[0] == "google/gemma-4-31b-it:free"
        assert len(chain) >= 4
        assert len(set(chain)) == len(chain)  # no duplicates
        assert all(m.endswith(":free") for m in chain)
        assert "pool-a:free" in chain and "pool-b:free" in chain
        # the ids that used to be hardcoded and quietly did not exist
        assert not any(m in chain for m in ("nex-agi/nex-n2.5-pro:free",
                                            "z-ai/glm-5.2:free"))
        # auto picks straight from the free pool
        auto = engine._model_chain("openrouter", "auto")
        assert "pool-a:free" in auto and all(m.endswith(":free") for m in auto)
        # a deliberately chosen paid model is never silently downgraded
        assert engine._model_chain("openrouter", "openai/gpt-4o-mini") == \
            ["openai/gpt-4o-mini"]
        assert engine._model_chain("openai", "gpt-4o-mini") == ["gpt-4o-mini"]
    finally:
        engine._free_pool = real_pool


def test_free_pool_survives_bad_response():
    """Discovery must fall back to the curated list, never to nothing."""
    import engine
    real_cache = engine._read_free_pool_cache
    real_get = engine.requests.get

    class Boom:
        status_code = 500
        text = "nope"

        def json(self):  # pragma: no cover - never reached
            raise AssertionError("should not parse a failed response")

    engine._read_free_pool_cache = lambda: None
    engine.requests.get = lambda *a, **k: Boom()
    try:
        pool = engine._free_pool(None)
        assert pool == list(engine.PREFERRED_FREE_MODELS)
    finally:
        engine._read_free_pool_cache = real_cache
        engine.requests.get = real_get


def test_reasoning_is_disabled_for_openrouter():
    """Thinking tokens ate the output budget and leaked into the answer."""
    import engine
    with _MockChat(lambda p, n: _ok("REWRITTEN")) as srv:
        text = engine._call_llm("openrouter", "m:free", "k", srv.base,
                                "sys", "user", 0.4)
        assert text == "REWRITTEN"
        assert srv.payloads[0]["reasoning"] == {"enabled": False}
        # other providers reject an unknown field, so they must not get it
        engine._call_llm("custom", "m", "k", srv.base, "sys", "user", 0.4)
        assert "reasoning" not in srv.payloads[1]


def test_reasoning_mandatory_is_retried_without_the_flag():
    import engine

    def responder(payload, n):
        if "reasoning" in payload:
            return (400, {"error": {
                "message": "Reasoning is mandatory for this endpoint and "
                           "cannot be disabled."}})
        return _ok("NO-REASONING-OK")

    with _MockChat(responder) as srv:
        text = engine._call_llm("openrouter", "m:free", "k", srv.base,
                                "sys", "user", 0.4)
        assert text == "NO-REASONING-OK"
        assert len(srv.payloads) == 2
        assert "reasoning" in srv.payloads[0]
        assert "reasoning" not in srv.payloads[1]


def test_failover_skips_a_dead_model():
    import engine

    def responder(payload, n):
        if payload.get("model") == "dead-model":
            return (404, {"error": {"message": "model not found"}})
        return _ok("LIVE-ANSWER")

    with _MockChat(responder) as srv, _TempSettings() as ts:
        ts.write({"provider": "custom", "model": "dead-model",
                  "base_url": srv.base, "keys": {"custom": "k"}})
        state = {}
        text = engine._call_llm_resilient(
            "custom", "dead-model", "k", srv.base, "sys", "user", 0.5,
            chain=["dead-model", "live-model"], state=state)
        assert text == "LIVE-ANSWER"
        assert state["model"] == "live-model"
        assert state["switched"] == "dead-model"


def test_auth_error_is_not_swallowed_by_failover():
    """A bad key must surface, not hide behind other model attempts."""
    import engine
    with _MockChat(lambda p, n: (401, {"error": {"message": "bad key"}})) as srv:
        try:
            engine._call_llm_resilient("custom", "m", "k", srv.base,
                                       "sys", "user", 0.5,
                                       chain=["m", "other"], state={})
            raise AssertionError("should have raised")
        except engine.EngineError as exc:
            assert "key" in str(exc).lower()
            assert len(srv.payloads) == 1  # did not bother with model two


def test_empty_truncated_and_leaked_answers_are_model_faults():
    from engine import EngineError, _extract_completion
    assert _extract_completion(
        {"choices": [{"message": {"content": "fine"},
                      "finish_reason": "stop"}]}, "X", "m") == "fine"

    bad = [
        # cut off mid-sentence
        {"choices": [{"message": {"content": "half a sentence"},
                       "finish_reason": "length"}]},
        # spent the whole budget thinking (documented OpenRouter behaviour)
        {"choices": [{"message": {"content": ""},
                       "finish_reason": "length"}],
         "usage": {"completion_tokens": 4000,
                   "completion_tokens_details": {"reasoning_tokens": 4000}}},
        # thinking written into the answer itself
        {"choices": [{"message": {
            "content": "Here's a thinking process:\n1. Analyze User Input"}}]},
    ]
    for data in bad:
        try:
            _extract_completion(data, "X", "m")
            raise AssertionError(f"should have raised for {data}")
        except EngineError as exc:
            assert exc.model_fault and exc.retryable, data


def test_error_inside_a_200_response():
    """OpenRouter reports upstream failures in the body of a 200."""
    import engine
    with _MockChat(lambda p, n: (200, {"error": {
            "message": "Upstream error from Nvidia: overloaded"}})) as srv:
        try:
            engine._call_llm("custom", "m", "k", srv.base, "sys", "user", 0.5)
            raise AssertionError("should have raised")
        except engine.EngineError as exc:
            assert "overloaded" in str(exc)
            assert exc.retryable and exc.model_fault


def test_wall_of_text_is_split_not_truncated():
    """One 40k-char paragraph with no blank lines used to go in one call."""
    from engine import CHUNK_SIZE, _chunks
    wall = "word " * 8000
    parts = _chunks(wall.strip())
    assert len(parts) > 1
    assert all(len(p) <= CHUNK_SIZE for p in parts)
    assert len(" ".join(parts).split()) == 8000  # nothing lost, no split words


def test_sanitize_strips_model_wrappers():
    from engine import _sanitize
    # the tags are assembled here so no editor or tool can eat them
    open_tag = "<" + "think" + ">"
    close_tag = "<" + "/think" + ">"
    assert _sanitize("plain text") == "plain text"
    assert _sanitize("```\nhello\n```") == "hello"
    leaked = open_tag + "carding through options" + close_tag + "\nGood text"
    assert _sanitize(leaked) == "Good text"


def test_request_count_matches_mode():
    """Every pass is one request against the plan's allowance -- no extras.

    The corrective length pass that used to run here was removed because it
    usually did nothing and still cost a request; this locks in the budget.
    """
    import engine
    for mode, expected in (("subtle", 1), ("balanced", 2), ("aggressive", 3)):
        with _MockChat(lambda p, n: _ok("Rewritten text.")) as srv, \
                _TempSettings() as ts:
            ts.write({"provider": "custom", "model": "m",
                      "base_url": srv.base, "keys": {"custom": "k"}})
            result = engine.humanize("Some text that needs rewriting.", mode)
            assert len(srv.payloads) == expected, (mode, len(srv.payloads))
            assert result["requests"] == expected
            assert result["passes"] == expected


def test_daily_free_limit_stops_the_sweep():
    """The account-wide daily cap must not be retried across every model.

    Before: 15 candidates, each with 2 attempts and a sleep between them,
    turned a dead quota into a 30-60 second 'Humanizing...' hang.
    """
    import engine
    saved = dict(engine._QUOTA)
    engine._QUOTA.clear()
    body = {"error": {
        "message": "Rate limit exceeded: free-models-per-day. Add 10 credits",
        "code": 429,
        "metadata": {"limit_source": "openrouter_free_tier_daily"}}}
    try:
        with _MockChat(lambda p, n: (429, body)) as srv:
            try:
                engine._call_llm_resilient(
                    "openrouter", "a:free", "k", srv.base, "s", "u", 0.5,
                    chain=["a:free", "b:free", "c:free", "d:free",
                           "e:free"], state={})
                raise AssertionError("should have raised")
            except engine.EngineError as exc:
                assert "daily limit" in str(exc).lower(), str(exc)
                assert len(srv.payloads) == 1, len(srv.payloads)
    finally:
        engine._QUOTA.clear()
        engine._QUOTA.update(saved)


def test_model_429_moves_on_without_sleeping():
    """A busy model is skipped immediately instead of after a sleep."""
    import engine
    import time as _time
    saved = dict(engine._QUOTA)
    engine._QUOTA.clear()

    def responder(payload, n):
        if payload.get("model") == "busy-model":
            return (429, {"error": {"message": "temporarily rate-limited "
                                               "upstream"}})
        return _ok("SECOND-MODEL-OK")

    try:
        with _MockChat(responder) as srv:
            state = {}
            t0 = _time.time()
            text = engine._call_llm_resilient(
                "openrouter", "busy-model", "k", srv.base, "s", "u", 0.5,
                chain=["busy-model", "free-model"], state=state)
            elapsed = _time.time() - t0
        assert text == "SECOND-MODEL-OK"
        assert len(srv.payloads) == 2, len(srv.payloads)
        assert elapsed < 0.7, f"failover slept instead of moving on: {elapsed:.2f}s"
        assert state["model"] == "free-model"
    finally:
        engine._QUOTA.clear()
        engine._QUOTA.update(saved)


def test_known_quota_exhaustion_makes_no_request():
    """Once the allowance is known to be spent, clicking again is instant."""
    import engine
    import time as _time
    saved = dict(engine._QUOTA)
    engine._QUOTA.clear()
    engine._QUOTA.update({"limit": 50, "remaining": 0,
                          "reset": _time.time() + 3600})
    try:
        with _MockChat(lambda p, n: _ok("never called")) as srv:
            try:
                engine._call_llm_resilient("openrouter", "a:free", "k",
                                           srv.base, "s", "u", 0.5,
                                           chain=["a:free", "b:free"], state={})
                raise AssertionError("should have raised")
            except engine.EngineError as exc:
                assert "50" in str(exc), str(exc)
                assert len(srv.payloads) == 0
        # an expired reset means it is worth trying again
        engine._QUOTA["reset"] = _time.time() - 60
        assert not engine.quota_blocked()
    finally:
        engine._QUOTA.clear()
        engine._QUOTA.update(saved)


def test_quota_headers_are_remembered():
    import engine
    saved = dict(engine._QUOTA)
    engine._QUOTA.clear()

    class FakeResponse:
        headers = {"X-RateLimit-Limit": "50",
                   "X-RateLimit-Remaining": "7",
                   "X-RateLimit-Reset": "1791417600000"}

    try:
        engine._record_quota(FakeResponse())
        q = engine.quota_state()
        assert q["limit"] == 50 and q["remaining"] == 7
        assert q["reset"] == 1791417600.0
        assert not engine.quota_blocked()
        assert "50" in engine.quota_message()
    finally:
        engine._QUOTA.clear()
        engine._QUOTA.update(saved)


def test_per_provider_model_and_base_memory():
    """Switching providers must not carry the previous one's model id."""
    import engine
    with _TempSettings() as ts:
        ts.write({})
        engine.save_settings("openrouter", "some/free-model:free", "k1", "")
        engine.save_settings("openai", "gpt-4o-mini", "k2", "")
        s = engine.load_settings()
        assert s["models"]["openrouter"] == "some/free-model:free"
        assert s["models"]["openai"] == "gpt-4o-mini"
        assert s["keys"]["openrouter"] == "k1"
        assert s["keys"]["openai"] == "k2"
        # a per-provider base URL is honored, and only for that provider
        engine.save_settings("custom", "m", "k", "http://localhost:9000/v1")
        engine.save_settings("openrouter", "some/free-model:free", "", "")
        _, _, _, base = engine.resolve_provider()
        assert base == "https://openrouter.ai/api/v1"
        engine.save_settings("custom", "m", "", "")
        assert engine.load_settings()["bases"].get("custom") is None


def test_ui_contract():
    """The UI and the Python side must agree on ids and API methods.

    This is the check that keeps the frontend honest: a missing api method or
    a renamed element id shows up as a silent 'Bridge error' at runtime.
    """
    import re as _re
    js = (APP / "ui" / "app.js").read_text(encoding="utf-8")
    html = (APP / "ui" / "index.html").read_text(encoding="utf-8")

    api = main.Api()
    methods = set(_re.findall(r"pywebview\.api\.([A-Za-z_][A-Za-z0-9_]*)\(", js))
    assert methods, "no pywebview.api calls found -- did app.js move?"
    for name in sorted(methods):
        assert callable(getattr(api, name, None)), \
            f"app.js calls api.{name}() but Api has no such method"

    ids = set(_re.findall(r'id="([^"]+)"', html))
    wanted = set(_re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', js))
    wanted |= set(_re.findall(r'getElementById\("([A-Za-z0-9_-]+)"\)', js))
    missing = sorted(wanted - ids)
    assert not missing, f"app.js expects element ids that index.html lacks: {missing}"

    # every provider in the dialog must be a real provider, and none twice
    block = _re.search(r'<select id="providerSelect">(.*?)</select>', js + html,
                       _re.S)
    assert block, "providerSelect dropdown not found"
    options = _re.findall(r'<option value="([a-z0-9_]+)">', block.group(1))
    from engine import PROVIDERS
    for value in options:
        assert value in PROVIDERS, f"settings dialog offers unknown provider {value}"
    assert len(options) == len(set(options)), "duplicate provider option"
    assert set(options) == set(PROVIDERS), "dialog and provider registry disagree"


def test_get_settings_exposes_per_provider_memory():
    import engine
    with _TempSettings() as ts:
        ts.write({})
        engine.save_settings("openai", "gpt-4o-mini", "k", "")
        s = main.Api().get_settings()
        assert s["provider"] == "openai"
        assert s["models"]["openai"] == "gpt-4o-mini"
        assert s["defaults"]["anthropic"]  # dialog can offer per-provider defaults
        assert "bases" in s


# ---------------------------------------------------------------- run

if __name__ == "__main__":
    print("== HumanizePro test suite ==")
    check("compile all modules", test_compile)
    check("imports", test_imports)
    check("chunking", test_chunking)
    check("local fallback cleanup", test_local_fallback)
    check("empty input error", test_empty_input)
    check("settings round-trip", test_settings_roundtrip)
    check("mock LLM pipeline (subtle+balanced)", test_mock_pipeline)
    check("http error mapping", test_http_error_mapping)
    check("provider registry (17 providers)", test_provider_registry)
    check("list_models + local providers", test_list_models_and_local_providers)
    check("azure call shape", test_azure_call_shape)
    check("history add/read/clear", test_history)
    check("options + progress pipeline", test_options_and_progress)
    check("history limit respected", test_history_limit_respected)
    check("get_settings with broken custom config", test_get_settings_with_broken_custom)
    check("win32 clipboard round-trip", test_clipboard)
    check("http error classification", test_http_error_classification)
    check("free model chain", test_free_model_chain)
    check("free pool fallback on bad response", test_free_pool_survives_bad_response)
    check("reasoning disabled for openrouter", test_reasoning_is_disabled_for_openrouter)
    check("reasoning-mandatory retry", test_reasoning_mandatory_is_retried_without_the_flag)
    check("failover skips a dead model", test_failover_skips_a_dead_model)
    check("auth error is never swallowed", test_auth_error_is_not_swallowed_by_failover)
    check("empty/truncated/leaked answers", test_empty_truncated_and_leaked_answers_are_model_faults)
    check("error inside a 200 response", test_error_inside_a_200_response)
    check("wall of text is split", test_wall_of_text_is_split_not_truncated)
    check("sanitize wrappers", test_sanitize_strips_model_wrappers)
    check("one request per pass", test_request_count_matches_mode)
    check("daily free limit stops the sweep", test_daily_free_limit_stops_the_sweep)
    check("model 429 fails over without sleeping", test_model_429_moves_on_without_sleeping)
    check("known quota exhaustion is instant", test_known_quota_exhaustion_makes_no_request)
    check("quota headers remembered", test_quota_headers_are_remembered)
    check("per-provider model/base memory", test_per_provider_model_and_base_memory)
    check("get_settings per-provider memory", test_get_settings_exposes_per_provider_memory)
    check("ui <-> python contract", test_ui_contract)

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        sys.exit(1)
