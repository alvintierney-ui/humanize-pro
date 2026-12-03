"""HumanizePro -- native Windows desktop app (pywebview).

Run via  pythonw main.py  or the bundled  Start HumanizePro.bat.

The Python side is the backend: it owns the API keys, runs the multi-pass
humanization engine, and exposes a small API object to the web UI.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import webview

from engine import (PROVIDERS, EngineError, get_ui_settings, humanize,
                    list_models, load_settings, quota_blocked, quota_message,
                    quota_state, resolve_provider, save_settings)

APP_DIR = Path(__file__).resolve().parent
HISTORY_FILE = APP_DIR / "history.json"

UI = APP_DIR / "ui" / "index.html"


class Api:
    """Exposed to the frontend as window.pywebview.api."""

    # ------------------------------------------------ engine
    def humanize(self, text: str, mode: str, options: dict | None = None) -> dict:
        try:
            result = humanize(text, mode, options=options,
                              progress=self._emit_progress)
        except EngineError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 -- surface anything friendly
            return {"ok": False, "error": f"Unexpected error: {exc}"}

        entry = {
            "id": uuid.uuid4().hex[:8],
            "ts": time.strftime("%Y-%m-%d %H:%M"),
            "mode": mode,
            "input": text,
            "output": result["text"],
            "provider": result.get("provider", "local"),
            "model": result.get("model", ""),
        }
        self._append_history(entry)
        return {
            "ok": True,
            "text": result["text"],
            "provider": result.get("provider"),
            "model": result.get("model"),
            "passes": result.get("passes", 0),
            "seconds": result.get("seconds"),
            "note": result.get("note", ""),
            # set when the configured model was unavailable and the engine
            # quietly answered with a different one
            "model_note": result.get("model_note", ""),
            "words_in": result.get("words_in", 0),
            "words_out": result.get("words_out", 0),
            # what the run cost, so a 50/day free allowance is not a surprise
            "requests": result.get("requests", 0),
            "quota": result.get("quota", {}),
        }

    def _emit_progress(self, info: dict) -> None:
        """Push pass/chunk progress to the UI (fire-and-forget)."""
        try:
            for w in webview.windows:
                w.evaluate_js(
                    f"window.__hpProgress && window.__hpProgress({json.dumps(info)})")
        except Exception:
            pass  # progress is cosmetic; never break the run over it

    # ------------------------------------------------ settings
    def get_settings(self) -> dict:
        s = load_settings()
        provider = s.get("provider", "openrouter")
        if provider not in PROVIDERS:
            provider = "openrouter"
        model = s.get("model", "") or PROVIDERS[provider]["default_model"]
        # resolve_provider() raises for custom-without-base-url; don't let
        # that block the Settings dialog from opening.
        try:
            _, _, key, base = resolve_provider()
        except EngineError:
            key, base = None, ""
        if not base:
            base = (s.get("bases", {}).get(provider)
                    or s.get("base_url", "")
                    or PROVIDERS[provider]["base"])
        return {
            "provider": provider,
            "model": model,
            "base_url": base or "",
            "has_key": bool(key),
            # per-provider memory, so the dialog can put back the model and
            # base URL that belong to whichever provider is selected
            "models": s.get("models", {}),
            "bases": s.get("bases", {}),
            "defaults": {name: meta["default_model"]
                         for name, meta in PROVIDERS.items()},
        }

    def save_settings(self, provider: str, model: str, api_key: str,
                      base_url: str, ui: dict | None = None) -> dict:
        save_settings(provider, model, api_key, base_url, ui=ui)
        # validate immediately so the user learns about a bad key now
        try:
            resolve_provider()
            return {"ok": True}
        except EngineError as exc:
            # settings were still saved; report the problem to show in UI
            return {"ok": True, "warning": str(exc)}

    def get_ui_settings(self) -> dict:
        return get_ui_settings()

    def get_models(self) -> dict:
        """Live model list from the currently configured provider."""
        try:
            return list_models()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"Could not list models: {exc}"}

    def test_connection(self) -> dict:
        """Resolve settings and report a clear, friendly status."""
        try:
            provider, model, key, base = resolve_provider()
        except EngineError as exc:
            return {"ok": False, "error": str(exc)}
        meta_provider = provider
        if not key and meta_provider not in ("ollama", "lmstudio", "custom"):
            return {"ok": False,
                    "error": (f"No API key set for {provider}. Paste one in "
                              "Settings, or pick Ollama/LM Studio to run "
                              "locally for free.")}
        if provider in ("ollama", "lmstudio", "custom"):
            # local endpoints: verify by listing models (also proves reachable)
            result = list_models()
            if result["ok"]:
                n = len(result["models"])
                return {"ok": True,
                        "message": f"Connected to {provider} -- {n} model(s) available."}
            return {"ok": False,
                    "error": (result["error"] +
                              ("  Is the server running?" if provider != "custom" else ""))}
        # hosted providers: prove the key works with a live /models call
        result = list_models()
        if not result["ok"]:
            return {"ok": False, "error": result["error"]}
        models = result["models"]
        message = (f"{provider} connected -- {len(models)} models available "
                   f"(model: {model}).")
        if model and model not in models:
            return {"ok": True, "message": message,
                    "warning": (f"\"{model}\" is not in {provider}'s current "
                                "model list, so runs may fail. Click Load "
                                "models and pick a live one.")}
        if provider == "openrouter" and model.endswith(":free"):
            # free ids are shared upstream and the daily allowance is small
            q = quota_state()
            used = ""
            if q.get("limit"):
                left = q.get("remaining")
                used = (f" {left} of {q['limit']} free requests left today."
                        if left is not None else "")
            if q.get("remaining") == 0 and quota_blocked():
                return {"ok": True, "message": message, "warning": quota_message()}
            return {"ok": True, "message": message,
                    "warning": ("Free models share a small daily allowance"
                                f" ({q.get('limit') or 50} requests/day).{used}"
                                " Subtle mode costs one request, Balanced two,"
                                " Aggressive three. If a model is busy the app"
                                " fails over automatically.")}
        return {"ok": True, "message": message}

    # ------------------------------------------------ history
    def _history_limit(self) -> int:
        try:
            return max(5, min(int(get_ui_settings().get("history_limit", 50)), 500))
        except (TypeError, ValueError):
            return 50

    def get_history(self) -> list:
        entries = self._read_history()
        return [{"id": e["id"], "ts": e["ts"], "mode": e["mode"],
                 "provider": e.get("provider", "local"),
                 "preview": (e["input"][:120] +
                             ("..." if len(e["input"]) > 120 else ""))}
                for e in entries]

    def get_history_entry(self, entry_id: str) -> dict:
        for e in self._read_history():
            if e["id"] == entry_id:
                return e
        return {"error": "not found"}

    def delete_history_entry(self, entry_id: str) -> dict:
        entries = [e for e in self._read_history() if e["id"] != entry_id]
        HISTORY_FILE.write_text(json.dumps(entries, indent=1),
                                encoding="utf-8")
        return {"ok": True}

    def clear_history(self) -> dict:
        HISTORY_FILE.write_text("[]", encoding="utf-8")
        return {"ok": True}

    # ------------------------------------------------ files
    def pick_and_read_file(self) -> dict:
        """Native open dialog (.txt/.md/.docx), read full path, return text."""
        paths = webview.windows[0].create_file_dialog(
            webview.OPEN_DIALOG,
            allow_multiple=False,
            file_types=("Text & Documents (*.txt;*.md;*.docx)",),
        )
        if not paths:
            return {"ok": False, "cancelled": True}
        path = paths[0]
        try:
            p = Path(path)
            if p.suffix.lower() == ".docx":
                import mammoth
                text = mammoth.extract_text(str(p)).value
            else:
                text = p.read_text(encoding="utf-8", errors="replace")
            if len(text) > 2_000_000:
                return {"ok": False, "error": "File too large (max ~2M chars)."}
            return {"ok": True, "text": text,
                    "name": p.name}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"Could not read file: {exc}"}

    def save_text_dialog(self, text: str) -> dict:
        """Native save dialog; writes the humanized text where the user picks."""
        path = webview.windows[0].create_file_dialog(
            webview.SAVE_DIALOG,
            save_filename=f"humanized_{time.strftime('%Y%m%d_%H%M')}.txt",
            file_types=("Text file (*.txt)",),
        )
        if not path:
            return {"ok": False, "cancelled": True}
        try:
            Path(path if isinstance(path, str) else path[0]).write_text(
                text, encoding="utf-8")
            return {"ok": True, "path": str(path)}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"Could not save: {exc}"}

    def copy_to_clipboard(self, text: str) -> dict:
        """Clipboard from the Python side (WebView may block the web API)."""
        import clipboard_win
        ok, err = clipboard_win.set_text(text)
        return {"ok": ok, **({"error": err} if err else {})}

    # ------------------------------------------------ helpers
    def _read_history(self) -> list:
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _append_history(self, entry: dict) -> None:
        entries = self._read_history()
        entries.insert(0, entry)
        entries = entries[:self._history_limit()]
        HISTORY_FILE.write_text(json.dumps(entries, indent=1),
                                encoding="utf-8")


def main() -> None:
    api = Api()
    window = webview.create_window(
        "HumanizePro",
        str(UI),
        js_api=api,
        width=1200,
        height=820,
        min_size=(880, 620),
        background_color="#0b0e14",
    )
    webview.start()


if __name__ == "__main__":
    main()
