# HumanizePro

Native Windows desktop app that rewrites machine-drafted text into natural,
human-sounding writing. Paste text (or upload `.txt` / `.md` / `.docx`), pick
an intensity, hit **Humanize**, copy or save the result.

> Scope note: this is a **writing-quality tool**. It deliberately does not
> include AI-detector scoring or any detector-evasion loop.

## Free by default (OpenRouter)

The default provider is **OpenRouter** on its free tier, so a free key from
[openrouter.ai](https://openrouter.ai) is enough to run the app. The default
model is `nvidia/nemotron-3.5-lightning:free`; set `model` to `auto` and the
app will pick a free model for you.

Free ids share an upstream quota pool, so any one of them can go quiet for a
while. The engine is built for that:

1. **Reasoning is switched off** (`reasoning: {"enabled": false}`). Rewriting
   is not a thinking task -- thinking tokens used to eat the output budget
   (empty answers), leak into the text, and turn a 1-2 second job into a
   2-3 minute one. Models where reasoning is mandatory are retried without the
   flag instead of failing.
2. **Retry, then fail over.** Rate limits and provider overloads are retried;
   a model that is gone, empty, truncated, or writing its thoughts into the
   answer is skipped and the next candidate is tried.
3. **The free pool is discovered live** from the provider's model list and
   cached for six hours, so the fallback chain repairs itself as models come
   and go instead of pointing at ids that stopped existing.
4. **The winner is remembered.** Once a model has answered, the remaining
   passes and chunks reuse it, and the result tells you which model actually
   ran the rewrite.

A deliberately chosen *paid* model is never silently swapped for a free one --
the chain only opens up for free models (or `auto`).

### The free allowance, and why it matters

A free OpenRouter key gets **50 model requests per day** (`10` credits raises
it to 1000). Every pass is one request, so:

| Mode | Requests per run |
|---|---|
| Subtle | 1 |
| Balanced | 2 |
| Aggressive | 3 |

That is roughly 50 Subtle runs, or 16 Aggressive runs, per day. The app now:

- reads the provider's rate-limit headers and shows **what is left today** in
  the output line, next to the result
- reports how many requests a run actually cost
- **fails in under a second** with an actionable message once the daily
  allowance is spent, instead of grinding through the model list for a minute
- caps a single call at 4 candidate models, so a bad moment cannot eat the
  whole day's allowance
- never sleeps-and-retries a rate limit; it moves straight to the next model

If you hit the ceiling, the choices are: wait for the daily reset, add 10
credits on OpenRouter, switch to your own key for OpenAI/Anthropic/etc., or run
a local model through Ollama or LM Studio (free and offline).

## Works with all AI providers

17 providers built in; OpenRouter is the default, the rest are optional:

| Provider | Key env var | Notes |
|---|---|---|
| OpenRouter | `OPENROUTER_API_KEY` | default; free models + 400 more behind one key |
| OpenAI | `OPENAI_API_KEY` | default: `gpt-4o-mini` |
| Anthropic | `ANTHROPIC_API_KEY` | default: `claude-3-5-haiku-latest` |
| Google Gemini | `GOOGLE_API_KEY` | native API, default: `gemini-2.0-flash` |
| Groq | `GROQ_API_KEY` | very fast open models |
| DeepSeek | `DEEPSEEK_API_KEY` | |
| Mistral | `MISTRAL_API_KEY` | |
| Together AI | `TOGETHER_API_KEY` | open models |
| xAI (Grok) | `XAI_API_KEY` | |
| Perplexity | `PERPLEXITY_API_KEY` | Sonar models |
| Fireworks AI | `FIREWORKS_API_KEY` | fast open models |
| Cerebras | `CEREBRAS_API_KEY` | wafer-scale fast inference |
| HuggingFace | `HF_TOKEN` | Inference providers router |
| Azure OpenAI | `AZURE_OPENAI_API_KEY` | set resource endpoint as Base URL; model = deployment name |
| Ollama (local) | none | free, offline, `http://localhost:11434/v1` |
| LM Studio (local) | none | free, offline, `http://localhost:1234/v1` |
| Custom | optional | any OpenAI-compatible endpoint (set Base URL) |

In Settings, **Test connection** verifies your config (and warns you if the
selected model is no longer in the provider's list), and **Load models** pulls
the live model list so you pick from a dropdown instead of typing ids. Model
and Base URL are remembered *per provider*, so switching from OpenRouter to
OpenAI no longer leaves you asking OpenAI for an OpenRouter model id.

## How the engine works

Each intensity maps to a number of full LLM passes over your text:

| Mode       | Passes | What happens |
|------------|--------|--------------|
| Subtle     | 1      | Light edit: strip AI cadence and cliches, small rhythm fixes, keeps your voice |
| Balanced   | 2      | Real second-draft restructuring plus a line-edit pass |
| Aggressive | 3      | Full re-authoring, line edit, final voice pass |

The prompts live in `prompt.py` and enforce meaning preservation, a banned-phrase
list, burstiness (mixed sentence lengths), structural rewriting, and human
texture -- with no detector-targeting language.

Two things the pipeline does beyond the passes:

- **Chunking.** Long text is split on paragraph boundaries at ~6,000 characters.
  A single paragraph longer than one chunk (a wall of text with no blank lines)
  is hard-split on sentence and word boundaries -- previously it went to the
  model in one call and came back cut off at the token limit, silently losing
  the end of the document.
- **Request budget.** A corrective "restore the length" pass used to run when
  a result came back short. It was removed: free models ignored the word target
  most of the time (measured 24-41% short either way), and on a 50-requests-
  per-day plan a request that usually does nothing is a bad trade. Length is
  reported in the output stats instead, so you can see it and re-run if it
  matters.

**No API key configured?** The app still runs a local rule-based cleanup
(cliche stripping, cadence fixes) and clearly labels the output as such.

## Tests

```bat
python run_tests.py
```

35 checks. Compile and import, chunking (including the wall-of-text split),
local fallback, settings round-trip and per-provider memory, provider
resolution, the full pipeline against mock servers, HTTP error classification,
retry and failover behaviour (dead model, auth errors that must not be
swallowed, truncation, empty answers, reasoning leaks, errors wrapped inside a
200 response), request budgeting (one request per pass), quota handling (the
daily free limit fails on the first request instead of sweeping 15 models, a
busy model is skipped without sleeping, a known-spent allowance makes no
request at all, and the rate-limit headers are remembered), history, file IO,
and the Win32 clipboard round-trip.

## Architecture

```
new-project/
├── main.py                  # pywebview window + API exposed to the UI
├── engine.py                # multi-pass LLM pipeline, retries + free-model failover
├── prompt.py                # the system prompts (one per mode + polish passes)
├── clipboard_win.py         # 64-bit-safe Win32 clipboard helpers
├── ui/
│   ├── index.html           # interface
│   ├── styles.css           # dark/light theming via CSS variables
│   └── app.js               # frontend logic (calls Python through pywebview)
├── Start HumanizePro.bat    # double-click launcher
├── requirements.txt
├── settings.json            # created by Settings (keys stay local)
├── free_models_cache.json   # cached free-model list (6 h)
└── history.json             # created at runtime (local, capped)
```

**Why Python + pywebview instead of Electron or a web app?** pywebview gives a
real native window using the OS's own WebView2 runtime, the Python process is
the secure backend (API keys never touch the UI layer), and it launches
instantly from a `.bat` file with zero build step.

## Setup

```bat
cd C:\Users\alvin\new-project
pip install -r requirements.txt
copy settings.example.json settings.json
:: edit settings.json -> paste your API key
```

Supported providers when editing by hand: `openrouter` (default), `openai`,
`anthropic`, `google`, `groq`, `deepseek`, `mistral`, `together`, `xai`,
`perplexity`, `fireworks`, `cerebras`, `huggingface`, `azure`, `ollama`,
`lmstudio`, `custom`. Leaving `model` blank uses the provider's default.

## Run

Double-click **Start HumanizePro.bat** (or run `pythonw main.py`).

## Features

- Paste or upload `.txt` / `.md` / `.docx`
- Subtle / Balanced / Aggressive intensity
- **Live progress bar** -- pass/chunk progress while the engine works
- **Diff view** -- word-level red/green comparison of input vs output
- **Output stats** -- word count, sentence count, average sentence length, and a
  *burstiness* score (sentence-length variation; higher = more human rhythm)
- Per-run options: creativity (temperature), output length, custom instructions
- Settings (persisted): default mode, default temperature/length, auto-copy,
  editor font size, history limit
- Copy to clipboard, save as `.txt`, or send the output back through the engine
- Local history (click to restore) -- toggle with **Ctrl+H**
- Run again instantly with **Ctrl+Enter**
- Dark / light theme toggle, remembered between runs
- API keys stay in Python-land; the UI never sees them

## Known limits

- Free models on OpenRouter share a public quota pool, so a given model can
  refuse requests at any time. The app handles it, but the *model* that runs
  your text may differ from the one you picked.
- Free models rotate. The pool cache keeps the app current; the curated list at
  the top of `engine.py` is only a head start.
- Free models vary in quality. If a rewrite comes back weak, try Aggressive, or
  point the app at a stronger paid model -- it works exactly the same way.
- The test suite uses local mock servers, so it proves the plumbing, not the
  writing. Quality has to be judged by eye.

## Future ideas (v2)

- Side-by-side diff instead of a toggle
- Streaming output so text appears as it is generated
- Custom "voice profiles" (e.g. "my blog voice") saved per user
- Multi-language UI and prompts
- Installer via `pyinstaller --onefile --noconsole` for a single `.exe`
