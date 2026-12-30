# PromptSpeak

**Try it live in your browser (no install needed):** https://dustinmac123-ux.github.io/promptspeak/

Turn rambling spoken thoughts, quick voice memos, or messy keyboard notes into clean, structured, ready-to-paste AI prompts—starts in **Smart Instant Free Mode (0ms wait, zero API key needed, works on every device)**, with 1-step upgrades to free-tier APIs (**Google Gemini**, **Groq**, **OpenRouter**, **Ollama**) plus one-click **Copy & Open** utilities for **Freebuff** and other free AI services.

Built for **Linux (including Steam Deck / SteamOS)**, **Windows**, and **macOS**, with **zero external Python dependencies required on Linux**. Run it either as a **native desktop window** or as a **local browser web app**.

---

## Features

- **Voice + Keyboard Input**: Press **F9** (or **Ctrl+Space**) to talk naturally with a live audio level meter, or type/edit directly in the left pane and press **Ctrl+Enter**.
- **Quick Notes Mode + Interactive Checklists**: Switch to **Quick Note** to turn rough notes or voice memos into organized Markdown sections, bullet lists, and clickable **`Checklist View`** to-do items—with one-click **Export `.md`** (single note or batch export all notes) for Obsidian, Notion, or Git.
- **Clarify First Mode**: Click **Clarify First** to answer 2–3 quick follow-up questions before PromptSpeak builds your final prompt.
- **Custom Reusable Templates**: Create, save, and share (`.json` export/import) your own prompt presets right inside the **Style** dropdown.
- **Search, Favorites & Installable PWA**: Live search and ⭐ pinning in **Notes** and **History**, plus an installable **Progressive Web App (PWA)** with offline Service Worker support on phones, laptops, and Steam Deck.
- **Multi-Provider Free Backends**:
  - **Smart Instant Free Mode (Default on Web — 0ms wait, No API Key Needed)**: Strips spoken filler words, honors self-corrections (*"wait no"*, *"actually"*), detects mentioned platforms/languages, and formats clean structured prompts instantly on any phone, Steam Deck, or desktop—paired with free browser voice dictation.
  - **Google Gemini (Free Tier)** — `gemini-3.5-flash-lite` with live model auto-detection (Voice + Text).
  - **Groq (Free Tier)** — Llama 3.3 70B + Whisper voice transcription.
  - **OpenRouter (Free `:free` Models)** — Llama, DeepSeek R1, Gemma.
  - **Ollama / Local OpenAI-Compatible** — 100% local offline AI (`http://127.0.0.1:11434/v1`).
  - **Experimental In-Browser Local LLM** — optional background Web Worker (`Transformers.js` WebGPU / CPU WASM) in Settings for desktop GPUs.
- **Freebuff & Free AI Quick-Launch Utility**: Target **Freebuff (Free Coding Agent)** directly in the Target AI dropdown, and use the **Copy & Open** bar to copy your finished prompt and jump straight into **Freebuff**, **Gemini**, **ChatGPT**, **Claude**, **DeepSeek**, or **Perplexity** in one click.
- **Auto-Copy & Prompt History**: Automatically copies finished prompts to your clipboard (`Ctrl+Shift+C`) and saves your last 50 prompts locally.
- **Two UI Modes**:
  - **Native Desktop Window** (`python3 run.py`) — dark-mode Tkinter app.
  - **Local Web UI** (`python3 run.py --web`) — browser interface at `http://127.0.0.1:8765`.
- **Private & Bring-Your-Own-Key**: Your Gemini API key, notes, and prompt history stay strictly on your own machine.

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/dustinmac123-ux/promptspeak.git
cd promptspeak
```

### 2. Run on Linux / Steam Deck (Desktop Mode)
No `pip install` needed—Python 3 (`tkinter`) and PipeWire/PulseAudio (`parecord`) or ALSA (`arecord`) work out of the box:

```bash
# Native desktop window
./promptspeak.sh

# Or local browser Web UI (http://127.0.0.1:8765)
python3 run.py --web
```

Want a SteamOS / Linux application menu shortcut? Run:
```bash
./install-desktop.sh
```

### 3. Run on Windows / macOS
Install the optional `sounddevice` package for desktop microphone capture (or use `--web` to record directly through your browser):

```bash
pip install sounddevice
python3 run.py
```

### 4. Add your free Gemini API Key
1. Get a free API key at [Google AI Studio](https://aistudio.google.com/).
2. Open **Settings** in PromptSpeak, paste your key, and click **Test Key**.
3. *(Optional)* Add personal context in Settings (for example, `"I use Linux on a Steam Deck and prefer Python"`) so every generated prompt automatically respects your setup.

> You can also provide your key via the `GEMINI_API_KEY` environment variable.

---

## Keyboard Shortcuts

| Shortcut | Action |
| --- | --- |
| `F9` or `Ctrl+Space` | Start / Stop voice recording |
| `Ctrl+Enter` | Generate / refine AI prompt from typed text |
| `Ctrl+S` | Save typed/transcribed text as a local note (works offline) |
| `Ctrl+Shift+C` | Copy optimized prompt to clipboard |
| `Ctrl+L` | Focus the keyboard input box |

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## Data Storage

Settings (`config.json`), prompt history (`history.json`), and local notes (`notes.json`) are stored locally with user-only file permissions (`0600` on Linux/macOS) in:
- **Linux**: `~/.config/promptspeak/`
- **macOS**: `~/Library/Application Support/promptspeak/`
- **Windows**: `%APPDATA%\promptspeak\`
- **Portable fallback**: `.data/` inside the project folder (or set `PROMPTSPEAK_DATA_DIR`)
- **Public Web App**: Your browser's `sessionStorage` (API key by default) and `localStorage` (notes, history, and optional remembered key).

---

## Security & Privacy

- **Zero intermediary server**: Whether you use the Desktop App or the [live web app](https://dustinmac123-ux.github.io/promptspeak/), requests go directly from your device to Google's Gemini API (`generativelanguage.googleapis.com`) over HTTPS.
- **Hardened web & local server**: Enforces Content Security Policy (CSP), `no-referrer`, safe DOM rendering (no unsafe inline event handlers), input/model/device validation, and (in `--web` mode) `Host` + `Origin` + per-session CSRF token protection.
- See [SECURITY.md](SECURITY.md) for full details.

---

## Disclaimer

- **Provided "As-Is"**: PromptSpeak is open-source software licensed under the MIT License and provided without warranty of any kind. Use it at your own risk.
- **Bring Your Own API Key & Billing**: You are responsible for your own Google Gemini API key, rate limits, and any usage charges on your Google account. Keep your key private and avoid saving it persistently on shared or public devices.
- **Third-Party AI Processing**: Audio recordings and text you submit to generate prompts are sent directly to Google's Gemini API and are governed by Google's Terms of Service and Privacy Policy. **Do not record or paste passwords, secrets, private keys, or sensitive personal/confidential data.**
- **Review AI Outputs**: Generated prompts and transcripts are produced by an AI model and may occasionally omit or alter nuances—always review them before pasting into critical workflows.

## License

MIT — see [LICENSE](LICENSE).
