"""Cross-platform configuration and prompt history storage for PromptSpeak."""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


PROVIDERS = {
    "gemini": {
        "label": "Google Gemini (Free Tier — Voice + Text)",
        "default_model": "gemini-3.5-flash-lite",
        "models": [
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.0-flash",
        ],
        "key_url": "https://aistudio.google.com/",
        "requires_key": True,
        "supports_audio": True,
    },
    "groq": {
        "label": "Groq (Free Tier — Llama + Whisper Voice)",
        "default_model": "llama-3.3-70b-versatile",
        "models": [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "qwen/qwen3-32b",
        ],
        "base_url": "https://api.groq.com/openai/v1",
        "key_url": "https://console.groq.com/keys",
        "requires_key": True,
        "supports_audio": True,
    },
    "openrouter": {
        "label": "OpenRouter (Free Models — Text)",
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "models": [
            "meta-llama/llama-3.3-70b-instruct:free",
            "deepseek/deepseek-r1:free",
            "google/gemma-3-27b-it:free",
        ],
        "base_url": "https://openrouter.ai/api/v1",
        "key_url": "https://openrouter.ai/keys",
        "requires_key": True,
        "supports_audio": False,
    },
    "ollama": {
        "label": "Ollama / Local OpenAI-Compatible (100% Free Local)",
        "default_model": "llama3.2",
        "models": [
            "llama3.2",
            "qwen2.5:7b",
            "mistral",
            "deepseek-r1:8b",
        ],
        "base_url": "http://127.0.0.1:11434/v1",
        "key_url": "https://ollama.com/",
        "requires_key": False,
        "supports_audio": False,
    },
    "offline": {
        "label": "Built-in Free Formatter (No API Key Needed)",
        "default_model": "builtin-offline",
        "models": ["builtin-offline"],
        "key_url": "",
        "requires_key": False,
        "supports_audio": False,
    },
}

AVAILABLE_MODELS = PROVIDERS["gemini"]["models"]

FREE_SERVICES = [
    ("Freebuff", "https://freebuff.com/"),
    ("Gemini", "https://gemini.google.com/"),
    ("ChatGPT", "https://chatgpt.com/"),
    ("Claude", "https://claude.ai/"),
    ("DeepSeek", "https://chat.deepseek.com/"),
    ("Perplexity", "https://www.perplexity.ai/"),
]

PRESETS = {
    "General": (
        "Turn the user's spoken request into a clear, direct, well-structured prompt "
        "with an explicit goal, relevant context, constraints, and desired output format."
    ),
    "Coding / App": (
        "Turn the user's spoken idea into a crisp software engineering prompt. "
        "Include the goal, target platform/stack if mentioned, key features, edge cases, "
        "and expected deliverables so a coding AI can start building immediately."
    ),
    "Debugging": (
        "Turn the user's spoken issue into a clear troubleshooting prompt. "
        "Organize what they are trying to do, what is going wrong, environment details, "
        "and ask for root-cause diagnosis plus concrete fix steps."
    ),
    "Brainstorm / Creative": (
        "Turn the user's spoken thoughts into an inspiring, structured brainstorming prompt "
        "that preserves their vibe and creative intent while asking for diverse, concrete ideas."
    ),
    "Step-by-Step Plan": (
        "Turn the user's spoken goal into a planning prompt asking for a phased, "
        "actionable step-by-step plan with milestones, tradeoffs, and first steps."
    ),
    "Ultra-Concise": (
        "Distill the user's spoken thoughts into the shortest, sharpest single-paragraph "
        "prompt possible without losing any important detail or constraint."
    ),
}

TARGET_AIS = [
    "Any AI Assistant",
    "Freebuff (Free Coding Agent)",
    "Coding Agent (Antigravity / Cursor / Claude)",
    "ChatGPT / Gemini Chat",
    "Image / Video Generator",
]


def get_config_dir() -> Path:
    """Return a writable config directory, falling back to a local .data folder."""
    candidates: list[Path] = []
    if os.environ.get("PROMPTSPEAK_DATA_DIR"):
        candidates.append(Path(os.environ["PROMPTSPEAK_DATA_DIR"]))

    system = platform.system()
    if system == "Windows":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif system == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    candidates.append(base / "promptspeak")
    candidates.append(Path(__file__).resolve().parent.parent / ".data")

    for cfg_dir in candidates:
        try:
            cfg_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(cfg_dir, 0o700)
            except OSError:
                pass
            probe = cfg_dir / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return cfg_dir
        except OSError:
            continue

    raise RuntimeError("Could not find a writable directory for PromptSpeak settings.")


@dataclass
class AppConfig:
    provider: str = "gemini"
    api_key: str = ""
    model: str = "gemini-3.5-flash-lite"
    custom_base_url: str = ""
    preset: str = "General"
    target_ai: str = "Any AI Assistant"
    auto_copy: bool = True
    input_device: str = "default"
    custom_instructions: str = ""

    @classmethod
    def load(cls) -> "AppConfig":
        path = get_config_dir() / "config.json"
        data: dict[str, Any] = {}
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                data = {}
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        cfg = cls(**filtered)
        if cfg.provider not in PROVIDERS:
            cfg.provider = "gemini"
        if not cfg.api_key:
            env_map = {
                "gemini": "GEMINI_API_KEY",
                "groq": "GROQ_API_KEY",
                "openrouter": "OPENROUTER_API_KEY",
            }
            env_var = env_map.get(cfg.provider)
            if env_var:
                cfg.api_key = os.environ.get(env_var, "").strip()
        if cfg.preset not in PRESETS:
            cfg.preset = "General"
        if cfg.target_ai not in TARGET_AIS:
            cfg.target_ai = "Any AI Assistant"
        return cfg

    def save(self) -> None:
        path = get_config_dir() / "config.json"
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


@dataclass
class HistoryEntry:
    timestamp: str
    title: str
    preset: str
    target_ai: str
    transcript: str
    prompt: str
    assumptions: list[str] = field(default_factory=list)


class HistoryStore:
    """Stores recent prompt generations locally as JSON."""

    MAX_ITEMS = 50

    def __init__(self) -> None:
        self.path = get_config_dir() / "history.json"

    def load(self) -> list[HistoryEntry]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [HistoryEntry(**item) for item in raw if isinstance(item, dict)]
        except (json.JSONDecodeError, OSError, TypeError):
            return []

    def add(
        self,
        title: str,
        preset: str,
        target_ai: str,
        transcript: str,
        prompt: str,
        assumptions: list[str] | None = None,
    ) -> HistoryEntry:
        entry = HistoryEntry(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"),
            title=title or "Untitled Prompt",
            preset=preset,
            target_ai=target_ai,
            transcript=transcript,
            prompt=prompt,
            assumptions=assumptions or [],
        )
        entries = self.load()
        entries.insert(0, entry)
        entries = entries[: self.MAX_ITEMS]
        self.save(entries)
        return entry

    def save(self, entries: list[HistoryEntry]) -> None:
        data = [asdict(e) for e in entries]
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def clear(self) -> None:
        self.save([])


@dataclass
class NoteEntry:
    id: str
    timestamp: str
    title: str
    content: str


class NotesStore:
    """Stores simple local notes as JSON (works offline, no API key required)."""

    def __init__(self) -> None:
        self.path = get_config_dir() / "notes.json"

    def load(self) -> list[NoteEntry]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [NoteEntry(**item) for item in raw if isinstance(item, dict)]
        except (json.JSONDecodeError, OSError, TypeError):
            return []

    def save_all(self, entries: list[NoteEntry]) -> None:
        data = [asdict(e) for e in entries]
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def add(self, title: str, content: str) -> NoteEntry:
        now = datetime.now()
        clean_title = title.strip()
        if not clean_title:
            first_line = content.strip().splitlines()[0] if content.strip() else "Quick Note"
            clean_title = first_line[:48].strip() or "Quick Note"
        entry = NoteEntry(
            id=now.strftime("%Y%m%d%H%M%S%f"),
            timestamp=now.strftime("%Y-%m-%d %H:%M"),
            title=clean_title,
            content=content.strip(),
        )
        entries = self.load()
        entries.insert(0, entry)
        self.save_all(entries)
        return entry

    def update(self, note_id: str, title: str, content: str) -> None:
        entries = self.load()
        for entry in entries:
            if entry.id == note_id:
                entry.title = title.strip() or entry.title
                entry.content = content.strip()
                entry.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
                break
        self.save_all(entries)

    def delete(self, note_id: str) -> None:
        entries = [e for e in self.load() if e.id != note_id]
        self.save_all(entries)

