"""Multi-provider free AI routing for PromptSpeak (Gemini, Groq, OpenRouter, Ollama, Offline)."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
import uuid

from .config import PROVIDERS
from .gemini_client import (
    GeminiError,
    PromptResult,
    _build_note_system_instruction,
    _build_system_instruction,
    audio_to_note as gemini_audio_to_note,
    audio_to_prompt as gemini_audio_to_prompt,
    test_api_key as gemini_test_api_key,
    text_to_note as gemini_text_to_note,
    text_to_prompt as gemini_text_to_prompt,
)

_SAFE_OAI_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def validate_base_url(url: str) -> str:
    """Validate OpenAI-compatible base URL (HTTPS or localhost only to prevent SSRF)."""
    cleaned = (url or "").strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme == "https" and parsed.netloc:
        return cleaned
    if parsed.scheme == "http" and (parsed.hostname or "").lower() in _ALLOWED_LOCAL_HOSTS:
        return cleaned
    raise GeminiError("Custom base URL must use https:// or http://localhost / http://127.0.0.1.")


def _resolve_base_url(provider: str, custom_base_url: str) -> str:
    if custom_base_url and custom_base_url.strip():
        return validate_base_url(custom_base_url)
    default_url = str(PROVIDERS.get(provider, {}).get("base_url", ""))
    return validate_base_url(default_url)


def _clean_text_json(raw_text: str, fallback_transcript: str) -> PromptResult:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        assumptions = parsed.get("assumptions") or []
        if not isinstance(assumptions, list):
            assumptions = [str(assumptions)]
        return PromptResult(
            title=str(parsed.get("title", "Generated Prompt")).strip(),
            transcript=str(parsed.get("transcript", fallback_transcript)).strip(),
            prompt=str(parsed.get("prompt", "")).strip(),
            assumptions=[str(a).strip() for a in assumptions if str(a).strip()],
        )
    except json.JSONDecodeError:
        return PromptResult(
            title="Generated Prompt",
            transcript=fallback_transcript,
            prompt=text,
            assumptions=[],
        )


def _openai_chat_request(
    provider: str,
    api_key: str,
    model: str,
    base_url: str,
    system_prompt: str,
    user_prompt: str,
) -> dict:
    cleaned_model = (model or "").strip()
    if not _SAFE_OAI_MODEL_RE.match(cleaned_model):
        raise GeminiError("Invalid model name.")

    requires_key = bool(PROVIDERS.get(provider, {}).get("requires_key", True))
    cleaned_key = (api_key or "").strip()
    if requires_key and not cleaned_key:
        key_url = PROVIDERS.get(provider, {}).get("key_url", "")
        raise GeminiError(f"No API key set for {provider}. Open Settings to add a free key ({key_url}).")
    if any(ch in cleaned_key for ch in ("\r", "\n", "\x00")):
        raise GeminiError("Invalid characters in API key.")

    headers = {
        "Content-Type": "application/json",
        "User-Agent": "PromptSpeak/0.2",
    }
    if cleaned_key:
        headers["Authorization"] = f"Bearer {cleaned_key}"
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://dustinmac123-ux.github.io/promptspeak/"
        headers["X-Title"] = "PromptSpeak"

    payload = {
        "model": cleaned_model,
        "temperature": 0.4,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", errors="replace")
        detail = raw_err
        try:
            detail = json.loads(raw_err).get("error", {}).get("message", raw_err)
        except json.JSONDecodeError:
            pass
        if exc.code == 429:
            raise GeminiError(f"{provider} free-tier rate limit reached (429). Wait a moment and retry.") from exc
        raise GeminiError(f"{provider} API error ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise GeminiError(f"Could not reach {provider} ({base_url}): {exc.reason}") from exc


def _groq_transcribe(api_key: str, audio_bytes: bytes, mime_type: str, base_url: str) -> str:
    """Transcribe audio via Groq's free Whisper endpoint using multipart/form-data."""
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        raise GeminiError("No Groq API key configured. Open Settings to paste your free key from console.groq.com.")
    if any(ch in cleaned_key for ch in ("\r", "\n", "\x00")):
        raise GeminiError("Invalid characters in API key.")

    ext = "webm" if "webm" in mime_type else "wav"
    boundary = f"----PromptSpeak{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="model"\r\n\r\n'
        f"whisper-large-v3-turbo\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="audio.{ext}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8") + audio_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {cleaned_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "PromptSpeak/0.2",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return str(data.get("text", "")).strip()
    except urllib.error.HTTPError as exc:
        raise GeminiError(f"Groq Whisper transcription error ({exc.code}).") from exc
    except urllib.error.URLError as exc:
        raise GeminiError(f"Could not reach Groq Whisper: {exc.reason}") from exc


def offline_format_prompt(
    raw_text: str,
    preset: str,
    target_ai: str,
    custom_instructions: str = "",
) -> PromptResult:
    """Zero-key, 100% offline smart prompt structurer (<2ms, never freezes)."""
    cleaned = re.sub(r"\s+", " ", raw_text.strip())
    if not cleaned:
        raise GeminiError("Type your thoughts first.")

    # Strip common spoken fillers
    no_fillers = re.sub(r"\b(um+|uh+|er+|ah+|you know|like,)\b\s*", "", cleaned, flags=re.IGNORECASE)
    no_fillers = re.sub(r"\s+", " ", no_fillers).strip() or cleaned

    # Honor spoken self-corrections ("actually", "wait no", "scratch that", "I mean")
    corr = re.search(r"(?:wait no|scratch that|actually,?\s*make it|i mean)\s+(.+)$", no_fillers, flags=re.IGNORECASE)
    primary = corr.group(1).strip() if corr else no_fillers

    # Polish lead-in phrases
    polished = re.sub(
        r"^(?:so+|okay|alright|basically|well|i want to|i would like to|can you|could you|please)\s+",
        "",
        primary,
        flags=re.IGNORECASE,
    ).strip()
    polished = (polished[0].upper() + polished[1:]) if polished else cleaned

    # Split multi-sentence thoughts into Goal + bulleted details
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\s+(?:and also|also|plus)\s+", polished, flags=re.IGNORECASE) if p.strip()]
    goal = parts[0] if parts else polished
    details = [re.sub(r"^(?:also|and|plus)\s+", "", p, flags=re.IGNORECASE).strip() for p in parts[1:]]
    details = [d for d in details if d]

    # Auto-detect tech / platform context mentioned in speech
    tag_patterns = [
        (r"\bsteam\s*deck\b", "Steam Deck (SteamOS / Linux)"),
        (r"\blinux\b", "Linux"),
        (r"\bwindows\b", "Windows"),
        (r"\bmac(?:os)?\b", "macOS"),
        (r"\bpython\b", "Python"),
        (r"\bjavascript|js\b", "JavaScript"),
        (r"\btypescript|ts\b", "TypeScript"),
        (r"\breact\b", "React"),
        (r"\brust\b", "Rust"),
        (r"\bbash|shell\b", "Bash / Shell"),
        (r"\bhtml|css\b", "HTML / CSS"),
        (r"\bfreebuff\b", "Freebuff"),
        (r"\bgemini\b", "Gemini API"),
    ]
    detected_tags: list[str] = []
    for pat, label in tag_patterns:
        if re.search(pat, no_fillers, flags=re.IGNORECASE) and label not in detected_tags:
            detected_tags.append(label)

    words = [w for w in re.split(r"\s+", goal) if w]
    title = " ".join(words[:6]).rstrip(".,!?;:") or "Quick Prompt"
    detail_block = (
        "\n\n## Key Details & Requirements\n" + "\n".join(f"- {d[0].upper() + d[1:]}" for d in details)
        if details
        else ""
    )
    stack_line = f"\n- Detected Stack / Platform: {', '.join(detected_tags)}" if detected_tags else ""
    extra = f"\n- User Preferences: {custom_instructions.strip()}" if custom_instructions.strip() else ""

    if preset == "Ultra-Concise":
        suffix = f" ({', '.join(detected_tags)})" if detected_tags else ""
        pref = f" — {custom_instructions.strip()}" if custom_instructions.strip() else ""
        prompt = f"{polished}{suffix}{pref}"
    elif preset == "Coding / App":
        prompt = (
            f"## Goal\n{goal}{detail_block}\n\n"
            f"## Context\n- Target Assistant: {target_ai}{stack_line}{extra}\n\n"
            "## Deliverables\n"
            "- Outline a clean, minimal approach first.\n"
            "- Implement working, well-structured code with clear error handling.\n"
            "- Include quick steps or tests to verify it works."
        )
    elif preset == "Debugging":
        prompt = (
            f"## Problem Summary\n{goal}{detail_block}\n\n"
            f"## Environment{stack_line or f'\n- Target: {target_ai}'}{extra}\n\n"
            "## What I Need\n"
            "1. Identify the root cause.\n"
            "2. Provide concrete, step-by-step fix instructions.\n"
            "3. Explain how to verify the fix."
        )
    elif preset == "Step-by-Step Plan":
        prompt = (
            f"## Objective\n{goal}{detail_block}\n\n"
            f"## Context\n- Target AI: {target_ai}{stack_line}{extra}\n\n"
            "## Requested Output\n"
            "Break this into a clear, phased step-by-step plan with milestones, tradeoffs, and the exact first step to start now."
        )
    elif preset == "Brainstorm / Creative":
        prompt = (
            f"## Creative Prompt\n{goal}{detail_block}\n\n"
            f"## Context & Style{stack_line or f'\n- Target: {target_ai}'}{extra}\n\n"
            "## Output Format\n"
            "Give me 5 diverse, concrete ideas—ranging from practical to bold—with a short pitch for each."
        )
    else:
        prompt = (
            f"## Goal\n{goal}{detail_block}\n\n"
            f"## Context\n- Target AI: {target_ai}{stack_line}{extra}\n\n"
            "## Output Expectations\n"
            "Be clear, direct, and actionable. Call out any important assumptions briefly."
        )

    return PromptResult(
        title=title,
        transcript=raw_text.strip(),
        prompt=prompt,
        assumptions=["Formatted instantly with Smart Free Mode (0ms wait, no API key needed)."],
    )


def offline_format_note(raw_text: str, note_style: str = "Smart Auto") -> PromptResult:
    """Zero-key, instant organizer that turns rough thoughts into clean lists and checklists."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise GeminiError("Type or record a note first.")

    # Split by newlines, bullet markers, semicolons, sentence boundaries, or spoken list separators
    raw_items = re.split(
        r"[\r\n]+|;\s*|(?<=[.!?])\s+|\s+(?:and also|also|next|then|plus)\s+",
        cleaned,
        flags=re.IGNORECASE,
    )
    items: list[str] = []
    for item in raw_items:
        s = re.sub(r"^(?:[-*•]\s*|\d+[.)]\s*|um+\s+|uh+\s+|so+\s+|also\s+|and\s+)+", "", item.strip(), flags=re.IGNORECASE)
        s = s.strip()
        if s:
            items.append(s[0].upper() + s[1:])

    if not items:
        items = [cleaned]

    action_re = re.compile(
        r"\b(need to|todo|to-do|remember to|don't forget|buy|get|pick up|fix|call|email|send|finish|check|update|install|make sure)\b",
        flags=re.IGNORECASE,
    )

    title_words = re.split(r"\s+", items[0])
    title = " ".join(title_words[:6]).rstrip(".,!?;:") or "Organized Note"

    if note_style == "To-Do Checklist":
        body = f"# {title}\n\n## Checklist\n" + "\n".join(f"- [ ] {i}" for i in items)
    elif note_style == "Bullet List":
        body = f"# {title}\n\n## Notes\n" + "\n".join(f"- {i}" for i in items)
    else:
        tasks = [i for i in items if action_re.search(i)]
        notes = [i for i in items if i not in tasks]
        sections = [f"# {title}"]
        if tasks:
            sections.append("## Action Items\n" + "\n".join(f"- [ ] {t}" for t in tasks))
        if notes:
            sections.append("## Notes & Ideas\n" + "\n".join(f"- {n}" for n in notes))
        body = "\n\n".join(sections)

    return PromptResult(
        title=title,
        transcript=cleaned,
        prompt=body,
        assumptions=["Organized instantly into structured lists & checklists (saved to Notes)."],
    )


def generate_note_from_text(
    provider: str,
    api_key: str,
    model: str,
    raw_text: str,
    note_style: str = "Smart Auto",
    custom_base_url: str = "",
) -> PromptResult:
    if provider == "offline":
        return offline_format_note(raw_text, note_style)
    if provider == "gemini":
        return gemini_text_to_note(api_key, model, raw_text, note_style)

    cleaned = raw_text.strip()
    if not cleaned:
        raise GeminiError("Type or record a note first.")
    base_url = _resolve_base_url(provider, custom_base_url)
    data = _openai_chat_request(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        system_prompt=_build_note_system_instruction(note_style),
        user_prompt="Organize these rough notes into clean lists, sections, and checklists:\n\n" + cleaned,
    )
    content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content", "")
    if not content:
        raise GeminiError(f"{provider} returned an empty response.")
    return _clean_text_json(content, cleaned)


def generate_prompt_from_text(
    provider: str,
    api_key: str,
    model: str,
    raw_text: str,
    preset: str,
    target_ai: str,
    custom_instructions: str = "",
    custom_base_url: str = "",
) -> PromptResult:
    if provider == "offline":
        return offline_format_prompt(raw_text, preset, target_ai, custom_instructions)
    if provider == "gemini":
        return gemini_text_to_prompt(api_key, model, raw_text, preset, target_ai, custom_instructions)

    cleaned = raw_text.strip()
    if not cleaned:
        raise GeminiError("Type or record something first.")
    base_url = _resolve_base_url(provider, custom_base_url)
    sys_prompt = _build_system_instruction(preset, target_ai, custom_instructions)
    data = _openai_chat_request(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        system_prompt=sys_prompt,
        user_prompt="Rewrite my rough notes below into the best possible AI prompt according to the instructions:\n\n" + cleaned,
    )
    content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content", "")
    if not content:
        raise GeminiError(f"{provider} returned an empty response.")
    return _clean_text_json(content, cleaned)


def generate_prompt_from_audio(
    provider: str,
    api_key: str,
    model: str,
    audio_bytes: bytes,
    preset: str,
    target_ai: str,
    custom_instructions: str = "",
    custom_base_url: str = "",
    mime_type: str = "audio/wav",
    mode: str = "AI Prompt",
) -> PromptResult:
    if provider == "gemini":
        if mode == "Quick Note":
            return gemini_audio_to_note(api_key, model, audio_bytes, mime_type=mime_type)
        return gemini_audio_to_prompt(
            api_key, model, audio_bytes, preset, target_ai, custom_instructions, mime_type=mime_type
        )
    if provider == "groq":
        base_url = _resolve_base_url("groq", custom_base_url)
        transcript = _groq_transcribe(api_key, audio_bytes, mime_type, base_url)
        if not transcript:
            raise GeminiError("Could not transcribe speech. Try speaking a bit louder.")
        if mode == "Quick Note":
            words = transcript.split()
            return PromptResult(
                title=" ".join(words[:5]) or "Voice Note",
                transcript=transcript,
                prompt=transcript,
                assumptions=[],
            )
        return generate_prompt_from_text(
            provider="groq",
            api_key=api_key,
            model=model,
            raw_text=transcript,
            preset=preset,
            target_ai=target_ai,
            custom_instructions=custom_instructions,
            custom_base_url=custom_base_url,
        )

    raise GeminiError(
        f"Direct audio upload isn't supported by '{provider}'. Use Gemini or Groq for voice recording, or type/dictate text instead."
    )


def test_provider_connection(
    provider: str,
    api_key: str,
    model: str,
    custom_base_url: str = "",
) -> str:
    if provider == "offline":
        return "Built-in Free Offline Formatter is ready (no API key needed)!"
    if provider == "gemini":
        return gemini_test_api_key(api_key, model)
    base_url = _resolve_base_url(provider, custom_base_url)
    _openai_chat_request(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        system_prompt="Reply with OK only.",
        user_prompt="ping",
    )
    return f"Connected successfully to {provider} ({model})!"
