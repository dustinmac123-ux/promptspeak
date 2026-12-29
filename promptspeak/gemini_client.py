"""Zero-dependency Gemini REST API client for voice-to-prompt conversion."""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from .config import PRESETS


API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


@dataclass
class PromptResult:
    title: str
    transcript: str
    prompt: str
    assumptions: list[str]


class GeminiError(RuntimeError):
    """User-friendly Gemini API error."""


def _build_system_instruction(preset: str, target_ai: str, custom_instructions: str) -> str:
    preset_guide = PRESETS.get(preset, PRESETS["General"])
    extra = (
        f"\nAdditional user preferences to always respect:\n{custom_instructions.strip()}\n"
        if custom_instructions.strip()
        else ""
    )
    return f"""You are PromptSpeak, an expert prompt engineer who listens to a user's natural, unfiltered spoken thoughts and rewrites them into the clearest, most effective prompt for an AI assistant.

Your job:
1. Understand what the user truly means—even if they ramble, pause, backtrack, or self-correct. Always honor their latest self-corrections.
2. Produce a clean, ready-to-paste prompt written in the user's voice (first-person "I" / direct imperative) that another AI can execute accurately without needing to guess or read between the lines.
3. Never invent fake requirements the user didn't imply. If something important is ambiguous, either keep it open concisely or list it briefly in `assumptions`.
4. Do NOT wrap the final prompt in extra meta-commentary like "Here is your prompt:". The `prompt` field must be 100% ready to paste directly into an AI chat.

Selected Style Preset ({preset}):
{preset_guide}

Target AI Context:
{target_ai}
{extra}
Return ONLY valid JSON matching this exact schema:
{{
  "title": "Short 3-6 word summary title",
  "transcript": "Faithful transcription of what the user said (or the cleaned input text)",
  "prompt": "The polished, well-structured AI prompt ready to copy and paste",
  "assumptions": ["Optional short note on any assumption or detail the user might want to tweak (0 to 3 items)"]
}}
"""


def _post_gemini(api_key: str, model: str, payload: dict) -> dict:
    if not api_key or not api_key.strip():
        raise GeminiError(
            "No Gemini API key configured. Open Settings and paste your free Gemini API key from aistudio.google.com."
        )

    safe_model = urllib.parse.quote(model.strip(), safe="")
    url = f"{API_BASE}/{safe_model}:generateContent"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key.strip(),
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", errors="replace")
        detail = raw_err
        try:
            err_json = json.loads(raw_err)
            detail = err_json.get("error", {}).get("message", raw_err)
        except json.JSONDecodeError:
            pass
        if exc.code in (400, 401, 403):
            raise GeminiError(f"API authentication/request error ({exc.code}): {detail}") from exc
        if exc.code == 429:
            raise GeminiError(
                "Gemini rate limit or quota reached (429). Wait a moment or check your API quota."
            ) from exc
        raise GeminiError(f"Gemini API error ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise GeminiError(
            f"Could not reach Gemini API (check your internet connection): {exc.reason}"
        ) from exc


def _parse_response(data: dict) -> PromptResult:
    candidates = data.get("candidates") or []
    if not candidates:
        raise GeminiError("Gemini returned no candidates. Try speaking a bit more clearly.")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise GeminiError("Gemini returned an empty response.")

    # Strip accidental markdown code fences if present
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return PromptResult(
            title="Generated Prompt",
            transcript="",
            prompt=text,
            assumptions=[],
        )

    assumptions = parsed.get("assumptions") or []
    if not isinstance(assumptions, list):
        assumptions = [str(assumptions)]

    return PromptResult(
        title=str(parsed.get("title", "Generated Prompt")).strip(),
        transcript=str(parsed.get("transcript", "")).strip(),
        prompt=str(parsed.get("prompt", "")).strip(),
        assumptions=[str(a).strip() for a in assumptions if str(a).strip()],
    )


def audio_to_prompt(
    api_key: str,
    model: str,
    wav_bytes: bytes,
    preset: str,
    target_ai: str,
    custom_instructions: str = "",
    mime_type: str = "audio/wav",
) -> PromptResult:
    """Send recorded audio directly to Gemini and get transcript + optimized prompt."""
    audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
    payload = {
        "systemInstruction": {
            "parts": [{"text": _build_system_instruction(preset, target_ai, custom_instructions)}]
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "inlineData": {
                            "mimeType": mime_type,
                            "data": audio_b64,
                        }
                    },
                    {
                        "text": (
                            "Listen to my spoken request in this audio clip, transcribe it accurately, "
                            "and rewrite it into the best possible AI prompt according to the instructions."
                        )
                    },
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.4,
            "responseMimeType": "application/json",
        },
    }
    data = _post_gemini(api_key, model, payload)
    return _parse_response(data)


def audio_to_note(
    api_key: str,
    model: str,
    wav_bytes: bytes,
    mime_type: str = "audio/wav",
) -> PromptResult:
    """Transcribe voice into a clean, well-organized personal note."""
    audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
    system_prompt = """You are PromptSpeak in Quick Note mode.
Listen to the user's spoken note, transcribe it faithfully, and format a clean, easy-to-read note (using short bullet points only when helpful) without adding invented information.

Return ONLY valid JSON:
{
  "title": "Short 3-6 word note title",
  "transcript": "Faithful transcription of what the user said",
  "prompt": "The clean, formatted note text",
  "assumptions": []
}
"""
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": mime_type, "data": audio_b64}},
                    {"text": "Transcribe and organize this voice memo into a clean note."},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    data = _post_gemini(api_key, model, payload)
    return _parse_response(data)


def text_to_prompt(
    api_key: str,
    model: str,
    raw_text: str,
    preset: str,
    target_ai: str,
    custom_instructions: str = "",
) -> PromptResult:
    """Rewrite typed or edited rough thoughts into an optimized AI prompt."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise GeminiError("Type or record something first.")

    payload = {
        "systemInstruction": {
            "parts": [{"text": _build_system_instruction(preset, target_ai, custom_instructions)}]
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Rewrite my rough notes below into the best possible AI prompt "
                            "according to the instructions:\n\n" + cleaned
                        )
                    }
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.4,
            "responseMimeType": "application/json",
        },
    }
    data = _post_gemini(api_key, model, payload)
    result = _parse_response(data)
    if not result.transcript:
        result.transcript = cleaned
    return result


def test_api_key(api_key: str, model: str) -> str:
    """Verify that the API key works with the selected Gemini model."""
    payload = {
        "contents": [{"role": "user", "parts": [{"text": "Reply with OK only."}]}],
        "generationConfig": {"maxOutputTokens": 8},
    }
    _post_gemini(api_key, model, payload)
    return f"Connected successfully to {model}!"
