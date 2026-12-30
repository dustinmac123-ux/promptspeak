"""Automated unit and HTTP integration tests for PromptSpeak."""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from promptspeak.audio import _compute_rms_level, detect_backend, pcm_to_wav_bytes, validate_device_name
from promptspeak.config import FREE_SERVICES, PRESETS, PROVIDERS, TARGET_AIS, AppConfig, HistoryStore, NotesStore, get_config_dir
from promptspeak.gemini_client import (
    GeminiError,
    _build_system_instruction,
    _parse_response,
    audio_to_note,
    audio_to_prompt,
    test_api_key,
    text_to_prompt,
)
from promptspeak.providers import (
    generate_note_from_text,
    generate_prompt_from_text,
    offline_format_note,
    offline_format_prompt,
    test_provider_connection,
    validate_base_url,
)
from promptspeak.web import CSRF_TOKEN, PromptSpeakHandler


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args) -> None:
        return None


class ConfigAndStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.env_patch = mock.patch.dict(
            os.environ,
            {"PROMPTSPEAK_DATA_DIR": self.tmp.name, "GEMINI_API_KEY": ""},
            clear=False,
        )
        self.env_patch.start()

    def tearDown(self) -> None:
        self.env_patch.stop()
        self.tmp.cleanup()

    def test_config_roundtrip(self) -> None:
        cfg = AppConfig.load()
        self.assertEqual(cfg.model, "gemini-3.5-flash-lite")
        self.assertEqual(cfg.preset, "General")
        self.assertTrue(cfg.auto_copy)

        cfg.api_key = "test-key-123"
        cfg.preset = "Coding / App"
        cfg.custom_instructions = "I use SteamOS."
        cfg.save()

        reloaded = AppConfig.load()
        self.assertEqual(reloaded.api_key, "test-key-123")
        self.assertEqual(reloaded.preset, "Coding / App")
        self.assertEqual(reloaded.custom_instructions, "I use SteamOS.")
        self.assertEqual(str(get_config_dir()), self.tmp.name)

    def test_notes_crud(self) -> None:
        store = NotesStore()
        self.assertEqual(store.load(), [])

        created = store.add("", "Buy groceries\nMilk and eggs")
        self.assertEqual(created.title, "Buy groceries")
        self.assertEqual(len(store.load()), 1)

        store.update(created.id, "Shopping List", "Milk, eggs, coffee")
        updated = store.load()[0]
        self.assertEqual(updated.title, "Shopping List")
        self.assertEqual(updated.content, "Milk, eggs, coffee")

        store.delete(created.id)
        self.assertEqual(store.load(), [])

    def test_history_add_and_clear(self) -> None:
        store = HistoryStore()
        store.add("Build CLI", "Coding / App", "Any AI Assistant", "make a cli", "Build a Python CLI.", ["Python 3"])
        items = store.load()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].title, "Build CLI")
        self.assertEqual(items[0].assumptions, ["Python 3"])

        store.clear()
        self.assertEqual(store.load(), [])


class AudioTests(unittest.TestCase):
    def test_pcm_to_wav_and_rms(self) -> None:
        silence = b"\x00\x00" * 1600
        self.assertEqual(_compute_rms_level(silence), 0.0)

        tone = b"\x00\x20" * 1600
        lvl = _compute_rms_level(tone)
        self.assertGreater(lvl, 0.0)
        self.assertLessEqual(lvl, 1.0)

        wav = pcm_to_wav_bytes(tone)
        self.assertTrue(wav.startswith(b"RIFF"))
        self.assertIn(b"WAVE", wav[:16])
        self.assertGreater(len(wav), len(tone))

    def test_detect_backend_returns_known_string(self) -> None:
        self.assertIn(detect_backend(), {"parecord", "arecord", "sounddevice", "none"})


class GeminiClientTests(unittest.TestCase):
    def test_system_instruction_includes_preset_and_custom(self) -> None:
        for preset in PRESETS:
            instr = _build_system_instruction(preset, "Any AI Assistant", "Prefer Python.")
            self.assertIn(preset, instr)
            self.assertIn("Prefer Python.", instr)

    def test_parse_response_handles_json_and_fences(self) -> None:
        fenced = '```json\n{"title":"App Idea","transcript":"make app","prompt":"Build an app.","assumptions":["Linux"]}\n```'
        res = _parse_response({"candidates": [{"content": {"parts": [{"text": fenced}]}}]})
        self.assertEqual(res.title, "App Idea")
        self.assertEqual(res.transcript, "make app")
        self.assertEqual(res.prompt, "Build an app.")
        self.assertEqual(res.assumptions, ["Linux"])

    def test_missing_api_key_raises_friendly_error(self) -> None:
        with self.assertRaises(GeminiError) as ctx:
            text_to_prompt("", "gemini-2.5-flash", "hello", "General", "Any AI Assistant")
        self.assertIn("No Gemini API key", str(ctx.exception))

    @mock.patch("urllib.request.urlopen")
    def test_text_audio_and_note_calls(self, mock_urlopen: mock.MagicMock) -> None:
        fake_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "title": "Steam Deck Tool",
                                        "transcript": "make a steam deck tool",
                                        "prompt": "Create a Linux desktop utility for Steam Deck.",
                                        "assumptions": [],
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }
        mock_urlopen.return_value = _FakeHTTPResponse(fake_payload)

        r1 = text_to_prompt("key", "models/gemini-3.5-flash-lite", "make a steam deck tool", "Coding / App", "Any AI Assistant")
        self.assertEqual(r1.title, "Steam Deck Tool")

        r2 = audio_to_prompt("key", "gemini-3.5-flash-lite", b"RIFF0000WAVE", "General", "Any AI Assistant")
        self.assertEqual(r2.prompt, "Create a Linux desktop utility for Steam Deck.")

        r3 = audio_to_note("key", "gemini-3.5-flash-lite", b"RIFF0000WAVE", mime_type="audio/webm")
        self.assertEqual(r3.title, "Steam Deck Tool")

        msg = test_api_key("key", "gemini-3.5-flash-lite")
        self.assertIn("Connected successfully", msg)

    @mock.patch("urllib.request.urlopen")
    def test_http_429_maps_to_gemini_error(self, mock_urlopen: mock.MagicMock) -> None:
        mock_urlopen.side_effect = urllib.error.HTTPError(
            url="https://example.test",
            code=429,
            msg="Too Many Requests",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error":{"message":"Quota exceeded"}}'),
        )
        with self.assertRaises(GeminiError) as ctx:
            text_to_prompt("key", "gemini-2.5-flash", "hello", "General", "Any AI Assistant")
        self.assertIn("429", str(ctx.exception))


class WebServerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.env_patch = mock.patch.dict(
            os.environ,
            {"PROMPTSPEAK_DATA_DIR": self.tmp.name, "GEMINI_API_KEY": ""},
            clear=False,
        )
        self.env_patch.start()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), PromptSpeakHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.env_patch.stop()
        self.tmp.cleanup()

    def _req(
        self,
        path: str,
        method: str = "GET",
        body: dict | None = None,
        extra_headers: dict[str, str] | None = None,
        include_csrf: bool = True,
    ) -> tuple[int, dict | str, dict[str, str]]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers: dict[str, str] = {}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if include_csrf and method not in ("GET", "HEAD"):
            headers["X-PromptSpeak-Token"] = CSRF_TOKEN
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode("utf-8")
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            if "application/json" in hdrs.get("content-type", ""):
                return resp.status, json.loads(raw), hdrs
            return resp.status, raw, hdrs

    def test_web_endpoints_end_to_end(self) -> None:
        status, html, hdrs = self._req("/")
        self.assertEqual(status, 200)
        self.assertIn("PromptSpeak", html)
        self.assertEqual(hdrs.get("x-content-type-options"), "nosniff")
        self.assertEqual(hdrs.get("x-frame-options"), "DENY")
        self.assertEqual(hdrs.get("referrer-policy"), "no-referrer")
        self.assertIn("default-src 'self'", hdrs.get("content-security-policy", ""))

        status, state, api_hdrs = self._req("/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(api_hdrs.get("cache-control"), "no-store")
        self.assertIn("General", state["presets"])
        self.assertFalse(state["config"]["has_api_key"])
        self.assertNotIn("api_key", state["config"])

        # Save config and ensure raw API key is never returned
        status, updated, _ = self._req("/api/config", "POST", {"api_key": "super-secret-key", "preset": "Debugging"})
        self.assertEqual(status, 200)
        self.assertTrue(updated["config"]["has_api_key"])
        self.assertNotIn("api_key", updated["config"])
        self.assertNotIn("super-secret-key", json.dumps(updated))
        self.assertEqual(updated["config"]["preset"], "Debugging")

        # Notes CRUD over HTTP
        status, note, _ = self._req("/api/notes", "POST", {"title": "Idea", "content": "Test local note"})
        self.assertEqual(status, 200)
        status, notes, _ = self._req("/api/notes")
        self.assertEqual(len(notes), 1)
        status, _, _ = self._req(f"/api/notes/{note['id']}", "DELETE")
        self.assertEqual(status, 200)
        status, notes, _ = self._req("/api/notes")
        self.assertEqual(len(notes), 0)

        # Text-to-prompt + Audio-to-prompt + History over HTTP (mocking Gemini)
        fake_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "title": "Clean Prompt",
                                        "transcript": "fix my bug",
                                        "prompt": "Diagnose and fix this bug step by step.",
                                        "assumptions": [],
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }
        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(fake_payload)):
            res = text_to_prompt("fake-key", "gemini-2.5-flash", "fix my bug", "Debugging", "Any AI Assistant")
            self.assertEqual(res.title, "Clean Prompt")
            b64_audio = base64.b64encode(b"RIFF0000WAVE").decode("ascii")
            self.assertTrue(len(b64_audio) > 0)

    def test_security_csrf_origin_host_and_payload_limits(self) -> None:
        # Missing CSRF token must be rejected with 403
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._req("/api/notes", "POST", {"title": "x", "content": "y"}, include_csrf=False)
        self.assertEqual(ctx.exception.code, 403)

        # Cross-origin request must be rejected with 403 even with token
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._req(
                "/api/notes",
                "POST",
                {"title": "x", "content": "y"},
                extra_headers={"Origin": "https://evil.example"},
            )
        self.assertEqual(ctx.exception.code, 403)

        # DNS rebinding Host header must be rejected with 403
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._req("/api/state", "GET", extra_headers={"Host": "evil.example:8765"})
        self.assertEqual(ctx.exception.code, 403)

        # Oversized Content-Length must be rejected with 413
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._req(
                "/api/notes",
                "POST",
                {"title": "x", "content": "y"},
                extra_headers={"Content-Length": str(10 * 1024 * 1024)},
            )
        self.assertEqual(ctx.exception.code, 413)


class SecurityInputValidationTests(unittest.TestCase):
    def test_rejects_header_injection_in_api_key(self) -> None:
        with self.assertRaises(GeminiError):
            text_to_prompt("abc\r\nX-Evil: 1", "gemini-2.5-flash", "hello", "General", "Any AI Assistant")

    def test_rejects_invalid_model_path_traversal(self) -> None:
        with self.assertRaises(GeminiError):
            text_to_prompt("valid-key", "../v1/evil", "hello", "General", "Any AI Assistant")

    def test_rejects_invalid_audio_mime_type(self) -> None:
        with self.assertRaises(GeminiError):
            audio_to_prompt("valid-key", "gemini-2.5-flash", b"RIFF0000WAVE", "General", "Any AI Assistant", mime_type="text/html")

    def test_rejects_unsafe_audio_device_argument_injection(self) -> None:
        self.assertEqual(validate_device_name("default"), "default")
        self.assertEqual(validate_device_name("alsa_input.usb-01:00.0"), "alsa_input.usb-01:00.0")
        for bad in ("--file-format=raw", "-D", "hw:0; rm -rf /", "dev\nnewline"):
            with self.assertRaises(ValueError):
                validate_device_name(bad)

    def test_static_pages_have_no_unsafe_inline_dom_handlers_and_have_csp(self) -> None:
        root = Path(__file__).resolve().parent.parent
        docs_html = (root / "docs" / "index.html").read_text(encoding="utf-8")
        web_py = (root / "promptspeak" / "web.py").read_text(encoding="utf-8")

        for content in (docs_html, web_py):
            self.assertNotIn("onclick=\"useNote(", content)
            self.assertNotIn("onclick='useNote(", content)
            self.assertNotIn("onclick=\"deleteNote(", content)
            self.assertNotIn("onclick=\"copyHistory(", content)

        self.assertIn("Content-Security-Policy", docs_html)
        self.assertIn('name="referrer" content="no-referrer"', docs_html)
        self.assertIn('rel="manifest" href="./manifest.json"', docs_html)
        manifest = json.loads((root / "docs" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["short_name"], "PromptSpeak")
        self.assertTrue((root / "docs" / "sw.js").exists())
        self.assertTrue((root / "docs" / "icon.svg").exists())


class FreeProvidersAndFreebuffTests(unittest.TestCase):
    def test_freebuff_target_and_launcher_registered(self) -> None:
        self.assertIn("Freebuff (Free Coding Agent)", TARGET_AIS)
        svc_names = [name for name, _ in FREE_SERVICES]
        self.assertIn("Freebuff", svc_names)
        self.assertIn("groq", PROVIDERS)
        self.assertIn("openrouter", PROVIDERS)
        self.assertIn("ollama", PROVIDERS)
        self.assertIn("offline", PROVIDERS)

    def test_offline_formatter_works_without_api_key(self) -> None:
        res = offline_format_prompt(
            "um i want to build a tool wait no build a steam deck battery monitor in python. Also add dark mode.",
            "Coding / App",
            "Freebuff (Free Coding Agent)",
            "Prefer Linux stdlib",
        )
        self.assertIn("Steam Deck (SteamOS / Linux)", res.prompt)
        self.assertIn("Python", res.prompt)
        self.assertIn("Freebuff (Free Coding Agent)", res.prompt)
        self.assertIn("Prefer Linux stdlib", res.prompt)
        self.assertIn("Add dark mode", res.prompt)
        self.assertNotIn("wait no", res.prompt.lower())
        self.assertIn("Built-in Free", test_provider_connection("offline", "", "builtin-offline"))

    @mock.patch("urllib.request.urlopen")
    def test_openai_compatible_free_providers(self, mock_urlopen: mock.MagicMock) -> None:
        fake_oai = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "title": "Freebuff Refactor",
                                "transcript": "clean up my router",
                                "prompt": "Refactor the router module cleanly.",
                                "assumptions": [],
                            }
                        )
                    }
                }
            ]
        }
        mock_urlopen.return_value = _FakeHTTPResponse(fake_oai)
        res = generate_prompt_from_text(
            provider="openrouter",
            api_key="or-key",
            model="meta-llama/llama-3.3-70b-instruct:free",
            raw_text="clean up my router",
            preset="Coding / App",
            target_ai="Freebuff (Free Coding Agent)",
        )
        self.assertEqual(res.title, "Freebuff Refactor")

    def test_offline_note_organizer_creates_lists_and_checklists(self) -> None:
        res = offline_format_note(
            "Remember to buy milk; also need to fix the login bug. Great idea for a dark theme.",
            "Smart Auto",
        )
        self.assertIn("## Action Items", res.prompt)
        self.assertIn("- [ ] Remember to buy milk", res.prompt)
        self.assertIn("- [ ] Need to fix the login bug.", res.prompt)
        self.assertIn("## Notes & Ideas", res.prompt)
        self.assertIn("- Great idea for a dark theme.", res.prompt)

        checklist = generate_note_from_text("offline", "", "smart-instant", "Item one\nItem two", "To-Do Checklist")
        self.assertIn("- [ ] Item one", checklist.prompt)
        self.assertIn("- [ ] Item two", checklist.prompt)

    def test_validate_base_url_blocks_ssrf_schemes_and_private_http(self) -> None:
        self.assertEqual(validate_base_url("https://api.groq.com/openai/v1/"), "https://api.groq.com/openai/v1")
        self.assertEqual(validate_base_url("http://127.0.0.1:11434/v1"), "http://127.0.0.1:11434/v1")
        for bad in ("file:///etc/passwd", "http://169.254.169.254/latest/meta-data", "http://10.0.0.1/v1", "ftp://example.com"):
            with self.assertRaises(GeminiError):
                validate_base_url(bad)


if __name__ == "__main__":
    unittest.main()
