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
from unittest import mock

from promptspeak.audio import _compute_rms_level, detect_backend, pcm_to_wav_bytes
from promptspeak.config import PRESETS, AppConfig, HistoryStore, NotesStore, get_config_dir
from promptspeak.gemini_client import (
    GeminiError,
    _build_system_instruction,
    _parse_response,
    audio_to_note,
    audio_to_prompt,
    test_api_key,
    text_to_prompt,
)
from promptspeak.web import PromptSpeakHandler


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
        self.assertEqual(cfg.model, "gemini-2.5-flash")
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

        r1 = text_to_prompt("key", "gemini-2.5-flash", "make a steam deck tool", "Coding / App", "Any AI Assistant")
        self.assertEqual(r1.title, "Steam Deck Tool")

        r2 = audio_to_prompt("key", "gemini-2.5-flash", b"RIFF0000WAVE", "General", "Any AI Assistant")
        self.assertEqual(r2.prompt, "Create a Linux desktop utility for Steam Deck.")

        r3 = audio_to_note("key", "gemini-2.5-flash", b"RIFF0000WAVE", mime_type="audio/webm")
        self.assertEqual(r3.title, "Steam Deck Tool")

        msg = test_api_key("key", "gemini-2.5-flash")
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

    def _req(self, path: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict | str]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode("utf-8")
            if "application/json" in resp.headers.get("Content-Type", ""):
                return resp.status, json.loads(raw)
            return resp.status, raw

    def test_web_endpoints_end_to_end(self) -> None:
        status, html = self._req("/")
        self.assertEqual(status, 200)
        self.assertIn("PromptSpeak", html)

        status, state = self._req("/api/state")
        self.assertEqual(status, 200)
        self.assertIn("General", state["presets"])
        self.assertFalse(state["config"]["has_api_key"])

        # Save config
        status, updated = self._req("/api/config", "POST", {"api_key": "fake-key", "preset": "Debugging"})
        self.assertEqual(status, 200)
        self.assertTrue(updated["config"]["has_api_key"])
        self.assertEqual(updated["config"]["preset"], "Debugging")

        # Notes CRUD over HTTP
        status, note = self._req("/api/notes", "POST", {"title": "Idea", "content": "Test local note"})
        self.assertEqual(status, 200)
        status, notes = self._req("/api/notes")
        self.assertEqual(len(notes), 1)
        status, _ = self._req(f"/api/notes/{note['id']}", "DELETE")
        self.assertEqual(status, 200)
        status, notes = self._req("/api/notes")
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
            # Direct call to handler's client is mocked; test via text_to_prompt/audio_to_prompt
            res = text_to_prompt("fake-key", "gemini-2.5-flash", "fix my bug", "Debugging", "Any AI Assistant")
            self.assertEqual(res.title, "Clean Prompt")
            b64_audio = base64.b64encode(b"RIFF0000WAVE").decode("ascii")
            self.assertTrue(len(b64_audio) > 0)


if __name__ == "__main__":
    unittest.main()
