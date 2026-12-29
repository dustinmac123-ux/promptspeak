"""Zero-dependency local Web UI server for PromptSpeak (preview & browser mode)."""

from __future__ import annotations

import base64
import json
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from . import __version__
from .config import AVAILABLE_MODELS, PRESETS, TARGET_AIS, AppConfig, HistoryStore, NotesStore
from .gemini_client import (
    GeminiError,
    audio_to_note,
    audio_to_prompt,
    test_api_key,
    text_to_prompt,
)

HTML_PAGE = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PromptSpeak v{__version__} — Voice, Keyboard & Notes to AI Prompt</title>
  <style>
    :root {{
      --bg: #11131a;
      --surface: #1a1d28;
      --surface-alt: #222636;
      --border: #2e344b;
      --text: #e6eaf5;
      --muted: #9aa4bf;
      --accent: #6c8cff;
      --accent-hover: #85a0ff;
      --record: #e05263;
      --record-hover: #f06878;
      --success: #3ddc97;
      --warning: #f5b841;
      --input-bg: #151822;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      height: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      display: flex;
      flex-direction: column;
    }}
    header {{
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .brand h1 {{
      margin: 0;
      font-size: 1.25rem;
      letter-spacing: -0.02em;
    }}
    .badge {{
      background: var(--surface-alt);
      color: var(--accent);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.78rem;
      font-weight: 700;
      padding: 4px 8px;
      border-radius: 6px;
      border: 1px solid var(--border);
    }}
    .key-status {{
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .key-status.ok {{ color: var(--success); }}
    .key-status.warn {{ color: var(--warning); }}
    .hdr-actions {{
      display: flex;
      gap: 8px;
    }}
    button {{
      font: inherit;
      border: none;
      border-radius: 8px;
      padding: 8px 14px;
      cursor: pointer;
      transition: background 0.15s ease, transform 0.08s ease;
      font-weight: 600;
      font-size: 0.9rem;
    }}
    button:active {{ transform: translateY(1px); }}
    button:disabled {{ opacity: 0.5; cursor: not-allowed; }}
    .btn-secondary {{
      background: var(--surface-alt);
      color: var(--text);
      border: 1px solid var(--border);
    }}
    .btn-secondary:hover {{ background: var(--border); }}
    .btn-primary {{
      background: var(--accent);
      color: #fff;
    }}
    .btn-primary:hover {{ background: var(--accent-hover); }}
    .btn-success {{
      background: var(--success);
      color: #0b1410;
    }}
    .btn-success:hover {{ background: #5ae8aa; }}
    .btn-record {{
      background: var(--record);
      color: #fff;
      font-size: 1rem;
      padding: 12px 20px;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      white-space: nowrap;
    }}
    .btn-record:hover {{ background: var(--record-hover); }}
    .btn-record.recording {{
      background: var(--warning);
      color: #11131a;
      box-shadow: 0 0 0 3px rgba(245, 184, 65, 0.25);
    }}
    .btn-danger {{
      background: var(--surface-alt);
      color: var(--record);
      border: 1px solid var(--border);
    }}
    main {{
      flex: 1;
      display: flex;
      flex-direction: column;
      padding: 14px 20px 18px;
      gap: 12px;
      min-height: 0;
    }}
    .controls {{
      display: flex;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
      font-size: 0.9rem;
    }}
    .ctrl-group {{
      display: flex;
      align-items: center;
      gap: 6px;
      color: var(--muted);
    }}
    select, input[type="text"], input[type="password"] {{
      background: var(--input-bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 10px;
      font: inherit;
    }}
    select:focus, input:focus, textarea:focus {{
      outline: none;
      border-color: var(--accent);
    }}
    .auto-copy {{
      margin-left: auto;
      display: flex;
      align-items: center;
      gap: 6px;
      color: var(--text);
      cursor: pointer;
      user-select: none;
    }}
    .rec-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
      display: flex;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
    }}
    .meter-wrap {{
      flex: 1;
      min-width: 240px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .meter-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      font-size: 0.9rem;
    }}
    #statusText {{ color: var(--muted); }}
    #timerText {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-weight: 700;
    }}
    .meter-track {{
      height: 12px;
      background: var(--input-bg);
      border: 1px solid var(--border);
      border-radius: 999px;
      overflow: hidden;
    }}
    .meter-fill {{
      height: 100%;
      width: 0%;
      background: var(--success);
      transition: width 0.06s linear, background 0.12s ease;
    }}
    .panes {{
      flex: 1;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      min-height: 300px;
    }}
    @media (max-width: 780px) {{
      .panes {{ grid-template-columns: 1fr; }}
    }}
    .pane {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      min-height: 0;
    }}
    .pane-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }}
    .pane-title {{
      font-weight: 700;
      font-size: 0.98rem;
    }}
    .pane-title.output {{ color: var(--success); }}
    textarea {{
      flex: 1;
      width: 100%;
      resize: none;
      background: var(--input-bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      font: 0.98rem/1.5 Inter, system-ui, sans-serif;
    }}
    .pane-footer {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .hint {{
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .footer-btns {{
      display: flex;
      gap: 8px;
    }}
    .notes-strip {{
      font-size: 0.84rem;
      color: var(--muted);
      min-height: 1.2em;
    }}
    /* Modal */
    .modal-backdrop {{
      position: fixed;
      inset: 0;
      background: rgba(5, 7, 12, 0.72);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 16px;
      z-index: 50;
    }}
    .modal-backdrop.open {{ display: flex; }}
    .modal {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      width: 100%;
      max-width: 680px;
      max-height: 85vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }}
    .modal-hdr {{
      padding: 14px 18px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .modal-hdr h2 {{ margin: 0; font-size: 1.15rem; }}
    .modal-body {{
      padding: 16px 18px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    .modal-ftr {{
      padding: 12px 18px;
      border-top: 1px solid var(--border);
      display: flex;
      justify-content: flex-end;
      gap: 8px;
    }}
    .field {{ display: flex; flex-direction: column; gap: 6px; }}
    .field label {{ font-size: 0.85rem; color: var(--muted); }}
    .row {{ display: flex; gap: 8px; }}
    .row input {{ flex: 1; }}
    .list-item {{
      background: var(--input-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 10px;
    }}
    .list-item h4 {{ margin: 0 0 4px; font-size: 0.95rem; }}
    .list-item p {{ margin: 0; font-size: 0.84rem; color: var(--muted); white-space: pre-wrap; }}
    .item-actions {{ display: flex; gap: 6px; flex-shrink: 0; }}
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>PromptSpeak</h1>
      <span class="badge" id="modelBadge">gemini-2.5-flash</span>
      <span class="key-status" id="keyBadge">Checking key...</span>
    </div>
    <div class="hdr-actions">
      <button class="btn-secondary" id="notesBtn">Notes</button>
      <button class="btn-secondary" id="historyBtn">History</button>
      <button class="btn-primary" id="settingsBtn">Settings</button>
    </div>
  </header>

  <main>
    <section class="controls">
      <label class="ctrl-group">
        Mode:
        <select id="modeSelect">
          <option value="AI Prompt">AI Prompt</option>
          <option value="Quick Note">Quick Note</option>
        </select>
      </label>
      <label class="ctrl-group">
        Style:
        <select id="presetSelect"></select>
      </label>
      <label class="ctrl-group">
        Target AI:
        <select id="targetSelect"></select>
      </label>
      <label class="auto-copy">
        <input type="checkbox" id="autoCopyCheck" checked />
        Auto-copy prompt
      </label>
    </section>

    <section class="rec-card">
      <button class="btn-record" id="recordBtn">● Start Recording (F9)</button>
      <div class="meter-wrap">
        <div class="meter-top">
          <span id="statusText">Ready — speak with F9 or type your thoughts below (Ctrl+Enter to generate).</span>
          <span id="timerText">00:00</span>
        </div>
        <div class="meter-track"><div class="meter-fill" id="meterFill"></div></div>
      </div>
    </section>

    <section class="panes">
      <div class="pane">
        <div class="pane-header">
          <span class="pane-title">Your Thoughts (Voice Transcript or Keyboard)</span>
          <button class="btn-secondary" id="clearInputBtn" style="padding:4px 10px;font-size:0.82rem;">Clear</button>
        </div>
        <textarea id="inputText" placeholder="Speak with F9 or type messy thoughts, ideas, or notes here..."></textarea>
        <div class="pane-footer">
          <span class="hint">Ctrl+Enter: Prompt &nbsp;•&nbsp; Ctrl+S: Save Note</span>
          <div class="footer-btns">
            <button class="btn-primary" id="generateBtn">Generate Prompt</button>
            <button class="btn-secondary" id="saveNoteBtn">Save Note</button>
          </div>
        </div>
      </div>

      <div class="pane">
        <div class="pane-header">
          <span class="pane-title output">Optimized AI Prompt</span>
          <button class="btn-success" id="copyBtn">Copy Prompt (Ctrl+Shift+C)</button>
        </div>
        <textarea id="outputText" placeholder="Your clean, ready-to-paste AI prompt will appear here..."></textarea>
        <div class="notes-strip" id="assumptionsStrip"></div>
      </div>
    </section>
  </main>

  <!-- Settings Modal -->
  <div class="modal-backdrop" id="settingsModal">
    <div class="modal">
      <div class="modal-hdr">
        <h2>Settings</h2>
        <button class="btn-secondary" onclick="closeModal('settingsModal')">Close</button>
      </div>
      <div class="modal-body">
        <div class="field">
          <label>Gemini API Key (free at aistudio.google.com)</label>
          <div class="row">
            <input type="password" id="apiKeyInput" placeholder="AIza..." />
            <button class="btn-secondary" id="toggleKeyBtn">Show</button>
            <button class="btn-primary" id="testKeyBtn">Test Key</button>
          </div>
          <span class="hint" id="testKeyStatus"></span>
        </div>
        <div class="field">
          <label>Gemini Model</label>
          <select id="modelSelect"></select>
        </div>
        <div class="field">
          <label>Personal Context / Always-Include Instructions (optional)</label>
          <textarea id="customInstructionsInput" rows="4" placeholder="e.g., I am a Linux user on Steam Deck and prefer Python."></textarea>
        </div>
      </div>
      <div class="modal-ftr">
        <button class="btn-secondary" onclick="closeModal('settingsModal')">Cancel</button>
        <button class="btn-success" id="saveSettingsBtn">Save Settings</button>
      </div>
    </div>
  </div>

  <!-- Notes Modal -->
  <div class="modal-backdrop" id="notesModal">
    <div class="modal">
      <div class="modal-hdr">
        <h2>Saved Notes (Local)</h2>
        <button class="btn-secondary" onclick="closeModal('notesModal')">Close</button>
      </div>
      <div class="modal-body" id="notesList"></div>
    </div>
  </div>

  <!-- History Modal -->
  <div class="modal-backdrop" id="historyModal">
    <div class="modal">
      <div class="modal-hdr">
        <h2>Recent Prompts</h2>
        <div style="display:flex;gap:8px;">
          <button class="btn-danger" id="clearHistoryBtn">Clear All</button>
          <button class="btn-secondary" onclick="closeModal('historyModal')">Close</button>
        </div>
      </div>
      <div class="modal-body" id="historyList"></div>
    </div>
  </div>

  <script>
    let state = {{ config: null, recording: false, mediaRecorder: null, chunks: [], stream: null, audioCtx: null, analyser: null, recStart: 0, timerId: null, rafId: null }};

    const $ = (id) => document.getElementById(id);

    function setStatus(msg, colorVar = '--muted') {{
      const el = $('statusText');
      el.textContent = msg;
      el.style.color = `var(${{colorVar}})`;
    }}

    function openModal(id) {{ $(id).classList.add('open'); }}
    function closeModal(id) {{ $(id).classList.remove('open'); }}

    async function api(path, method = 'GET', body = null) {{
      const opts = {{ method, headers: {{}} }};
      if (body !== null) {{
        opts.headers['Content-Type'] = 'application/json';
        opts.body = JSON.stringify(body);
      }}
      const res = await fetch(path, opts);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${{res.status}}`);
      return data;
    }}

    async function loadInit() {{
      const data = await api('/api/state');
      state.config = data.config;

      $('presetSelect').innerHTML = data.presets.map(p => `<option value="${{p}}">${{p}}</option>`).join('');
      $('targetSelect').innerHTML = data.target_ais.map(t => `<option value="${{t}}">${{t}}</option>`).join('');
      $('modelSelect').innerHTML = data.models.map(m => `<option value="${{m}}">${{m}}</option>`).join('');

      $('presetSelect').value = data.config.preset;
      $('targetSelect').value = data.config.target_ai;
      $('autoCopyCheck').checked = data.config.auto_copy;
      $('modelSelect').value = data.config.model;
      $('customInstructionsInput').value = data.config.custom_instructions || '';
      refreshBadges();
    }}

    function refreshBadges() {{
      $('modelBadge').textContent = state.config.model;
      const kb = $('keyBadge');
      if (state.config.has_api_key) {{
        kb.textContent = 'API key configured';
        kb.className = 'key-status ok';
      }} else {{
        kb.textContent = 'No API key set (click Settings)';
        kb.className = 'key-status warn';
      }}
    }}

    async function saveControlPrefs() {{
      await api('/api/config', 'POST', {{
        preset: $('presetSelect').value,
        target_ai: $('targetSelect').value,
        auto_copy: $('autoCopyCheck').checked,
      }});
    }}

    async function copyText(text) {{
      try {{
        await navigator.clipboard.writeText(text);
      }} catch {{
        $('outputText').select();
        document.execCommand('copy');
      }}
      const btn = $('copyBtn');
      const orig = 'Copy Prompt (Ctrl+Shift+C)';
      btn.textContent = 'Copied!';
      setTimeout(() => (btn.textContent = orig), 1500);
    }}

    async function generateFromText() {{
      const raw = $('inputText').value.trim();
      if (!raw) {{
        setStatus('Type your thoughts on the left or press F9 to speak first.', '--warning');
        $('inputText').focus();
        return;
      }}
      if (!state.config.has_api_key) {{
        openModal('settingsModal');
        return;
      }}
      $('generateBtn').disabled = true;
      setStatus(`Polishing your prompt with ${{state.config.model}}...`, '--accent');
      try {{
        const res = await api('/api/text-to-prompt', 'POST', {{
          text: raw,
          preset: $('presetSelect').value,
          target_ai: $('targetSelect').value,
        }});
        applyResult(res);
      }} catch (err) {{
        setStatus(err.message, '--record');
      }} finally {{
        $('generateBtn').disabled = false;
      }}
    }}

    function applyResult(res, isNote = false) {{
      if (res.transcript) $('inputText').value = res.transcript;
      $('outputText').value = res.prompt || '';
      $('assumptionsStrip').textContent = (res.assumptions && res.assumptions.length)
        ? 'Notes / tweaks: ' + res.assumptions.join('  •  ')
        : '';
      if ($('autoCopyCheck').checked && res.prompt) {{
        copyText(res.prompt);
        setStatus((isNote ? 'Note saved & copied — ' : 'Done — ') + `"${{res.title}}" copied!`, '--success');
      }} else {{
        setStatus((isNote ? 'Note saved — ' : 'Done — ') + `"${{res.title}}" ready.`, '--success');
      }}
    }}

    async function saveQuickNote() {{
      const content = $('inputText').value.trim();
      if (!content) {{
        setStatus('Type or record a note first.', '--warning');
        $('inputText').focus();
        return;
      }}
      try {{
        const saved = await api('/api/notes', 'POST', {{ title: '', content }});
        setStatus(`Saved note locally: "${{saved.title}}"`, '--success');
      }} catch (err) {{
        setStatus(err.message, '--record');
      }}
    }}

    async function toggleRecording() {{
      if (state.recording) {{
        stopRecording();
        return;
      }}
      if (!state.config.has_api_key) {{
        openModal('settingsModal');
        return;
      }}
      try {{
        const stream = await navigator.mediaDevices.getUserMedia({{ audio: true }});
        state.stream = stream;
        state.chunks = [];
        const mime = MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : '';
        const mr = mime ? new MediaRecorder(stream, {{ mimeType: mime }}) : new MediaRecorder(stream);
        state.mediaRecorder = mr;
        mr.ondataavailable = (e) => {{ if (e.data.size > 0) state.chunks.push(e.data); }};
        mr.onstop = handleRecordingStopped;
        mr.start();
        state.recording = true;
        state.recStart = Date.now();

        const btn = $('recordBtn');
        btn.classList.add('recording');
        btn.textContent = '■ Stop & Generate (F9)';
        setStatus('Listening... speak naturally, then press F9 or Stop.', '--success');

        // Live meter via Web Audio API
        state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const src = state.audioCtx.createMediaStreamSource(stream);
        state.analyser = state.audioCtx.createAnalyser();
        state.analyser.fftSize = 256;
        src.connect(state.analyser);
        const buf = new Uint8Array(state.analyser.fftSize);
        const drawMeter = () => {{
          if (!state.recording) return;
          state.analyser.getByteTimeDomainData(buf);
          let sum = 0;
          for (let i = 0; i < buf.length; i++) {{
            const v = (buf[i] - 128) / 128;
            sum += v * v;
          }}
          const rms = Math.sqrt(sum / buf.length);
          const pct = Math.min(100, Math.round(Math.sqrt(rms * 3.5) * 100));
          const fill = $('meterFill');
          fill.style.width = pct + '%';
          fill.style.background = pct > 85 ? 'var(--record)' : pct > 55 ? 'var(--warning)' : 'var(--success)';
          state.rafId = requestAnimationFrame(drawMeter);
        }};
        drawMeter();

        state.timerId = setInterval(() => {{
          const s = Math.floor((Date.now() - state.recStart) / 1000);
          $('timerText').textContent = String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
        }}, 250);
      }} catch (err) {{
        setStatus('Microphone access unavailable in this browser: ' + err.message, '--record');
      }}
    }}

    function stopRecording() {{
      state.recording = false;
      clearInterval(state.timerId);
      cancelAnimationFrame(state.rafId);
      $('meterFill').style.width = '0%';
      const btn = $('recordBtn');
      btn.classList.remove('recording');
      btn.textContent = '● Start Recording (F9)';
      if (state.mediaRecorder && state.mediaRecorder.state !== 'inactive') {{
        state.mediaRecorder.stop();
      }}
      if (state.stream) {{
        state.stream.getTracks().forEach(t => t.stop());
      }}
      if (state.audioCtx) {{
        state.audioCtx.close().catch(() => {{}});
      }}
    }}

    async function handleRecordingStopped() {{
      const mime = (state.mediaRecorder && state.mediaRecorder.mimeType) || 'audio/webm';
      const blob = new Blob(state.chunks, {{ type: mime }});
      const reader = new FileReader();
      reader.onloadend = async () => {{
        const b64 = String(reader.result).split(',')[1] || '';
        setStatus(`Sending voice to ${{state.config.model}}...`, '--accent');
        try {{
          const mode = $('modeSelect').value;
          const res = await api('/api/audio-to-prompt', 'POST', {{
            audio_b64: b64,
            mime_type: mime.split(';')[0] || 'audio/webm',
            mode,
            preset: $('presetSelect').value,
            target_ai: $('targetSelect').value,
          }});
          applyResult(res, mode === 'Quick Note');
        }} catch (err) {{
          setStatus(err.message, '--record');
        }}
      }};
      reader.readAsDataURL(blob);
    }}

    async function openNotes() {{
      const notes = await api('/api/notes');
      const box = $('notesList');
      if (!notes.length) {{
        box.innerHTML = '<p class="hint">No saved notes yet. Type anything and press Ctrl+S to save a note!</p>';
      }} else {{
        box.innerHTML = notes.map(n => `
          <div class="list-item">
            <div>
              <h4>${{escapeHtml(n.title)}} <span class="hint">(${{n.timestamp}})</span></h4>
              <p>${{escapeHtml(n.content)}}</p>
            </div>
            <div class="item-actions">
              <button class="btn-primary" onclick="useNote(${{JSON.stringify(n.content)}})">To Prompt</button>
              <button class="btn-danger" onclick="deleteNote('${{n.id}}')">Delete</button>
            </div>
          </div>
        `).join('');
      }}
      openModal('notesModal');
    }}

    window.useNote = (content) => {{
      $('modeSelect').value = 'AI Prompt';
      $('inputText').value = content;
      closeModal('notesModal');
      setStatus('Note loaded — press Ctrl+Enter to turn it into an AI prompt.', '--accent');
    }};

    window.deleteNote = async (id) => {{
      await api(`/api/notes/${{id}}`, 'DELETE');
      openNotes();
    }};

    async function openHistory() {{
      const items = await api('/api/history');
      const box = $('historyList');
      if (!items.length) {{
        box.innerHTML = '<p class="hint">No prompt history yet.</p>';
      }} else {{
        box.innerHTML = items.map((h, i) => `
          <div class="list-item">
            <div>
              <h4>${{escapeHtml(h.title)}} <span class="hint">[${{h.timestamp}} • ${{h.preset}}]</span></h4>
              <p>${{escapeHtml(h.prompt)}}</p>
            </div>
            <div class="item-actions">
              <button class="btn-success" onclick="copyHistory(${{i}})">Copy</button>
            </div>
          </div>
        `).join('');
        window._histCache = items;
      }}
      openModal('historyModal');
    }}

    window.copyHistory = (i) => {{
      const item = window._histCache[i];
      if (!item) return;
      $('inputText').value = item.transcript || '';
      $('outputText').value = item.prompt || '';
      copyText(item.prompt || '');
      closeModal('historyModal');
    }};

    function escapeHtml(s) {{
      return String(s).replace(/[&<>"]/g, c => ({{ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }}[c]));
    }}

    // Wire events
    $('presetSelect').onchange = saveControlPrefs;
    $('targetSelect').onchange = saveControlPrefs;
    $('autoCopyCheck').onchange = saveControlPrefs;
    $('recordBtn').onclick = toggleRecording;
    $('generateBtn').onclick = generateFromText;
    $('saveNoteBtn').onclick = saveQuickNote;
    $('copyBtn').onclick = () => copyText($('outputText').value.trim());
    $('clearInputBtn').onclick = () => {{ $('inputText').value = ''; $('inputText').focus(); }};
    $('settingsBtn').onclick = () => openModal('settingsModal');
    $('notesBtn').onclick = openNotes;
    $('historyBtn').onclick = openHistory;
    $('clearHistoryBtn').onclick = async () => {{ await api('/api/history', 'DELETE'); openHistory(); }};

    $('toggleKeyBtn').onclick = () => {{
      const inp = $('apiKeyInput');
      inp.type = inp.type === 'password' ? 'text' : 'password';
      $('toggleKeyBtn').textContent = inp.type === 'password' ? 'Show' : 'Hide';
    }};

    $('testKeyBtn').onclick = async () => {{
      $('testKeyStatus').textContent = 'Testing connection...';
      try {{
        const res = await api('/api/test-key', 'POST', {{
          api_key: $('apiKeyInput').value.trim(),
          model: $('modelSelect').value,
        }});
        $('testKeyStatus').textContent = res.message;
        $('testKeyStatus').style.color = 'var(--success)';
      }} catch (err) {{
        $('testKeyStatus').textContent = err.message;
        $('testKeyStatus').style.color = 'var(--record)';
      }}
    }};

    $('saveSettingsBtn').onclick = async () => {{
      const payload = {{
        model: $('modelSelect').value,
        custom_instructions: $('customInstructionsInput').value.trim(),
      }};
      const newKey = $('apiKeyInput').value.trim();
      if (newKey) payload.api_key = newKey;
      const res = await api('/api/config', 'POST', payload);
      state.config = res.config;
      refreshBadges();
      closeModal('settingsModal');
      setStatus('Settings saved!', '--success');
    }};

    window.addEventListener('keydown', (e) => {{
      if (e.key === 'F9' || (e.ctrlKey && e.code === 'Space')) {{
        e.preventDefault();
        toggleRecording();
      }} else if (e.ctrlKey && e.key === 'Enter') {{
        e.preventDefault();
        generateFromText();
      }} else if (e.ctrlKey && (e.key === 's' || e.key === 'S')) {{
        e.preventDefault();
        saveQuickNote();
      }} else if (e.ctrlKey && e.shiftKey && (e.key === 'C' || e.key === 'c')) {{
        e.preventDefault();
        copyText($('outputText').value.trim());
      }}
    }});

    loadInit();
  </script>
</body>
</html>
"""


class PromptSpeakHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the local PromptSpeak web UI."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Keep terminal output quiet

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _public_config(self, cfg: AppConfig) -> dict[str, Any]:
        return {
            "has_api_key": bool(cfg.api_key),
            "model": cfg.model,
            "preset": cfg.preset,
            "target_ai": cfg.target_ai,
            "auto_copy": cfg.auto_copy,
            "custom_instructions": cfg.custom_instructions,
        }

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/" or self.path.startswith("/?"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if self.path == "/api/state":
            cfg = AppConfig.load()
            self._send_json(
                {
                    "config": self._public_config(cfg),
                    "presets": list(PRESETS.keys()),
                    "target_ais": TARGET_AIS,
                    "models": AVAILABLE_MODELS,
                }
            )
            return

        if self.path == "/api/notes":
            self._send_json([asdict(n) for n in NotesStore().load()])
            return

        if self.path == "/api/history":
            self._send_json([asdict(h) for h in HistoryStore().load()])
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._read_json()
            cfg = AppConfig.load()

            if self.path == "/api/config":
                for field_name in ("api_key", "model", "preset", "target_ai", "auto_copy", "custom_instructions"):
                    if field_name in body:
                        setattr(cfg, field_name, body[field_name])
                cfg.save()
                self._send_json({"config": self._public_config(cfg)})
                return

            if self.path == "/api/test-key":
                key = str(body.get("api_key") or cfg.api_key).strip()
                model = str(body.get("model") or cfg.model).strip()
                msg = test_api_key(key, model)
                self._send_json({"message": msg})
                return

            if self.path == "/api/text-to-prompt":
                preset = str(body.get("preset") or cfg.preset)
                target_ai = str(body.get("target_ai") or cfg.target_ai)
                res = text_to_prompt(
                    api_key=cfg.api_key,
                    model=cfg.model,
                    raw_text=str(body.get("text", "")),
                    preset=preset,
                    target_ai=target_ai,
                    custom_instructions=cfg.custom_instructions,
                )
                HistoryStore().add(res.title, preset, target_ai, res.transcript, res.prompt, res.assumptions)
                self._send_json(asdict(res))
                return

            if self.path == "/api/audio-to-prompt":
                audio_bytes = base64.b64decode(body.get("audio_b64", ""))
                mime = str(body.get("mime_type") or "audio/webm")
                mode = str(body.get("mode") or "AI Prompt")
                preset = str(body.get("preset") or cfg.preset)
                target_ai = str(body.get("target_ai") or cfg.target_ai)

                if mode == "Quick Note":
                    res = audio_to_note(cfg.api_key, cfg.model, audio_bytes, mime_type=mime)
                    NotesStore().add(res.title, res.prompt or res.transcript)
                else:
                    res = audio_to_prompt(
                        api_key=cfg.api_key,
                        model=cfg.model,
                        wav_bytes=audio_bytes,
                        preset=preset,
                        target_ai=target_ai,
                        custom_instructions=cfg.custom_instructions,
                        mime_type=mime,
                    )
                    HistoryStore().add(res.title, preset, target_ai, res.transcript, res.prompt, res.assumptions)
                self._send_json(asdict(res))
                return

            if self.path == "/api/notes":
                saved = NotesStore().add(str(body.get("title", "")), str(body.get("content", "")))
                self._send_json(asdict(saved))
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except GeminiError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_DELETE(self) -> None:  # noqa: N802
        if self.path == "/api/history":
            HistoryStore().clear()
            self._send_json({"ok": True})
            return
        if self.path.startswith("/api/notes/"):
            note_id = self.path.split("/api/notes/", 1)[1]
            NotesStore().delete(note_id)
            self._send_json({"ok": True})
            return
        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)


def run_web_server(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), PromptSpeakHandler)
    print(f"PromptSpeak Web UI running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
