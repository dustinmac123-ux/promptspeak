"""PromptSpeak desktop GUI built with Tkinter (cross-platform dark mode)."""

from __future__ import annotations

import threading
import time
import tkinter as tk
import webbrowser
from tkinter import messagebox, ttk

from . import __version__
from .audio import AudioRecorder, detect_backend, list_input_devices
from .config import (
    FREE_SERVICES,
    PRESETS,
    PROVIDERS,
    TARGET_AIS,
    AppConfig,
    HistoryEntry,
    HistoryStore,
    NoteEntry,
    NotesStore,
)
from .gemini_client import GeminiError, PromptResult
from .providers import (
    generate_note_from_text,
    generate_prompt_from_audio,
    generate_prompt_from_text,
    test_provider_connection,
)


# Modern dark palette (Steam Deck / Catppuccin Mocha inspired)
COLORS = {
    "bg": "#11131a",
    "surface": "#1a1d28",
    "surface_alt": "#222636",
    "border": "#2e344b",
    "text": "#e6eaf5",
    "muted": "#9aa4bf",
    "accent": "#6c8cff",
    "accent_hover": "#85a0ff",
    "record": "#e05263",
    "record_hover": "#f06878",
    "success": "#3ddc97",
    "warning": "#f5b841",
    "input_bg": "#151822",
}


class SettingsDialog(tk.Toplevel):
    """Settings modal for Gemini API key, model, microphone, and personal context."""

    def __init__(self, parent: "PromptSpeakApp", config: AppConfig) -> None:
        super().__init__(parent)
        self.parent = parent
        self.config_obj = config
        self.title("PromptSpeak Settings")
        self.configure(bg=COLORS["bg"])
        self.geometry("580x590")
        self.minsize(500, 520)
        self.transient(parent)
        self.grab_set()

        self._devices = list_input_devices()
        self._provider_keys = list(PROVIDERS.keys())
        self._build_ui()

    def _build_ui(self) -> None:
        pad = {"padx": 16, "pady": 5}

        header = tk.Label(
            self,
            text="Settings",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Sans", 16, "bold"),
            anchor="w",
        )
        header.pack(fill="x", padx=16, pady=(14, 4))

        # Provider selection
        tk.Label(
            self,
            text="AI Provider (Free Tiers & Offline)",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Sans", 10),
            anchor="w",
        ).pack(fill="x", **pad)

        provider_labels = [PROVIDERS[k]["label"] for k in self._provider_keys]
        current_label = PROVIDERS.get(self.config_obj.provider, PROVIDERS["gemini"])["label"]
        self.provider_var = tk.StringVar(value=current_label)
        provider_combo = ttk.Combobox(
            self,
            textvariable=self.provider_var,
            values=provider_labels,
            state="readonly",
        )
        provider_combo.pack(fill="x", padx=16, pady=(0, 6))
        provider_combo.bind("<<ComboboxSelected>>", self._on_provider_changed)

        # API Key section
        self.key_label = tk.Label(
            self,
            text="API Key (optional for Ollama / Built-in Free)",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Sans", 10),
            anchor="w",
        )
        self.key_label.pack(fill="x", **pad)

        key_row = tk.Frame(self, bg=COLORS["bg"])
        key_row.pack(fill="x", padx=16, pady=(0, 4))

        self.api_key_var = tk.StringVar(value=self.config_obj.api_key)
        self.api_entry = tk.Entry(
            key_row,
            textvariable=self.api_key_var,
            show="*",
            bg=COLORS["input_bg"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"],
            font=("Monospace", 10),
        )
        self.api_entry.pack(side="left", fill="x", expand=True, ipady=6)

        self._showing_key = False
        self.toggle_btn = tk.Button(
            key_row,
            text="Show",
            command=self._toggle_key_visibility,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            activebackground=COLORS["border"],
            activeforeground=COLORS["text"],
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.toggle_btn.pack(side="left", padx=(8, 0))

        self.test_btn = tk.Button(
            key_row,
            text="Test",
            command=self._on_test_key,
            bg=COLORS["accent"],
            fg="#ffffff",
            activebackground=COLORS["accent_hover"],
            activeforeground="#ffffff",
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.test_btn.pack(side="left", padx=(8, 0))

        self.test_status = tk.Label(
            self,
            text="",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Sans", 9),
            anchor="w",
        )
        self.test_status.pack(fill="x", padx=16, pady=(0, 4))

        # Model selection
        tk.Label(
            self,
            text="Model",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Sans", 10),
            anchor="w",
        ).pack(fill="x", **pad)

        self.model_var = tk.StringVar(value=self.config_obj.model)
        self.model_combo = ttk.Combobox(
            self,
            textvariable=self.model_var,
            values=PROVIDERS.get(self.config_obj.provider, PROVIDERS["gemini"])["models"],
            state="normal",
        )
        self.model_combo.pack(fill="x", padx=16, pady=(0, 6))

        # Custom Base URL (for Ollama / custom OpenAI-compatible endpoints)
        tk.Label(
            self,
            text="Custom Base URL (optional, e.g. http://127.0.0.1:11434/v1)",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Sans", 10),
            anchor="w",
        ).pack(fill="x", **pad)

        self.base_url_var = tk.StringVar(value=self.config_obj.custom_base_url)
        tk.Entry(
            self,
            textvariable=self.base_url_var,
            bg=COLORS["input_bg"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"],
            font=("Monospace", 9),
        ).pack(fill="x", padx=16, pady=(0, 6), ipady=5)

        # Microphone selection
        tk.Label(
            self,
            text=f"Microphone Input (backend: {detect_backend()})",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Sans", 10),
            anchor="w",
        ).pack(fill="x", **pad)

        device_labels = [label for _, label in self._devices]
        current_label = device_labels[0]
        for dev_id, label in self._devices:
            if dev_id == self.config_obj.input_device:
                current_label = label
                break
        self.device_var = tk.StringVar(value=current_label)
        device_combo = ttk.Combobox(
            self,
            textvariable=self.device_var,
            values=device_labels,
            state="readonly",
        )
        device_combo.pack(fill="x", padx=16, pady=(0, 6))

        # Custom instructions
        tk.Label(
            self,
            text="Personal Context / Always-Include Instructions (optional)",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Sans", 10),
            anchor="w",
        ).pack(fill="x", **pad)

        self.custom_text = tk.Text(
            self,
            height=5,
            bg=COLORS["input_bg"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"],
            font=("Sans", 10),
            wrap="word",
            padx=8,
            pady=6,
        )
        self.custom_text.insert("1.0", self.config_obj.custom_instructions)
        self.custom_text.pack(fill="both", expand=True, padx=16, pady=(0, 12))

        # Save / Cancel buttons
        btn_row = tk.Frame(self, bg=COLORS["bg"])
        btn_row.pack(fill="x", padx=16, pady=(0, 14))

        tk.Button(
            btn_row,
            text="Cancel",
            command=self.destroy,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            activebackground=COLORS["border"],
            activeforeground=COLORS["text"],
            relief="flat",
            padx=16,
            pady=7,
            cursor="hand2",
        ).pack(side="right")

        tk.Button(
            btn_row,
            text="Save Settings",
            command=self._on_save,
            bg=COLORS["success"],
            fg="#0b1410",
            activebackground="#5ae8aa",
            activeforeground="#0b1410",
            relief="flat",
            font=("Sans", 10, "bold"),
            padx=16,
            pady=7,
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))

    def _selected_provider_key(self) -> str:
        chosen = self.provider_var.get()
        for key in self._provider_keys:
            if PROVIDERS[key]["label"] == chosen:
                return key
        return "gemini"

    def _on_provider_changed(self, _event=None) -> None:
        pkey = self._selected_provider_key()
        meta = PROVIDERS[pkey]
        self.model_combo.configure(values=meta["models"])
        self.model_var.set(meta["default_model"])
        if meta.get("key_url"):
            self.key_label.configure(text=f"API Key (get free key at {meta['key_url']})")
        else:
            self.key_label.configure(text="API Key (not required for Built-in Free mode)")

    def _toggle_key_visibility(self) -> None:
        self._showing_key = not self._showing_key
        self.api_entry.configure(show="" if self._showing_key else "*")
        self.toggle_btn.configure(text="Hide" if self._showing_key else "Show")

    def _on_test_key(self) -> None:
        pkey = self._selected_provider_key()
        key = self.api_key_var.get().strip()
        model = self.model_var.get().strip() or PROVIDERS[pkey]["default_model"]
        base_url = self.base_url_var.get().strip()
        self.test_status.configure(text=f"Testing {pkey}...", fg=COLORS["warning"])
        self.test_btn.configure(state="disabled")

        def worker() -> None:
            try:
                msg = test_provider_connection(pkey, key, model, base_url)
                self.after(0, lambda: self._finish_test(msg, True))
            except Exception as exc:
                self.after(0, lambda: self._finish_test(str(exc), False))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_test(self, message: str, ok: bool) -> None:
        if not self.winfo_exists():
            return
        self.test_btn.configure(state="normal")
        self.test_status.configure(
            text=message,
            fg=COLORS["success"] if ok else COLORS["record"],
        )

    def _on_save(self) -> None:
        pkey = self._selected_provider_key()
        self.config_obj.provider = pkey
        self.config_obj.api_key = self.api_key_var.get().strip()
        self.config_obj.model = self.model_var.get().strip() or PROVIDERS[pkey]["default_model"]
        self.config_obj.custom_base_url = self.base_url_var.get().strip()
        selected_label = self.device_var.get()
        for dev_id, label in self._devices:
            if label == selected_label:
                self.config_obj.input_device = dev_id
                break
        self.config_obj.custom_instructions = self.custom_text.get("1.0", "end").strip()
        self.config_obj.save()
        self.parent.refresh_header_state()
        self.destroy()


class HistoryDialog(tk.Toplevel):
    """Browse, reload, or copy previously generated prompts."""

    def __init__(self, parent: "PromptSpeakApp", store: HistoryStore) -> None:
        super().__init__(parent)
        self.parent = parent
        self.store = store
        self.entries: list[HistoryEntry] = store.load()
        self.title("PromptSpeak History")
        self.configure(bg=COLORS["bg"])
        self.geometry("680x460")
        self.transient(parent)
        self.grab_set()
        self._build_ui()

    def _build_ui(self) -> None:
        top = tk.Frame(self, bg=COLORS["bg"])
        top.pack(fill="x", padx=16, pady=(14, 8))

        tk.Label(
            top,
            text="Recent Prompts",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Sans", 15, "bold"),
        ).pack(side="left")

        tk.Button(
            top,
            text="Clear All",
            command=self._on_clear_all,
            bg=COLORS["surface_alt"],
            fg=COLORS["record"],
            activebackground=COLORS["border"],
            activeforeground=COLORS["record"],
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side="right")

        list_frame = tk.Frame(self, bg=COLORS["surface"])
        list_frame.pack(fill="both", expand=True, padx=16, pady=(0, 10))

        self.listbox = tk.Listbox(
            list_frame,
            bg=COLORS["input_bg"],
            fg=COLORS["text"],
            selectbackground=COLORS["accent"],
            selectforeground="#ffffff",
            relief="flat",
            font=("Sans", 10),
            activestyle="none",
        )
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scrollbar.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        for entry in self.entries:
            self.listbox.insert(
                "end",
                f"[{entry.timestamp}] ({entry.preset}) {entry.title}",
            )
        self.listbox.bind("<Double-Button-1>", lambda _e: self._on_load())

        btns = tk.Frame(self, bg=COLORS["bg"])
        btns.pack(fill="x", padx=16, pady=(0, 14))

        tk.Button(
            btns,
            text="Close",
            command=self.destroy,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

        tk.Button(
            btns,
            text="Copy Prompt",
            command=self._on_copy,
            bg=COLORS["surface_alt"],
            fg=COLORS["success"],
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))

        tk.Button(
            btns,
            text="Load into Editor",
            command=self._on_load,
            bg=COLORS["accent"],
            fg="#ffffff",
            relief="flat",
            font=("Sans", 10, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))

    def _selected_entry(self) -> HistoryEntry | None:
        sel = self.listbox.curselection()
        if not sel:
            return None
        return self.entries[sel[0]]

    def _on_load(self) -> None:
        entry = self._selected_entry()
        if not entry:
            return
        self.parent.load_result(
            PromptResult(
                title=entry.title,
                transcript=entry.transcript,
                prompt=entry.prompt,
                assumptions=entry.assumptions,
            )
        )
        self.destroy()

    def _on_copy(self) -> None:
        entry = self._selected_entry()
        if not entry:
            return
        self.parent.copy_to_clipboard(entry.prompt)
        self.destroy()

    def _on_clear_all(self) -> None:
        if not self.entries:
            return
        if messagebox.askyesno("Clear History", "Delete all saved prompt history?", parent=self):
            self.store.clear()
            self.entries = []
            self.listbox.delete(0, "end")


class NotesDialog(tk.Toplevel):
    """Browse, edit, delete, or promote saved local notes into AI prompts."""

    def __init__(self, parent: "PromptSpeakApp", store: NotesStore) -> None:
        super().__init__(parent)
        self.parent = parent
        self.store = store
        self.entries: list[NoteEntry] = store.load()
        self._current_id: str | None = None

        self.title("PromptSpeak Notes")
        self.configure(bg=COLORS["bg"])
        self.geometry("780x500")
        self.minsize(620, 420)
        self.transient(parent)
        self.grab_set()
        self._build_ui()

    def _build_ui(self) -> None:
        top = tk.Frame(self, bg=COLORS["bg"])
        top.pack(fill="x", padx=16, pady=(14, 8))

        tk.Label(
            top,
            text="Saved Notes (Local)",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Sans", 15, "bold"),
        ).pack(side="left")

        tk.Button(
            top,
            text="+ New Note",
            command=self._on_new,
            bg=COLORS["accent"],
            fg="#ffffff",
            relief="flat",
            font=("Sans", 10, "bold"),
            padx=12,
            pady=4,
            cursor="hand2",
        ).pack(side="right")

        body = tk.PanedWindow(self, orient="horizontal", bg=COLORS["bg"], sashwidth=8)
        body.pack(fill="both", expand=True, padx=16, pady=(0, 10))

        left = tk.Frame(body, bg=COLORS["surface"])
        body.add(left, minsize=220)

        self.listbox = tk.Listbox(
            left,
            bg=COLORS["input_bg"],
            fg=COLORS["text"],
            selectbackground=COLORS["accent"],
            selectforeground="#ffffff",
            relief="flat",
            font=("Sans", 10),
            activestyle="none",
        )
        self.listbox.pack(fill="both", expand=True, padx=6, pady=6)
        self.listbox.bind("<<ListboxSelect>>", self._on_select)

        right = tk.Frame(body, bg=COLORS["surface"])
        body.add(right, minsize=340, stretch="always")

        self.title_var = tk.StringVar()
        tk.Entry(
            right,
            textvariable=self.title_var,
            bg=COLORS["input_bg"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"],
            font=("Sans", 11, "bold"),
        ).pack(fill="x", padx=10, pady=(10, 6), ipady=5)

        self.content_text = tk.Text(
            right,
            bg=COLORS["input_bg"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"],
            font=("Sans", 10),
            wrap="word",
            padx=8,
            pady=8,
        )
        self.content_text.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        btns = tk.Frame(self, bg=COLORS["bg"])
        btns.pack(fill="x", padx=16, pady=(0, 14))

        tk.Button(
            btns,
            text="Delete",
            command=self._on_delete,
            bg=COLORS["surface_alt"],
            fg=COLORS["record"],
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
        ).pack(side="left")

        tk.Button(
            btns,
            text="Close",
            command=self.destroy,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

        tk.Button(
            btns,
            text="Save Changes",
            command=self._on_save,
            bg=COLORS["success"],
            fg="#0b1410",
            relief="flat",
            font=("Sans", 10, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))

        tk.Button(
            btns,
            text="Turn into AI Prompt",
            command=self._on_send_to_editor,
            bg=COLORS["accent"],
            fg="#ffffff",
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))

        self._refresh_list()
        if self.entries:
            self.listbox.selection_set(0)
            self._load_entry(self.entries[0])

    def _refresh_list(self) -> None:
        self.entries = self.store.load()
        self.listbox.delete(0, "end")
        for entry in self.entries:
            self.listbox.insert("end", f"[{entry.timestamp}] {entry.title}")

    def _on_select(self, _event=None) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        self._load_entry(self.entries[sel[0]])

    def _load_entry(self, entry: NoteEntry) -> None:
        self._current_id = entry.id
        self.title_var.set(entry.title)
        self.content_text.delete("1.0", "end")
        self.content_text.insert("1.0", entry.content)

    def _on_new(self) -> None:
        self._current_id = None
        self.listbox.selection_clear(0, "end")
        self.title_var.set("")
        self.content_text.delete("1.0", "end")
        self.content_text.focus_set()

    def _on_save(self) -> None:
        content = self.content_text.get("1.0", "end").strip()
        if not content:
            return
        title = self.title_var.get().strip()
        if self._current_id:
            self.store.update(self._current_id, title, content)
        else:
            created = self.store.add(title, content)
            self._current_id = created.id
        self._refresh_list()
        self.parent.set_status("Note saved!", COLORS["success"])

    def _on_delete(self) -> None:
        if not self._current_id:
            return
        if messagebox.askyesno("Delete Note", "Delete this note?", parent=self):
            self.store.delete(self._current_id)
            self._current_id = None
            self.title_var.set("")
            self.content_text.delete("1.0", "end")
            self._refresh_list()

    def _on_send_to_editor(self) -> None:
        content = self.content_text.get("1.0", "end").strip()
        if not content:
            return
        self.parent.load_text_into_input(content)
        self.destroy()


class PromptSpeakApp(tk.Tk):
    """Main PromptSpeak desktop window supporting both voice and keyboard input."""

    def __init__(self) -> None:
        super().__init__()
        self.config_obj = AppConfig.load()
        self.history = HistoryStore()
        self.notes = NotesStore()
        self.recorder = AudioRecorder(on_level=self._on_audio_level)

        self._busy = False
        self._audio_level = 0.0
        self._rec_start_time = 0.0

        self.title(f"PromptSpeak v{__version__} — Voice & Text to AI Prompt")
        self.configure(bg=COLORS["bg"])
        self.geometry("1040x700")
        self.minsize(780, 560)

        self._configure_ttk_styles()
        self._build_ui()
        self._bind_shortcuts()
        self.refresh_header_state()
        self._tick_ui()

        if not self.config_obj.api_key:
            self.after(300, self._prompt_for_key_hint)

    def _configure_ttk_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "TCombobox",
            fieldbackground=COLORS["input_bg"],
            background=COLORS["surface_alt"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["text"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["border"],
            darkcolor=COLORS["border"],
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", COLORS["input_bg"])],
            foreground=[("readonly", COLORS["text"])],
        )

    def _build_ui(self) -> None:
        # Top Header Bar
        header = tk.Frame(self, bg=COLORS["surface"], height=56)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        left_hdr = tk.Frame(header, bg=COLORS["surface"])
        left_hdr.pack(side="left", padx=16)

        tk.Label(
            left_hdr,
            text="PromptSpeak",
            bg=COLORS["surface"],
            fg=COLORS["text"],
            font=("Sans", 16, "bold"),
        ).pack(side="left")

        self.model_badge = tk.Label(
            left_hdr,
            text=self.config_obj.model,
            bg=COLORS["surface_alt"],
            fg=COLORS["accent"],
            font=("Monospace", 9, "bold"),
            padx=8,
            pady=3,
        )
        self.model_badge.pack(side="left", padx=(12, 0))

        self.key_badge = tk.Label(
            left_hdr,
            text="",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Sans", 9),
        )
        self.key_badge.pack(side="left", padx=(10, 0))

        right_hdr = tk.Frame(header, bg=COLORS["surface"])
        right_hdr.pack(side="right", padx=16)

        tk.Button(
            right_hdr,
            text="Reset All",
            command=self._reset_all,
            bg=COLORS["surface_alt"],
            fg=COLORS["record"],
            activebackground=COLORS["border"],
            activeforeground=COLORS["record"],
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            right_hdr,
            text="Notes",
            command=self._open_notes,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            activebackground=COLORS["border"],
            activeforeground=COLORS["text"],
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            right_hdr,
            text="History",
            command=self._open_history,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            activebackground=COLORS["border"],
            activeforeground=COLORS["text"],
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            right_hdr,
            text="Settings",
            command=self._open_settings,
            bg=COLORS["accent"],
            fg="#ffffff",
            activebackground=COLORS["accent_hover"],
            activeforeground="#ffffff",
            relief="flat",
            font=("Sans", 10, "bold"),
            padx=12,
            pady=5,
            cursor="hand2",
        ).pack(side="left")

        # Controls Bar (Mode, Preset, Target AI, Auto-Copy)
        controls = tk.Frame(self, bg=COLORS["bg"])
        controls.pack(fill="x", padx=16, pady=(12, 6))

        tk.Label(
            controls,
            text="Mode:",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Sans", 10),
        ).pack(side="left")

        self.mode_var = tk.StringVar(value="AI Prompt")
        mode_box = ttk.Combobox(
            controls,
            textvariable=self.mode_var,
            values=["AI Prompt", "Quick Note"],
            state="readonly",
            width=12,
        )
        mode_box.pack(side="left", padx=(6, 14))
        mode_box.bind("<<ComboboxSelected>>", self._on_mode_changed)

        self.style_label = tk.Label(
            controls,
            text="Style:",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Sans", 10),
        )
        self.style_label.pack(side="left")

        self.preset_var = tk.StringVar(value=self.config_obj.preset)
        self.preset_box = ttk.Combobox(
            controls,
            textvariable=self.preset_var,
            values=list(PRESETS.keys()),
            state="readonly",
            width=20,
        )
        self.preset_box.pack(side="left", padx=(6, 16))
        self.preset_box.bind("<<ComboboxSelected>>", self._on_controls_changed)

        tk.Label(
            controls,
            text="Target AI:",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Sans", 10),
        ).pack(side="left")

        self.target_var = tk.StringVar(value=self.config_obj.target_ai)
        target_box = ttk.Combobox(
            controls,
            textvariable=self.target_var,
            values=TARGET_AIS,
            state="readonly",
            width=32,
        )
        target_box.pack(side="left", padx=(6, 16))
        target_box.bind("<<ComboboxSelected>>", self._on_controls_changed)

        self.auto_copy_var = tk.BooleanVar(value=self.config_obj.auto_copy)
        tk.Checkbutton(
            controls,
            text="Auto-copy prompt",
            variable=self.auto_copy_var,
            command=self._on_controls_changed,
            bg=COLORS["bg"],
            fg=COLORS["text"],
            selectcolor=COLORS["surface_alt"],
            activebackground=COLORS["bg"],
            activeforeground=COLORS["text"],
            font=("Sans", 10),
        ).pack(side="right")

        # Voice Recording Card
        rec_card = tk.Frame(
            self,
            bg=COLORS["surface"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        rec_card.pack(fill="x", padx=16, pady=(4, 12))

        rec_inner = tk.Frame(rec_card, bg=COLORS["surface"])
        rec_inner.pack(fill="x", padx=14, pady=12)

        self.record_btn = tk.Button(
            rec_inner,
            text="●  Start Recording  (F9)",
            command=self.toggle_recording,
            bg=COLORS["record"],
            fg="#ffffff",
            activebackground=COLORS["record_hover"],
            activeforeground="#ffffff",
            relief="flat",
            font=("Sans", 12, "bold"),
            padx=20,
            pady=10,
            cursor="hand2",
        )
        self.record_btn.pack(side="left")

        meter_col = tk.Frame(rec_inner, bg=COLORS["surface"])
        meter_col.pack(side="left", fill="x", expand=True, padx=(16, 12))

        meter_top = tk.Frame(meter_col, bg=COLORS["surface"])
        meter_top.pack(fill="x")

        self.status_label = tk.Label(
            meter_top,
            text="Ready — speak with F9 or type your thoughts below (Ctrl+Enter to generate).",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Sans", 10),
            anchor="w",
        )
        self.status_label.pack(side="left", fill="x", expand=True)

        self.timer_label = tk.Label(
            meter_top,
            text="00:00",
            bg=COLORS["surface"],
            fg=COLORS["text"],
            font=("Monospace", 11, "bold"),
        )
        self.timer_label.pack(side="right")

        self.meter_canvas = tk.Canvas(
            meter_col,
            height=12,
            bg=COLORS["input_bg"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        self.meter_canvas.pack(fill="x", pady=(6, 0))

        # Main Two-Pane Split (Left: Raw Speech/Keyboard Input, Right: Optimized AI Prompt)
        paned = tk.PanedWindow(
            self,
            orient="horizontal",
            bg=COLORS["bg"],
            sashwidth=8,
            sashrelief="flat",
        )
        paned.pack(fill="both", expand=True, padx=16, pady=(0, 10))

        # Left Pane: Input / Transcript
        left_pane = tk.Frame(paned, bg=COLORS["surface"])
        paned.add(left_pane, minsize=300, stretch="always")

        left_bar = tk.Frame(left_pane, bg=COLORS["surface"])
        left_bar.pack(fill="x", padx=12, pady=(10, 6))

        self.left_title_label = tk.Label(
            left_bar,
            text="Your Thoughts (Voice Transcript or Keyboard)",
            bg=COLORS["surface"],
            fg=COLORS["text"],
            font=("Sans", 11, "bold"),
        )
        self.left_title_label.pack(side="left")

        tk.Button(
            left_bar,
            text="Clear",
            command=self._clear_input,
            bg=COLORS["surface_alt"],
            fg=COLORS["muted"],
            activebackground=COLORS["border"],
            activeforeground=COLORS["text"],
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
        ).pack(side="right")

        self.input_text = tk.Text(
            left_pane,
            bg=COLORS["input_bg"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"],
            font=("Sans", 11),
            wrap="word",
            padx=10,
            pady=10,
            undo=True,
        )
        self.input_text.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        left_footer = tk.Frame(left_pane, bg=COLORS["surface"])
        left_footer.pack(fill="x", padx=12, pady=(0, 10))

        tk.Label(
            left_footer,
            text="Tip: Type freely or edit your transcript, then press Ctrl+Enter.",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Sans", 9),
        ).pack(side="left")

        self.save_note_btn = tk.Button(
            left_footer,
            text="Save Note  (Ctrl+S)",
            command=self.save_quick_note,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            activebackground=COLORS["border"],
            activeforeground=COLORS["text"],
            relief="flat",
            font=("Sans", 10),
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.save_note_btn.pack(side="right", padx=(8, 0))

        self.generate_btn = tk.Button(
            left_footer,
            text="Generate Prompt  (Ctrl+Enter)",
            command=self.generate_from_text,
            bg=COLORS["accent"],
            fg="#ffffff",
            activebackground=COLORS["accent_hover"],
            activeforeground="#ffffff",
            relief="flat",
            font=("Sans", 10, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        )
        self.generate_btn.pack(side="right")

        # Right Pane: Optimized AI Prompt
        right_pane = tk.Frame(paned, bg=COLORS["surface"])
        paned.add(right_pane, minsize=340, stretch="always")

        right_bar = tk.Frame(right_pane, bg=COLORS["surface"])
        right_bar.pack(fill="x", padx=12, pady=(10, 6))

        self.right_title_label = tk.Label(
            right_bar,
            text="Optimized AI Prompt",
            bg=COLORS["surface"],
            fg=COLORS["success"],
            font=("Sans", 11, "bold"),
        )
        self.right_title_label.pack(side="left")

        self.copy_btn = tk.Button(
            right_bar,
            text="Copy Prompt  (Ctrl+Shift+C)",
            command=self.copy_current_prompt,
            bg=COLORS["success"],
            fg="#0b1410",
            activebackground="#5ae8aa",
            activeforeground="#0b1410",
            relief="flat",
            font=("Sans", 10, "bold"),
            padx=12,
            pady=4,
            cursor="hand2",
        )
        self.copy_btn.pack(side="right")

        self.clear_output_btn = tk.Button(
            right_bar,
            text="Clear Prompt",
            command=self._clear_output,
            bg=COLORS["surface_alt"],
            fg=COLORS["record"],
            activebackground=COLORS["border"],
            activeforeground=COLORS["record"],
            relief="flat",
            font=("Sans", 9, "bold"),
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.clear_output_btn.pack(side="right", padx=(0, 8))

        self.output_text = tk.Text(
            right_pane,
            bg=COLORS["input_bg"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["success"],
            font=("Sans", 11),
            wrap="word",
            padx=10,
            pady=10,
            undo=True,
        )
        self.output_text.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        # Free AI quick-launch utility bar (Freebuff + other free services)
        launch_bar = tk.Frame(right_pane, bg=COLORS["surface"])
        launch_bar.pack(fill="x", padx=12, pady=(0, 6))

        tk.Label(
            launch_bar,
            text="Copy & Open:",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Sans", 9),
        ).pack(side="left", padx=(0, 6))

        for svc_name, svc_url in FREE_SERVICES:
            tk.Button(
                launch_bar,
                text=svc_name,
                command=lambda u=svc_url, n=svc_name: self._copy_and_open_service(n, u),
                bg=COLORS["surface_alt"],
                fg=COLORS["text"],
                activebackground=COLORS["border"],
                activeforeground=COLORS["text"],
                relief="flat",
                font=("Sans", 8, "bold"),
                padx=8,
                pady=3,
                cursor="hand2",
            ).pack(side="left", padx=(0, 5))

        # Assumptions / Tweaks strip
        self.notes_label = tk.Label(
            right_pane,
            text="",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Sans", 9),
            justify="left",
            anchor="w",
            wraplength=420,
        )
        self.notes_label.pack(fill="x", padx=12, pady=(0, 10))

    def _bind_shortcuts(self) -> None:
        self.bind("<F9>", lambda _e: self.toggle_recording())
        self.bind("<Control-space>", lambda _e: self.toggle_recording())
        self.bind("<Control-Return>", lambda _e: self._shortcut_generate())
        self.bind("<Control-Shift-C>", lambda _e: self.copy_current_prompt())
        self.bind("<Control-Shift-c>", lambda _e: self.copy_current_prompt())
        self.bind("<Control-l>", lambda _e: self.input_text.focus_set())
        self.bind("<Control-L>", lambda _e: self.input_text.focus_set())
        self.bind("<Control-s>", lambda _e: self.save_quick_note())
        self.bind("<Control-S>", lambda _e: self.save_quick_note())

    def _shortcut_generate(self) -> str:
        self.generate_from_text()
        return "break"

    def _prompt_for_key_hint(self) -> None:
        self.set_status(
            "Welcome! Click Settings to add your free Gemini API key (aistudio.google.com).",
            COLORS["warning"],
        )

    def refresh_header_state(self) -> None:
        pkey = self.config_obj.provider
        meta = PROVIDERS.get(pkey, PROVIDERS["gemini"])
        self.model_badge.configure(text=f"{pkey}: {self.config_obj.model}")
        if not meta.get("requires_key", True):
            self.key_badge.configure(text="Free / no key needed", fg=COLORS["success"])
        elif self.config_obj.api_key:
            self.key_badge.configure(text="API key configured", fg=COLORS["success"])
        else:
            self.key_badge.configure(text="No API key set (or switch to Built-in Free)", fg=COLORS["warning"])

    def _copy_and_open_service(self, name: str, url: str) -> None:
        text = self.output_text.get("1.0", "end").strip()
        if text:
            self.copy_to_clipboard(text)
        webbrowser.open(url)
        self.set_status(f"Opened {name} (prompt copied to clipboard — just paste!).", COLORS["success"])

    def _on_mode_changed(self, _event=None) -> None:
        is_note = self.mode_var.get() == "Quick Note"
        if is_note:
            self.style_label.configure(text="Note Format:")
            self.preset_box.configure(values=["Smart Auto", "Bullet List", "To-Do Checklist", "Summary + Action Items"])
            self.preset_var.set("Smart Auto")
            self.left_title_label.configure(text="Raw Voice Memo or Rough Notes")
            self.right_title_label.configure(text="Organized Notes & Lists")
            self.generate_btn.configure(text="Organize Note  (Ctrl+Enter)")
            self.clear_output_btn.configure(text="Clear Note")
            self.copy_btn.configure(text="Copy Note  (Ctrl+Shift+C)")
        else:
            self.style_label.configure(text="Style:")
            self.preset_box.configure(values=list(PRESETS.keys()))
            self.preset_var.set(self.config_obj.preset)
            self.left_title_label.configure(text="Your Thoughts (Voice Transcript or Keyboard)")
            self.right_title_label.configure(text="Optimized AI Prompt")
            self.generate_btn.configure(text="Generate Prompt  (Ctrl+Enter)")
            self.clear_output_btn.configure(text="Clear Prompt")
            self.copy_btn.configure(text="Copy Prompt  (Ctrl+Shift+C)")

    def _on_controls_changed(self, _event=None) -> None:
        if self.mode_var.get() != "Quick Note":
            self.config_obj.preset = self.preset_var.get()
        self.config_obj.target_ai = self.target_var.get()
        self.config_obj.auto_copy = bool(self.auto_copy_var.get())
        self.config_obj.save()

    def set_status(self, message: str, color: str | None = None) -> None:
        self.status_label.configure(text=message, fg=color or COLORS["muted"])

    def _on_audio_level(self, level: float) -> None:
        self._audio_level = level

    def _tick_ui(self) -> None:
        # Update recording timer and live level meter
        if self.recorder.is_recording:
            elapsed = int(time.monotonic() - self._rec_start_time)
            mins, secs = divmod(elapsed, 60)
            self.timer_label.configure(text=f"{mins:02d}:{secs:02d}")
            level = self._audio_level
        else:
            level = 0.0

        self._draw_meter(level)
        self.after(50, self._tick_ui)

    def _draw_meter(self, level: float) -> None:
        c = self.meter_canvas
        w = max(1, c.winfo_width())
        h = max(1, c.winfo_height())
        c.delete("all")
        fill_w = int(w * max(0.0, min(1.0, level)))
        if fill_w > 0:
            if level > 0.85:
                bar_color = COLORS["record"]
            elif level > 0.55:
                bar_color = COLORS["warning"]
            else:
                bar_color = COLORS["success"]
            c.create_rectangle(0, 0, fill_w, h, fill=bar_color, width=0)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.generate_btn.configure(state=state)
        if not self.recorder.is_recording:
            self.record_btn.configure(state=state)

    def toggle_recording(self) -> None:
        if self._busy:
            return
        if not self.recorder.is_recording:
            self._start_recording()
        else:
            self._stop_recording_and_process()

    def _start_recording(self) -> None:
        meta = PROVIDERS.get(self.config_obj.provider, PROVIDERS["gemini"])
        if meta.get("requires_key", True) and not self.config_obj.api_key:
            self._open_settings()
            return
        try:
            self.recorder.start(device=self.config_obj.input_device)
        except Exception as exc:
            self.set_status(f"Mic error: {exc}", COLORS["record"])
            messagebox.showerror("Microphone Error", str(exc), parent=self)
            return

        self._rec_start_time = time.monotonic()
        self.timer_label.configure(text="00:00", fg=COLORS["record"])
        self.record_btn.configure(
            text="■  Stop & Generate  (F9)",
            bg=COLORS["warning"],
            fg="#11131a",
            activebackground="#f7c868",
            activeforeground="#11131a",
        )
        self.set_status("Listening... speak naturally, then press F9 or Stop.", COLORS["success"])

    def _stop_recording_and_process(self) -> None:
        self.record_btn.configure(
            text="●  Start Recording  (F9)",
            bg=COLORS["record"],
            fg="#ffffff",
            activebackground=COLORS["record_hover"],
            activeforeground="#ffffff",
        )
        self.timer_label.configure(fg=COLORS["text"])

        try:
            wav_bytes = self.recorder.stop()
        except Exception as exc:
            self.set_status(str(exc), COLORS["warning"])
            return

        self._set_busy(True)
        self.set_status(f"Sending voice to {self.config_obj.model}...", COLORS["accent"])

        preset = self.preset_var.get()
        target_ai = self.target_var.get()
        mode = self.mode_var.get()
        provider = self.config_obj.provider
        api_key = self.config_obj.api_key
        model = self.config_obj.model
        custom = self.config_obj.custom_instructions
        base_url = self.config_obj.custom_base_url

        def worker() -> None:
            try:
                result = generate_prompt_from_audio(
                    provider=provider,
                    api_key=api_key,
                    model=model,
                    audio_bytes=wav_bytes,
                    preset=preset,
                    target_ai=target_ai,
                    custom_instructions=custom,
                    custom_base_url=base_url,
                    mode=mode,
                )
                if mode == "Quick Note":
                    self.after(0, lambda: self._on_note_audio_success(result))
                else:
                    self.after(0, lambda: self._on_generation_success(result, preset, target_ai))
            except Exception as exc:
                self.after(0, lambda: self._on_generation_error(exc))

        threading.Thread(target=worker, daemon=True).start()

    def generate_from_text(self) -> None:
        if self._busy or self.recorder.is_recording:
            return
        meta = PROVIDERS.get(self.config_obj.provider, PROVIDERS["gemini"])
        if meta.get("requires_key", True) and not self.config_obj.api_key:
            self._open_settings()
            return

        raw_text = self.input_text.get("1.0", "end").strip()
        if not raw_text:
            self.set_status("Type your thoughts on the left or press F9 to speak first.", COLORS["warning"])
            self.input_text.focus_set()
            return

        self._set_busy(True)
        is_note = self.mode_var.get() == "Quick Note"
        self.set_status(
            f"Organizing your notes & lists with {self.config_obj.provider}..."
            if is_note
            else f"Polishing your prompt with {self.config_obj.provider}/{self.config_obj.model}...",
            COLORS["accent"],
        )

        preset = self.preset_var.get()
        target_ai = self.target_var.get()
        provider = self.config_obj.provider
        api_key = self.config_obj.api_key
        model = self.config_obj.model
        custom = self.config_obj.custom_instructions
        base_url = self.config_obj.custom_base_url

        def worker() -> None:
            try:
                if is_note:
                    result = generate_note_from_text(
                        provider=provider,
                        api_key=api_key,
                        model=model,
                        raw_text=raw_text,
                        note_style=preset,
                        custom_base_url=base_url,
                    )
                    self.after(0, lambda: self._on_note_audio_success(result))
                else:
                    result = generate_prompt_from_text(
                        provider=provider,
                        api_key=api_key,
                        model=model,
                        raw_text=raw_text,
                        preset=preset,
                        target_ai=target_ai,
                        custom_instructions=custom,
                        custom_base_url=base_url,
                    )
                    self.after(0, lambda: self._on_generation_success(result, preset, target_ai))
            except Exception as exc:
                self.after(0, lambda: self._on_generation_error(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_generation_success(self, result: PromptResult, preset: str, target_ai: str) -> None:
        self._set_busy(False)
        self.load_result(result)
        self.history.add(
            title=result.title,
            preset=preset,
            target_ai=target_ai,
            transcript=result.transcript,
            prompt=result.prompt,
            assumptions=result.assumptions,
        )
        if self.auto_copy_var.get() and result.prompt:
            self.copy_to_clipboard(result.prompt)
            self.set_status(f"Done — \"{result.title}\" copied to clipboard!", COLORS["success"])
        else:
            self.set_status(f"Done — \"{result.title}\" is ready to copy.", COLORS["success"])

    def _on_generation_error(self, exc: Exception) -> None:
        self._set_busy(False)
        msg = str(exc)
        self.set_status(msg, COLORS["record"])
        if isinstance(exc, GeminiError):
            messagebox.showerror("Gemini Error", msg, parent=self)

    def load_result(self, result: PromptResult) -> None:
        if result.transcript:
            self.input_text.delete("1.0", "end")
            self.input_text.insert("1.0", result.transcript)
        self.output_text.delete("1.0", "end")
        self.output_text.insert("1.0", result.prompt)

        if result.assumptions:
            bullets = "  •  ".join(result.assumptions)
            self.notes_label.configure(text=f"Notes / tweaks: {bullets}")
        else:
            self.notes_label.configure(text="")

    def copy_to_clipboard(self, text: str) -> None:
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update()
        orig = "Copy Prompt  (Ctrl+Shift+C)"
        self.copy_btn.configure(text="Copied!")
        self.after(1600, lambda: self.copy_btn.configure(text=orig))

    def copy_current_prompt(self) -> None:
        text = self.output_text.get("1.0", "end").strip()
        if not text:
            self.set_status("Nothing to copy yet.", COLORS["warning"])
            return
        self.copy_to_clipboard(text)
        self.set_status("Prompt copied to clipboard!", COLORS["success"])

    def _clear_input(self) -> None:
        self.input_text.delete("1.0", "end")
        self.input_text.focus_set()

    def _clear_output(self) -> None:
        self.output_text.delete("1.0", "end")
        self.notes_label.configure(text="")
        self.set_status(
            "Organized Notes & Lists cleared." if self.mode_var.get() == "Quick Note" else "Optimized AI Prompt cleared.",
            COLORS["muted"],
        )

    def _reset_all(self) -> None:
        self.input_text.delete("1.0", "end")
        self.output_text.delete("1.0", "end")
        self.notes_label.configure(text="")
        self.timer_label.configure(text="00:00")
        self.input_text.focus_set()
        self.set_status("Workspace reset — ready for a fresh prompt or note.", COLORS["muted"])

    def _on_note_audio_success(self, result: PromptResult) -> None:
        self._set_busy(False)
        self.load_result(result)
        note_body = result.prompt or result.transcript
        saved = self.notes.add(result.title, note_body)
        if self.auto_copy_var.get() and note_body:
            self.copy_to_clipboard(note_body)
            self.set_status(f"Note saved & copied — \"{saved.title}\"", COLORS["success"])
        else:
            self.set_status(f"Note saved — \"{saved.title}\"", COLORS["success"])

    def save_quick_note(self) -> None:
        """Save typed or transcribed text directly as a local note (works offline)."""
        raw_text = self.input_text.get("1.0", "end").strip()
        if not raw_text:
            self.set_status("Type or record a note first.", COLORS["warning"])
            self.input_text.focus_set()
            return
        saved = self.notes.add("", raw_text)
        self.set_status(f"Saved note locally: \"{saved.title}\"", COLORS["success"])

    def load_text_into_input(self, text: str) -> None:
        self.mode_var.set("AI Prompt")
        self.input_text.delete("1.0", "end")
        self.input_text.insert("1.0", text)
        self.input_text.focus_set()
        self.set_status("Note loaded — press Ctrl+Enter to turn it into an AI prompt.", COLORS["accent"])

    def _open_notes(self) -> None:
        NotesDialog(self, self.notes)

    def _open_settings(self) -> None:
        SettingsDialog(self, self.config_obj)

    def _open_history(self) -> None:
        HistoryDialog(self, self.history)


def main() -> None:
    app = PromptSpeakApp()
    app.mainloop()
