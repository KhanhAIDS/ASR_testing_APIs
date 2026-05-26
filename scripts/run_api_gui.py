"""Tkinter entrypoint for ASR API testing."""

from __future__ import annotations

import logging
import os
import queue
import signal
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from scripts.api_test_engine import (
    API_TYPE_BATCH,
    API_TYPE_SYNC,
    API_TYPE_STREAMING,
    API_TYPE_YOUTUBE,
    DEFAULT_BASE_URL,
    DEFAULT_CONCURRENCY,
    DEFAULT_MAX_WAIT_SEC,
    DEFAULT_POLL_INTERVAL_SEC,
    DEFAULT_TIMEOUT_SEC,
    MASTER_ERROR_LOG_PATH,
    MASTER_REPORT_PATH,
    MasterEngine,
    MasterReportWriter,
    TEST_MODE_PARALLEL,
    _clean_previous_reports,
    _load_env_or_default,
    _parse_bool,
)
from scripts.test_models_and_reports import DATASET_MATRIX, DEFAULT_OUTPUT_DIR, DEFAULT_DATASET_KEYS

logger = logging.getLogger(__name__)


class MasterGuiApp:
    def __init__(self) -> None:
        _clean_previous_reports(DEFAULT_OUTPUT_DIR)

        self.root = tk.Tk()
        self.root.title("ASR Master GUI")
        self.root.geometry("1280x1020")
        self.root.minsize(1100, 860)
        self.log_queue: "queue.Queue[str]" = queue.Queue()
        self.ui_event_queue: "queue.Queue[tuple[str, Dict[str, Any]]]" = queue.Queue()
        self.stop_event = threading.Event()
        self.runner_thread: Optional[threading.Thread] = None
        self.widget_rows: Dict[str, Any] = {}
        self.preview_window: Optional[tk.Toplevel] = None
        self.preview_window_box: Optional[scrolledtext.ScrolledText] = None
        self.log_window: Optional[tk.Toplevel] = None
        self.log_window_box: Optional[scrolledtext.ScrolledText] = None

        self._build_ui()
        self.root.after(100, self._pump_queues)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        signal.signal(signal.SIGINT, self._on_sigint)

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill="both", expand=True)

        title = ttk.Label(container, text="ASR Master Test Control Panel", font=("Segoe UI", 16, "bold"))
        title.pack(anchor="w")
        subtitle = ttk.Label(
            container,
            text="Batch và Streaming được điều khiển từ một giao diện duy nhất. Baseline tuần tự = đặt Concurrency Level = 1.",
        )
        subtitle.pack(anchor="w", pady=(2, 12))

        form = ttk.Frame(container)
        form.pack(fill="x")
        form.columnconfigure(1, weight=1)

        self.api_type_var = tk.StringVar(value=API_TYPE_BATCH)
        self.dataset_var = tk.StringVar(value="all")
        self.csv_var = tk.StringVar(value="")
        self.default_stream_language = _load_env_or_default("ASR_STREAM_LANGUAGE", "vi") or "vi"
        self.stream_source_var = tk.StringVar(value="microphone")
        self.stream_language_var = tk.StringVar(value=self.default_stream_language)
        self.youtube_url_var = tk.StringVar(value="")
        self.youtube_language_var = tk.StringVar(value=self.default_stream_language)
        self.max_samples_var = tk.StringVar(value="")
        self.concurrency_var = tk.StringVar(value=str(DEFAULT_CONCURRENCY))
        self.timeout_var = tk.StringVar(value=str(DEFAULT_TIMEOUT_SEC))
        self.poll_interval_var = tk.StringVar(value=str(DEFAULT_POLL_INTERVAL_SEC))
        self.max_wait_var = tk.StringVar(value=str(DEFAULT_MAX_WAIT_SEC))
        self.base_url_var = tk.StringVar(value=_load_env_or_default("ASR_BASE_URL", DEFAULT_BASE_URL))
        self.jwt_var = tk.StringVar(value=os.getenv("ASR_JWT_TOKEN", ""))
        self.verify_tls_var = tk.BooleanVar(value=_parse_bool(os.getenv("VERIFY_TLS"), False))
        self.delete_jobs_var = tk.BooleanVar(value=_parse_bool(os.getenv("ASR_DELETE_JOBS_AFTER_RUN"), False))
        self.diarization_var = tk.BooleanVar(value=False)

        self.mode_defaults = self._build_mode_defaults()

        row = 0
        self._add_combo_row(
            form,
            row,
            "API Processing Type",
            self.api_type_var,
            [API_TYPE_BATCH, API_TYPE_SYNC, API_TYPE_STREAMING, API_TYPE_YOUTUBE],
            self._on_api_type_changed,
        )
        row += 1
        self._add_combo_row(form, row, "Dataset Selection", self.dataset_var, ["all", *DEFAULT_DATASET_KEYS], self._on_dataset_changed)
        row += 1
        self._add_entry_row(form, row, "CSV input path", self.csv_var, browse=True)
        row += 1
        self._add_combo_row(form, row, "Streaming input source", self.stream_source_var, ["microphone"], self._on_stream_source_changed)
        row += 1
        self._add_combo_row(form, row, "Streaming language", self.stream_language_var, ["vi", "en"], self._on_stream_language_changed)
        row += 1
        self._add_entry_row(form, row, "YouTube URL", self.youtube_url_var)
        row += 1
        self._add_combo_row(form, row, "YouTube language", self.youtube_language_var, ["vi", "en"], self._on_youtube_language_changed)
        row += 1
        self._add_entry_row(form, row, "Max Samples Limit", self.max_samples_var)
        row += 1
        self._add_entry_row(form, row, "Concurrency Level", self.concurrency_var)
        row += 1
        self._add_entry_row(form, row, "Request Timeout (sec)", self.timeout_var)
        row += 1
        self._add_entry_row(form, row, "Poll Interval (sec)", self.poll_interval_var)
        row += 1
        self._add_entry_row(form, row, "Max Wait Per Job (sec)", self.max_wait_var)
        row += 1
        self._add_entry_row(form, row, "Base URL", self.base_url_var)
        row += 1
        self._add_entry_row(form, row, "JWT token", self.jwt_var, show="*")
        row += 1

        extra_row = ttk.Frame(form)
        extra_row.grid(row=row, column=0, columnspan=3, sticky="we", pady=4)
        ttk.Checkbutton(extra_row, text="Verify TLS", variable=self.verify_tls_var).pack(side="left")
        ttk.Checkbutton(extra_row, text="Delete Jobs After Run", variable=self.delete_jobs_var).pack(side="left", padx=(16, 0))
        ttk.Checkbutton(extra_row, text="Enable Diarization", variable=self.diarization_var).pack(side="left", padx=(16, 0))

        actions = ttk.Frame(container)
        actions.pack(fill="x", pady=(12, 8))

        self.run_button = ttk.Button(actions, text="Run", command=self._start_run)
        self.run_button.pack(side="left")

        self.stop_button = ttk.Button(actions, text="Stop", command=self._request_stop, state="disabled")
        self.stop_button.pack(side="left", padx=(8, 0))

        self.clear_button = ttk.Button(actions, text="Clear Log", command=self._clear_log)
        self.clear_button.pack(side="left", padx=(8, 0))

        self.preview_button = ttk.Button(actions, text="Open Preview Window", command=self._open_preview_window)
        self.preview_button.pack(side="left", padx=(8, 0))

        self.log_button = ttk.Button(actions, text="Open Log Window", command=self._open_log_window)
        self.log_button.pack(side="left", padx=(8, 0))

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(container, textvariable=self.status_var).pack(anchor="w", pady=(0, 6))

        self.stream_progress_text_var = tk.StringVar(value="Streaming progress: idle")
        ttk.Label(container, textvariable=self.stream_progress_text_var).pack(anchor="w", pady=(0, 3))
        self.stream_progress_var = tk.DoubleVar(value=0.0)
        self.stream_progress_bar = ttk.Progressbar(container, maximum=100.0, variable=self.stream_progress_var)
        self.stream_progress_bar.pack(fill="x", pady=(0, 10))

        preview_frame = ttk.LabelFrame(container, text="Live Transcription Preview")
        preview_frame.pack(fill="x", pady=(0, 10))
        self.preview_box = scrolledtext.ScrolledText(preview_frame, height=12, wrap="word", font=("Consolas", 12))
        self.preview_box.pack(fill="both", expand=True)
        self.preview_box.insert("end", "Streaming preview will appear here.\n")
        self.preview_box.configure(state="disabled")

        self.log_box = scrolledtext.ScrolledText(container, height=28, wrap="word", font=("Consolas", 12))
        self.log_box.pack(fill="both", expand=True)
        self.log_box.insert("end", "Chon cau hinh va bam Run de bat dau.\n")
        self.log_box.configure(state="disabled")

        self._on_dataset_changed(None)
        self._on_api_type_changed(None)

    def _add_entry_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.StringVar,
        *,
        browse: bool = False,
        show: Optional[str] = None,
        browse_action: Optional[Callable[[], None]] = None,
    ) -> None:
        label_widget = ttk.Label(parent, text=label)
        label_widget.grid(row=row, column=0, sticky="w", pady=4, padx=(0, 12))
        entry = ttk.Entry(parent, textvariable=variable, show=show)
        entry.grid(row=row, column=1, sticky="we", pady=4)
        browse_button = None
        if browse:
            browse_button = ttk.Button(parent, text="Browse", command=browse_action or self._browse_csv)
            browse_button.grid(row=row, column=2, sticky="e", padx=(8, 0))
        self.widget_rows[label] = {"label": label_widget, "entry": entry, "browse": browse_button}

    def _add_combo_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.StringVar,
        values: Sequence[str],
        callback: Any,
    ) -> None:
        label_widget = ttk.Label(parent, text=label)
        label_widget.grid(row=row, column=0, sticky="w", pady=4, padx=(0, 12))
        combo = ttk.Combobox(parent, textvariable=variable, values=list(values), state="readonly")
        combo.grid(row=row, column=1, sticky="we", pady=4)
        combo.bind("<<ComboboxSelected>>", callback)
        self.widget_rows[label] = {"label": label_widget, "combo": combo}

    def _build_mode_defaults(self) -> Dict[str, Dict[str, Any]]:
        return {
            API_TYPE_BATCH: {
                "dataset": "all",
                "csv": "",
                "stream_source": "microphone",
                "stream_language": self.default_stream_language,
                "youtube_url": "",
                "youtube_language": self.default_stream_language,
                "max_samples": "",
                "concurrency": str(DEFAULT_CONCURRENCY),
                "timeout": str(DEFAULT_TIMEOUT_SEC),
                "poll_interval": str(DEFAULT_POLL_INTERVAL_SEC),
                "max_wait": str(DEFAULT_MAX_WAIT_SEC),
                "diarization": False,
            },
            API_TYPE_SYNC: {
                "dataset": "all",
                "csv": "",
                "stream_source": "microphone",
                "stream_language": self.default_stream_language,
                "youtube_url": "",
                "youtube_language": self.default_stream_language,
                "max_samples": "",
                "concurrency": str(DEFAULT_CONCURRENCY),
                "timeout": str(DEFAULT_TIMEOUT_SEC),
                "poll_interval": str(DEFAULT_POLL_INTERVAL_SEC),
                "max_wait": str(DEFAULT_MAX_WAIT_SEC),
                "diarization": False,
            },
            API_TYPE_STREAMING: {
                "dataset": "all",
                "csv": "",
                "stream_source": "microphone",
                "stream_language": self.default_stream_language,
                "youtube_url": "",
                "youtube_language": self.default_stream_language,
                "max_samples": "",
                "concurrency": "32",
                "timeout": str(DEFAULT_TIMEOUT_SEC),
                "poll_interval": str(DEFAULT_POLL_INTERVAL_SEC),
                "max_wait": str(DEFAULT_MAX_WAIT_SEC),
                "diarization": True,
            },
            API_TYPE_YOUTUBE: {
                "dataset": "all",
                "csv": "",
                "stream_source": "microphone",
                "stream_language": self.default_stream_language,
                "youtube_url": "",
                "youtube_language": self.default_stream_language,
                "max_samples": "",
                "concurrency": str(DEFAULT_CONCURRENCY),
                "timeout": str(DEFAULT_TIMEOUT_SEC),
                "poll_interval": str(DEFAULT_POLL_INTERVAL_SEC),
                "max_wait": str(DEFAULT_MAX_WAIT_SEC),
                "diarization": False,
            },
        }

    def _apply_mode_defaults(self, api_type: str) -> None:
        defaults = self.mode_defaults.get(api_type)
        if not defaults:
            return
        self.dataset_var.set(str(defaults["dataset"]))
        self.csv_var.set(str(defaults["csv"]))
        self.stream_source_var.set(str(defaults["stream_source"]))
        self.stream_language_var.set(str(defaults["stream_language"]))
        self.youtube_url_var.set(str(defaults["youtube_url"]))
        self.youtube_language_var.set(str(defaults["youtube_language"]))
        self.max_samples_var.set(str(defaults["max_samples"]))
        self.concurrency_var.set(str(defaults["concurrency"]))
        self.timeout_var.set(str(defaults["timeout"]))
        self.poll_interval_var.set(str(defaults["poll_interval"]))
        self.max_wait_var.set(str(defaults["max_wait"]))
        self.diarization_var.set(bool(defaults["diarization"]))

    def _browse_csv(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if selected:
            self.csv_var.set(selected)

    def _on_dataset_changed(self, _: Any) -> None:
        selection = self.dataset_var.get().strip()
        if selection == "all":
            self.csv_var.set("")
        elif selection in DATASET_MATRIX and not self.csv_var.get().strip():
            self.csv_var.set(str(DATASET_MATRIX[selection].csv_path))

    def _on_stream_language_changed(self, _: Any) -> None:
        pass

    def _on_stream_source_changed(self, _: Any) -> None:
        pass

    def _on_youtube_language_changed(self, _: Any) -> None:
        pass

    def _set_widget_state(self, label: str, state: str) -> None:
        row = self.widget_rows.get(label)
        if not row:
            return
        for widget in row.values():
            if widget is not None:
                try:
                    widget.configure(state=state)
                except Exception:
                    pass

    def _apply_api_type_state(self) -> None:
        api_type = self.api_type_var.get()
        is_streaming = api_type == API_TYPE_STREAMING
        is_sync = api_type == API_TYPE_SYNC
        is_youtube = api_type == API_TYPE_YOUTUBE
        # Default: batch mode enables dataset + polling controls.
        self._set_widget_state("Dataset Selection", "disabled" if (is_streaming or is_youtube) else "normal")
        self._set_widget_state("CSV input path", "disabled" if (is_streaming or is_youtube) else "normal")
        self._set_widget_state("Max Samples Limit", "disabled" if (is_streaming or is_youtube) else "normal")
        self._set_widget_state("Poll Interval (sec)", "disabled" if (is_streaming or is_sync) else "normal")
        self._set_widget_state("Max Wait Per Job (sec)", "disabled" if (is_streaming or is_sync) else "normal")

        # Streaming-only fields
        self._set_widget_state("Streaming input source", "normal" if is_streaming else "disabled")
        self._set_widget_state("Streaming language", "normal" if is_streaming else "disabled")

        # YouTube-only fields
        self._set_widget_state("YouTube URL", "normal" if is_youtube else "disabled")
        self._set_widget_state("YouTube language", "normal" if is_youtube else "disabled")

        # Concurrency remains editable in both modes.
        self._set_widget_state("Concurrency Level", "normal")
        self._set_widget_state("Request Timeout (sec)", "normal")
        self._set_widget_state("Base URL", "normal")
        self._set_widget_state("JWT token", "normal")

        if is_streaming:
            self.status_var.set("[STREAMING] Dataset/CSV/Max Samples/Polling bị khóa. Streaming lấy âm thanh từ mic; WER/DER không dùng.")
        elif is_youtube:
            self.status_var.set("[YOUTUBE] Dataset/CSV/Max Samples bị khóa. Nhập URL YouTube để transcribe.")
        elif is_sync:
            self.status_var.set("[SYNC REST] Dataset/CSV/Max Samples mở. Polling bị khóa (không dùng). Cấu hình model qua biến môi trường ASR_MODEL_ID.")
        else:
            self.status_var.set("[BATCH] Các trường cấu hình đã mở đầy đủ.")

    def _on_api_type_changed(self, _: Any) -> None:
        self._apply_mode_defaults(self.api_type_var.get())
        self._apply_api_type_state()
        self._on_dataset_changed(None)

    def _clear_log(self) -> None:
        self._set_text_widget(self.log_box, "")
        if self.log_window_box is not None:
            self._set_text_widget(self.log_window_box, "")
        self._clear_preview()
        self.stream_progress_var.set(0.0)
        self.stream_progress_text_var.set("Streaming progress: idle")
        self.status_var.set("Ready")
        self._set_progress_mode(indeterminate=False)

    def _clear_preview(self) -> None:
        placeholder = "Streaming preview will appear here.\n"
        self._set_text_widget(self.preview_box, placeholder)
        if self.preview_window_box is not None:
            self._set_text_widget(self.preview_window_box, placeholder)

    def _set_preview_text(self, text: str) -> None:
        self._set_text_widget(self.preview_box, text.rstrip() + "\n")
        if self.preview_window_box is not None:
            self._set_text_widget(self.preview_window_box, text.rstrip() + "\n")

    def _append_preview_text(self, text: str) -> None:
        self._append_text_widget(self.preview_box, text.rstrip() + "\n")
        if self.preview_window_box is not None:
            self._append_text_widget(self.preview_window_box, text.rstrip() + "\n")

    def _append_log(self, message: str) -> None:
        self._append_text_widget(self.log_box, message.rstrip() + "\n")
        if self.log_window_box is not None:
            self._append_text_widget(self.log_window_box, message.rstrip() + "\n")
        check_message = message
        if len(message) > 10 and message.startswith("[") and message[3] == ":" and message[6] == ":" and message[9] == "]":
            check_message = message[11:] if len(message) > 11 else ""

        if check_message.startswith("[SAMPLE ") or check_message.startswith("[SUBMIT-OK") or check_message.startswith("[POLLING") or check_message.startswith("[COMPLETED]"):
            self.status_var.set(check_message)
        elif check_message.startswith("[WS-CONNECT]") or check_message.startswith("[WS-PROGRESS]") or check_message.startswith("[WS-SEGMENT-FINAL]"):
            self.status_var.set(check_message)
        elif check_message.startswith("[DONE]") or check_message.startswith("[HEALTH]"):
            self.status_var.set(check_message)

    @staticmethod
    def _set_text_widget(widget: scrolledtext.ScrolledText, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.see("end")
        widget.configure(state="disabled")

    @staticmethod
    def _append_text_widget(widget: scrolledtext.ScrolledText, text: str) -> None:
        widget.configure(state="normal")
        widget.insert("end", text)
        widget.see("end")
        widget.configure(state="disabled")

    def _set_progress_mode(self, *, indeterminate: bool) -> None:
        current_mode = str(self.stream_progress_bar.cget("mode"))
        if indeterminate and current_mode != "indeterminate":
            self.stream_progress_bar.configure(mode="indeterminate")
            self.stream_progress_bar.start(10)
        elif not indeterminate and current_mode != "determinate":
            self.stream_progress_bar.stop()
            self.stream_progress_bar.configure(mode="determinate")

    @staticmethod
    def _format_segment_timestamp(start: Any, end: Any) -> str:
        def to_seconds(value: Any) -> Optional[float]:
            try:
                return float(value)
            except Exception:
                return None

        start_sec = to_seconds(start)
        end_sec = to_seconds(end)
        if start_sec is None and end_sec is None:
            return ""

        def format_one(seconds: Optional[float]) -> str:
            if seconds is None:
                return ""
            if seconds < 0:
                seconds = 0.0
            minutes, sec = divmod(seconds, 60.0)
            hours, minutes = divmod(minutes, 60.0)
            return f"{int(hours):02d}:{int(minutes):02d}:{sec:06.3f}"

        start_text = format_one(start_sec)
        end_text = format_one(end_sec)
        if start_text and end_text:
            return f"{start_text}-{end_text}"
        return start_text or end_text

    def _open_preview_window(self) -> None:
        if self.preview_window is not None and self.preview_window.winfo_exists():
            self.preview_window.lift()
            return
        window = tk.Toplevel(self.root)
        window.title("Live Transcription Preview")
        window.geometry("980x640")
        box = scrolledtext.ScrolledText(window, wrap="word", font=("Consolas", 12))
        box.pack(fill="both", expand=True)
        box.insert("end", self.preview_box.get("1.0", "end"))
        box.configure(state="disabled")

        def on_close() -> None:
            self.preview_window = None
            self.preview_window_box = None
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", on_close)
        self.preview_window = window
        self.preview_window_box = box

    def _open_log_window(self) -> None:
        if self.log_window is not None and self.log_window.winfo_exists():
            self.log_window.lift()
            return
        window = tk.Toplevel(self.root)
        window.title("Master Run Log")
        window.geometry("980x640")
        box = scrolledtext.ScrolledText(window, wrap="word", font=("Consolas", 12))
        box.pack(fill="both", expand=True)
        box.insert("end", self.log_box.get("1.0", "end"))
        box.configure(state="disabled")

        def on_close() -> None:
            self.log_window = None
            self.log_window_box = None
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", on_close)
        self.log_window = window
        self.log_window_box = box

    def _handle_ui_event(self, kind: str, payload: Dict[str, Any]) -> None:
        if kind == "progress":
            indeterminate = bool(payload.get("indeterminate"))
            if indeterminate:
                self._set_progress_mode(indeterminate=True)
                self.stream_progress_text_var.set(str(payload.get("text", "Streaming progress")))
                self.status_var.set(str(payload.get("text", self.status_var.get())))
            else:
                self._set_progress_mode(indeterminate=False)
                total_chunks = max(1, int(payload.get("total_chunks", 1)))
                sent_chunks = max(0, int(payload.get("sent_chunks", 0)))
                percent = min(100.0, max(0.0, (sent_chunks / total_chunks) * 100.0))
                self.stream_progress_var.set(percent)
                self.stream_progress_text_var.set(str(payload.get("text", "Streaming progress")))
                self.status_var.set(str(payload.get("text", self.status_var.get())))
        elif kind == "preview":
            preview_text = str(payload.get("text", ""))
            if preview_text:
                self._append_preview_text(f"[INTERIM] {preview_text}")
        elif kind == "segment":
            speaker = str(payload.get("speaker", "speaker_A"))
            text = str(payload.get("text", ""))
            segment = payload.get("segment") or {}
            start = payload.get("start", segment.get("start"))
            end = payload.get("end", segment.get("end"))
            timestamp = self._format_segment_timestamp(start, end)
            prefix = f"[{timestamp}] " if timestamp else ""
            self._append_preview_text(f"{prefix}{speaker}: {text}")
        elif kind == "status":
            self.status_var.set(str(payload.get("text", self.status_var.get())))
        elif kind == "reset":
            self.stream_progress_var.set(0.0)
            self.stream_progress_text_var.set("Streaming progress: idle")
            self._set_progress_mode(indeterminate=False)
            self._clear_preview()

    def _pump_queues(self) -> None:
        try:
            while True:
                message = self.log_queue.get_nowait()
                self._append_log(message)
        except queue.Empty:
            pass

        try:
            while True:
                kind, payload = self.ui_event_queue.get_nowait()
                self._handle_ui_event(kind, payload)
        except queue.Empty:
            pass

        self.root.after(100, self._pump_queues)

    def _log(self, message: str) -> None:
        self.log_queue.put(message)

    def _emit_ui_event(self, kind: str, payload: Dict[str, Any]) -> None:
        self.ui_event_queue.put((kind, payload))

    def _set_running(self, running: bool) -> None:
        self.run_button.configure(state="disabled" if running else "normal")
        self.stop_button.configure(state="normal" if running else "disabled")

    def _validate_inputs(self) -> Dict[str, Any]:
        api_type = self.api_type_var.get().strip()
        dataset_selection = self.dataset_var.get().strip()

        if api_type not in {API_TYPE_BATCH, API_TYPE_STREAMING, API_TYPE_SYNC, API_TYPE_YOUTUBE}:
            raise ValueError("API processing type khong hop le")
        if api_type not in {API_TYPE_STREAMING, API_TYPE_YOUTUBE} and dataset_selection not in {"all", *DEFAULT_DATASET_KEYS}:
            raise ValueError("Dataset selection khong hop le")

        csv_value = self.csv_var.get().strip()
        stream_source_value = self.stream_source_var.get().strip() or "microphone"
        stream_language_value = self.stream_language_var.get().strip() or "vi"
        youtube_url_value = self.youtube_url_var.get().strip()
        youtube_language_value = self.youtube_language_var.get().strip() or self.default_stream_language
        max_samples_text = self.max_samples_var.get().strip()
        max_samples: Optional[int] = None
        diarization_enabled = bool(self.diarization_var.get())

        concurrency = int(self.concurrency_var.get().strip())
        if concurrency < 1:
            raise ValueError("Concurrency phai lon hon 0")

        timeout_sec = int(self.timeout_var.get().strip())
        poll_interval_sec = int(self.poll_interval_var.get().strip())
        max_wait_sec = int(self.max_wait_var.get().strip())
        if timeout_sec < 1:
            raise ValueError("Timeout phai > 0")

        base_url = self.base_url_var.get().strip()
        if not base_url:
            raise ValueError("Base URL khong duoc de trong")

        dataset_configs = []
        streaming_file: Optional[Path] = None
        if api_type == API_TYPE_STREAMING:
            if stream_source_value != "microphone":
                raise ValueError("Streaming input source phai la microphone")
            dataset_selection = "streaming_microphone"
            max_samples = None
        elif api_type == API_TYPE_YOUTUBE:
            if not youtube_url_value:
                raise ValueError("YouTube URL khong duoc de trong")
            dataset_selection = "youtube_url"
            max_samples = None
        else:
            if max_samples_text:
                max_samples = int(max_samples_text)
                if max_samples < 1:
                    raise ValueError("Max samples phai >= 1")
            if dataset_selection == "all":
                dataset_configs = [DATASET_MATRIX[key] for key in DEFAULT_DATASET_KEYS]
            else:
                dataset_config = DATASET_MATRIX[dataset_selection]
                if csv_value:
                    csv_path = Path(csv_value).expanduser()
                    if not csv_path.is_absolute():
                        csv_path = csv_path.resolve()
                    if not csv_path.exists():
                        raise FileNotFoundError(f"CSV input not found: {csv_path}")
                    dataset_config = replace(dataset_config, csv_path=csv_path)
                dataset_configs = [dataset_config]

        if api_type in {API_TYPE_BATCH, API_TYPE_YOUTUBE}:
            if poll_interval_sec < 1 or max_wait_sec < 1:
                raise ValueError("Poll/Max wait phai > 0")

        jwt_token = self.jwt_var.get().strip()
        verify_tls = bool(self.verify_tls_var.get())
        return {
            "api_type": api_type,
            "dataset_configs": dataset_configs,
            "dataset_selection": dataset_selection,
            "max_samples": max_samples,
            "concurrency": concurrency,
            "timeout_sec": timeout_sec,
            "poll_interval_sec": poll_interval_sec,
            "max_wait_sec": max_wait_sec,
            "base_url": base_url,
            "jwt_token": jwt_token,
            "verify_tls": verify_tls,
            "delete_jobs_after_run": bool(self.delete_jobs_var.get()),
            "streaming_file": streaming_file,
            "streaming_language": stream_language_value,
            "streaming_source": stream_source_value,
            "diarization_enabled": diarization_enabled,
            "youtube_url": youtube_url_value,
            "youtube_language": youtube_language_value,
        }

    def _start_run(self) -> None:
        if self.runner_thread and self.runner_thread.is_alive():
            messagebox.showinfo("ASR Master GUI", "Run dang duoc thuc thi")
            return

        try:
            config = self._validate_inputs()
        except Exception as exc:
            messagebox.showerror("Invalid configuration", str(exc))
            return

        _clean_previous_reports(DEFAULT_OUTPUT_DIR)

        self.stop_event.clear()
        self._set_running(True)
        self.status_var.set("Running")
        self._emit_ui_event("reset", {})

        self._log("[CONFIG] ===== MASTER RUN CONFIG =====")
        self._log(f"[CONFIG] api_type={config['api_type']}")
        if config["api_type"] == API_TYPE_STREAMING:
            self._log(f"[CONFIG] streaming_source={config['streaming_source']}")
            self._log(f"[CONFIG] streaming_language={config['streaming_language']}")
            self._log(f"[CONFIG] diarization_enabled={config['diarization_enabled']}")
        elif config["api_type"] == API_TYPE_YOUTUBE:
            self._log(f"[CONFIG] youtube_url={config['youtube_url']}")
            self._log(f"[CONFIG] youtube_language={config['youtube_language']}")
            self._log(f"[CONFIG] diarization_enabled={config['diarization_enabled']}")
        else:
            self._log(f"[CONFIG] dataset_selection={config['dataset_selection']}")
            self._log(f"[CONFIG] diarization_enabled={config['diarization_enabled']}")
        self._log(f"[CONFIG] concurrency={config['concurrency']} timeout={config['timeout_sec']}s poll={config['poll_interval_sec']}s max_wait={config['max_wait_sec']}s")
        self._log(f"[CONFIG] max_samples={config['max_samples'] if config['max_samples'] is not None else 'all'}")
        self._log(f"[OUTPUT] report={MASTER_REPORT_PATH}")
        self._log(f"[OUTPUT] error_log={MASTER_ERROR_LOG_PATH}")

        def worker() -> None:
            try:
                report_writer = MasterReportWriter(MASTER_REPORT_PATH, MASTER_ERROR_LOG_PATH)
                engine = MasterEngine(
                    base_url=config["base_url"],
                    jwt_token=config["jwt_token"],
                    verify_tls=config["verify_tls"],
                    request_timeout_sec=config["timeout_sec"],
                    poll_interval_sec=config["poll_interval_sec"],
                    max_wait_sec=config["max_wait_sec"],
                    concurrency=config["concurrency"],
                    delete_jobs_after_run=config["delete_jobs_after_run"],
                    report_writer=report_writer,
                    log_sink=self._log,
                    ui_event_sink=self._emit_ui_event,
                )
                state = engine.run(
                    mode=TEST_MODE_PARALLEL,
                    api_processing_type=config["api_type"],
                    dataset_configs=config["dataset_configs"],
                    max_samples=config["max_samples"],
                    stop_event=self.stop_event,
                    streaming_file=config["streaming_file"],
                    streaming_language=config["streaming_language"],
                    streaming_source=config["streaming_source"],
                    diarization_enabled=config["diarization_enabled"],
                    youtube_url=config["youtube_url"],
                    youtube_language=config["youtube_language"],
                )
                summary = state.summary()
                self._log("")
                self._log("[DONE] Master run finished")
                self._log(f"[DONE] succeeded={summary['succeeded_samples']} failed={summary['failed_samples']} interrupted={summary['interrupted']}")
            except KeyboardInterrupt:
                self.stop_event.set()
                self._log("[INTERRUPTED] KeyboardInterrupt received")
            except Exception as exc:
                logger.exception("Master run failed")
                self._log(f"[ERROR] {exc}")
            finally:
                self.root.after(0, lambda: self._set_running(False))
                self.root.after(0, lambda: self.status_var.set("Ready"))

        self.runner_thread = threading.Thread(target=worker, daemon=True)
        self.runner_thread.start()

    def _request_stop(self) -> None:
        self.stop_event.set()
        self._log("[STOP] Stop requested. He thong se dung an toan sau chu ky request hien tai.")

    def _on_close(self) -> None:
        self.stop_event.set()
        if self.runner_thread and self.runner_thread.is_alive():
            self._log("[CLOSE] Dang cho thread nen ket thuc...")
            self.root.after(250, self._check_close)
            return
        self.root.destroy()

    def _check_close(self) -> None:
        if self.runner_thread and self.runner_thread.is_alive():
            self.root.after(250, self._check_close)
            return
        self.root.destroy()

    def _on_sigint(self, *_: Any) -> None:
        self.stop_event.set()
        self._log("[SIGNAL] SIGINT received")

    def run(self) -> None:
        self.root.mainloop()


def configure_console_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")


def main() -> int:
    configure_console_logging()
    app = MasterGuiApp()
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
