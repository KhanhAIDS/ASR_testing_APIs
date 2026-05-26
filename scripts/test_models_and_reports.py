"""Shared data models, dataset config, loaders, and report writing."""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports"
MASTER_REPORT_PATH = DEFAULT_OUTPUT_DIR / "master_test_report.md"
MASTER_ERROR_LOG_PATH = DEFAULT_OUTPUT_DIR / "master_dev_error.log"

DEFAULT_HEALTH_ENDPOINT = "/healthz"
DEFAULT_PIPELINE_CONFIG_ENDPOINT = "/pipeline/config"
DEFAULT_SELECT_ASR_ENDPOINT = "/asr/select"
DEFAULT_TRANSCRIBE_FILE_ENDPOINT = "/transcribe/file"
DEFAULT_TRANSCRIBE_YOUTUBE_ENDPOINT = "/transcribe/youtube"
DEFAULT_UPLOAD_ENDPOINT = "/jobs/upload"
DEFAULT_JOB_ENDPOINT = "/jobs/{job_id}"

API_TYPE_BATCH = "Batch ASR (Jobs Queue)"
API_TYPE_SYNC = "Synchronous ASR (REST)"
API_TYPE_STREAMING = "Streaming ASR (WebSockets)"
API_TYPE_YOUTUBE = "Transcribe YouTube (REST)"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_env_or_default(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _clean_previous_reports(output_dir: Path) -> None:
    report_root = output_dir.resolve()
    targets = [
        report_root / "benchmark_report.md",
        report_root / "dev_technical_error.log",
        report_root / "api_benchmark",
        report_root / "stress_test_report.md",
        report_root / "stress_dev_error.log",
        report_root / "master_test_report.md",
        report_root / "master_dev_error.log",
    ]
    for target in targets:
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists():
            target.unlink()


def _build_pipeline_config_payload(dataset_config: "DatasetConfig") -> Dict[str, Any]:
    return {
        "asr_enabled": True,
        "diarization_enabled": dataset_config.benchmark_kind == "diarization",
        "language": dataset_config.language,
    }


def _build_select_asr_payload(dataset_config: "DatasetConfig", model_id: str) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model_id": model_id.strip(),
    }
    if dataset_config.language:
        payload["language"] = dataset_config.language
    return payload


def _first_non_empty(*values: Optional[str]) -> str:
    for value in values:
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _safe_json_list(raw_value: Optional[str]) -> List[Any]:
    if raw_value is None:
        return []
    text = str(raw_value).strip()
    if not text:
        return []

    candidates = [text]
    if "'" in text and '"' not in text:
        candidates.append(text.replace("'", '"'))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return parsed
    return []


def _safe_json_dumps(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return json.dumps(str(value), ensure_ascii=False)


def _resolve_input_path(raw_path: str, csv_dir: Path) -> Path:
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = (csv_dir / candidate).resolve()
    return candidate


def _extract_job_id(payload: Dict[str, Any]) -> str:
    if not isinstance(payload, dict):
        return ""
    for key in ("job_id", "jobId", "task_id", "taskId", "id"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            nested = _extract_job_id(value)
            if nested:
                return nested

    for key in ("data", "result", "job", "payload"):
        value = payload.get(key)
        if isinstance(value, dict):
            nested = _extract_job_id(value)
            if nested:
                return nested
    return ""


def _extract_job_status(payload: Dict[str, Any]) -> str:
    if not isinstance(payload, dict):
        return ""

    for key in ("status", "state"):
        status = payload.get(key)
        if isinstance(status, str) and status.strip():
            return status.strip().lower()

    for key in ("data", "result", "job", "payload"):
        value = payload.get(key)
        if isinstance(value, dict):
            nested_status = _extract_job_status(value)
            if nested_status:
                return nested_status
    return ""


def _extract_error_message(payload: Dict[str, Any]) -> str:
    if not isinstance(payload, dict):
        return ""
    for key in ("error", "error_message", "message", "detail"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            nested = json.dumps(value, ensure_ascii=False)
            if nested.strip():
                return nested
    return ""


def _extract_transcript_text(payload: Dict[str, Any]) -> str:
    if not isinstance(payload, dict):
        return ""

    for key in ("full_text", "transcript", "text"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    if isinstance(payload.get("result"), dict):
        nested = _extract_transcript_text(payload["result"])
        if nested:
            return nested

    segments = payload.get("segments") or []
    if isinstance(segments, list):
        segment_texts: List[str] = []
        for segment in segments:
            if isinstance(segment, dict):
                text = segment.get("text")
                if isinstance(text, str) and text.strip():
                    segment_texts.append(text.strip())
        if segment_texts:
            return " ".join(segment_texts)

    return ""


def _extract_segments(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return []

    for key in ("segments", "result", "transcription", "transcript_result"):
        value = payload.get(key)
        if isinstance(value, list):
            return [segment for segment in value if isinstance(segment, dict)]
        if isinstance(value, dict):
            nested_segments = value.get("segments")
            if isinstance(nested_segments, list):
                return [segment for segment in nested_segments if isinstance(segment, dict)]

    return []


def _read_audio_duration_seconds(file_path: Path) -> Optional[float]:
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(file_path))
        if info.frames and info.samplerate:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass

    try:
        import wave

        with wave.open(str(file_path), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
            if frames and rate:
                return float(frames) / float(rate)
    except Exception:
        pass

    return None


def _markdown_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", r"\|").replace("\n", "<br>")


def _build_summary_segments(result: "MasterResult") -> List[Dict[str, Any]]:
    if result.api_segments_json:
        try:
            parsed = json.loads(result.api_segments_json)
            if isinstance(parsed, list):
                segments: List[Dict[str, Any]] = []
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    text = str(item.get("text", "")).strip()
                    if not text:
                        continue
                    segments.append(
                        {
                            "speaker": str(item.get("speaker", "speaker_unknown")),
                            "text": text,
                            "start": float(item.get("start", 0.0)),
                            "end": float(item.get("end", 0.0)),
                        }
                    )
                if segments:
                    return segments
        except Exception:
            pass

    text = result.hypothesis_text.strip()
    if not text:
        return []
    return [{"speaker": "speaker_A", "text": text, "start": 0.0, "end": 0.0}]


@dataclass(frozen=True)
class DatasetConfig:
    dataset_key: str
    csv_path: Path
    report_label: str
    test_category: str
    benchmark_kind: str
    language: str


@dataclass
class BenchmarkSample:
    sample_id: str
    dataset_key: str
    dataset_label: str
    test_category: str
    benchmark_kind: str
    file_path: Path
    reference_text: str
    timestamps_start: List[Any] = field(default_factory=list)
    timestamps_end: List[Any] = field(default_factory=list)
    speakers: List[Any] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw_row: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MasterResult:
    sample_id: str
    dataset_key: str
    dataset_label: str
    mode: str
    benchmark_kind: str
    file_path: str
    reference_text: str
    status: str = "failed"
    api_endpoint: str = ""
    job_id: str = ""
    job_status: str = ""
    submit_status_code: int = 0
    poll_status_code: int = 0
    submit_latency_ms: float = 0.0
    processing_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    audio_duration_seconds: Optional[float] = None
    rtf: Optional[float] = None
    hypothesis_text: str = ""
    api_response_json: str = ""
    api_segments_json: str = ""
    wer: Optional[float] = None
    reference_word_count: int = 0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    der: Optional[float] = None
    der_miss: Optional[float] = None
    der_false_alarm: Optional[float] = None
    der_confusion: Optional[float] = None
    comparison_status: str = ""
    contract_status: str = "not_checked"
    contract_message: str = ""
    error_stage: str = ""
    error_code: str = ""
    error_message: str = ""
    raw_response_text: str = ""
    debug_traceback: str = ""


@dataclass
class MasterState:
    run_id: str
    mode: str
    api_processing_type: str
    selected_dataset: str
    base_url: str
    concurrency: int
    request_timeout_sec: int
    max_samples: Optional[int]
    generated_at: str = field(default_factory=_utc_now_iso)
    finished_at: Optional[str] = None
    total_samples: int = 0
    completed_samples: int = 0
    succeeded_samples: int = 0
    failed_samples: int = 0
    corpus_total_words: int = 0
    corpus_total_errors: int = 0
    der_values: List[float] = field(default_factory=list)
    latency_values_ms: List[float] = field(default_factory=list)
    audio_duration_seconds: float = 0.0
    processing_time_seconds: float = 0.0
    failures: List[Dict[str, Any]] = field(default_factory=list)
    interrupted: bool = False

    def update(self, result: MasterResult) -> None:
        self.completed_samples += 1
        if result.status in {"passed", "completed"}:
            self.succeeded_samples += 1
            self.latency_values_ms.append(float(result.total_latency_ms))
            if result.audio_duration_seconds is not None:
                self.audio_duration_seconds += float(result.audio_duration_seconds)
            self.processing_time_seconds += float(result.processing_latency_ms) / 1000.0
            if result.wer is not None:
                self.corpus_total_words += int(result.reference_word_count)
                self.corpus_total_errors += int(result.substitutions + result.deletions + result.insertions)
            if result.der is not None:
                self.der_values.append(float(result.der))
        else:
            self.failed_samples += 1
            self.failures.append(
                {
                    "sample_id": result.sample_id,
                    "dataset_key": result.dataset_key,
                    "file_path": result.file_path,
                    "job_id": result.job_id,
                    "error_stage": result.error_stage,
                    "error_code": result.error_code,
                    "error_message": result.error_message,
                }
            )

    def finalize(self) -> None:
        self.finished_at = _utc_now_iso()

    def summary(self) -> Dict[str, Any]:
        corpus_wer: Optional[float] = None
        if self.corpus_total_words > 0:
            corpus_wer = round(float(self.corpus_total_errors) / float(self.corpus_total_words), 6)

        mean_der: Optional[float] = None
        if self.der_values:
            mean_der = round(sum(self.der_values) / len(self.der_values), 6)

        rtf: Optional[float] = None
        if self.audio_duration_seconds > 0 and self.processing_time_seconds > 0:
            rtf = round(self.processing_time_seconds / self.audio_duration_seconds, 6)

        latency_summary: Dict[str, float] = {}
        if self.latency_values_ms:
            values = sorted(self.latency_values_ms)
            latency_summary = {
                "min_ms": round(values[0], 3),
                "max_ms": round(values[-1], 3),
                "mean_ms": round(sum(values) / len(values), 3),
                "p50_ms": round(values[int(0.5 * (len(values) - 1))], 3),
                "p95_ms": round(values[int(0.95 * (len(values) - 1))], 3),
            }

        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "api_processing_type": self.api_processing_type,
            "selected_dataset": self.selected_dataset,
            "base_url": self.base_url,
            "concurrency": self.concurrency,
            "request_timeout_sec": self.request_timeout_sec,
            "max_samples": self.max_samples,
            "generated_at": self.generated_at,
            "finished_at": self.finished_at,
            "total_samples": self.total_samples,
            "completed_samples": self.completed_samples,
            "succeeded_samples": self.succeeded_samples,
            "failed_samples": self.failed_samples,
            "corpus_wer": corpus_wer,
            "mean_der": mean_der,
            "rtf": rtf,
            "latency_ms": latency_summary,
            "failures": self.failures,
            "interrupted": self.interrupted,
        }


class MasterReportWriter:
    def __init__(self, report_path: Path, error_log_path: Path) -> None:
        self.report_path = report_path
        self.error_log_path = error_log_path
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.error_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._row_index = 0

    def initialize(self, state: MasterState) -> None:
        self.report_path.write_text("", encoding="utf-8")
        self.error_log_path.write_text("", encoding="utf-8")
        lines = [
            "# ASR Master GUI Test Report",
            "",
            f"Run ID: {state.run_id}",
            f"Generated at: {state.generated_at}",
            f"Test mode: {state.mode}",
            f"API processing type: {state.api_processing_type}",
            f"Dataset selection: {state.selected_dataset}",
            f"Base URL: {state.base_url}",
            f"Concurrency: {state.concurrency}",
            f"Request timeout: {state.request_timeout_sec}s",
            f"Max samples: {state.max_samples if state.max_samples is not None else 'all'}",
            "",
            "## Result Rows",
            "",
            "| # | Dataset | Sample ID | Endpoint | Status | Job ID | Contract | WER | DER | Total(ms) | Error |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        self._append_lines(self.report_path, lines)

    def append_row(self, result: MasterResult) -> None:
        self._row_index += 1
        status_text = "PASS" if result.status in {"passed", "completed"} else "FAIL"
        wer_text = "n/a" if result.wer is None else f"{result.wer:.6f}"
        der_text = "n/a" if result.der is None else f"{result.der:.6f}"
        endpoint_text = result.api_endpoint or "n/a"
        contract_text = result.contract_status
        if result.contract_message:
            contract_text = f"{contract_text}: {result.contract_message}"
        error_text = _markdown_escape(result.error_message or "")
        row = [
            str(self._row_index),
            _markdown_escape(result.dataset_key),
            _markdown_escape(result.sample_id),
            _markdown_escape(endpoint_text),
            status_text,
            _markdown_escape(result.job_id or "n/a"),
            _markdown_escape(contract_text),
            wer_text,
            der_text,
            f"{result.total_latency_ms:.3f}",
            error_text,
        ]
        self._append_lines(self.report_path, ["| " + " | ".join(row) + " |"])
        if result.status not in {"passed", "completed"}:
            self.append_error(result)

    def append_summary(self, state: MasterState) -> None:
        summary = state.summary()
        lines = [
            "",
            "## Summary",
            "",
            f"- Completed samples: {summary['completed_samples']} / {summary['total_samples']}",
            f"- Succeeded: {summary['succeeded_samples']}",
            f"- Failed: {summary['failed_samples']}",
            f"- Interrupted: {summary['interrupted']}",
            f"- Corpus WER: {summary['corpus_wer'] if summary['corpus_wer'] is not None else 'n/a'}",
            f"- Mean DER (talkbank): {summary['mean_der'] if summary['mean_der'] is not None else 'n/a'}",
            f"- RTF: {summary['rtf'] if summary['rtf'] is not None else 'n/a'}",
            f"- Finished at: {summary['finished_at']}",
        ]
        self._append_lines(self.report_path, lines)

    def append_error(self, result: MasterResult) -> None:
        block = [
            "[ERROR]",
            f"Time: {_utc_now_iso()}",
            f"Dataset: {result.dataset_key}",
            f"Sample ID: {result.sample_id}",
            f"File Path: {result.file_path}",
            f"Job ID: {result.job_id or 'n/a'}",
            f"Submit Status Code: {result.submit_status_code}",
            f"Poll Status Code: {result.poll_status_code}",
            f"Error Stage: {result.error_stage}",
            f"Error Code: {result.error_code}",
            f"Error Message: {result.error_message}",
            "Raw Response:",
            result.raw_response_text or "<empty>",
            "Traceback:",
            result.debug_traceback or "<empty>",
            "",
        ]
        self._append_lines(self.error_log_path, block)

    @staticmethod
    def _append_lines(path: Path, lines: Iterable[str]) -> None:
        with path.open("a", encoding="utf-8", newline="") as handle:
            handle.write("\n".join(lines) + "\n")
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass


def load_samples_from_csv(csv_path: Path, dataset_config: DatasetConfig) -> List[BenchmarkSample]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    csv_dir = csv_path.parent.resolve()
    samples: List[BenchmarkSample] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if dataset_config.benchmark_kind == "diarization":
            required_columns = {"file_path", "timestamps_start", "timestamps_end", "speakers"}
        else:
            required_columns = {"file_path", "reference_text"}

        if not reader.fieldnames or not required_columns.issubset(set(reader.fieldnames)):
            raise ValueError(f"CSV must contain at least these columns: {', '.join(sorted(required_columns))}")

        for index, row in enumerate(reader, start=1):
            raw_file_path = _first_non_empty(row.get("file_path"), row.get("audio_path"))
            sample_id = _first_non_empty(row.get("sample_id"), row.get("id"), f"sample_{index:05d}")
            reference_text = _first_non_empty(row.get("reference_text"), row.get("reference"))

            if not raw_file_path:
                raise ValueError(f"Row {index} is missing file_path")
            if dataset_config.benchmark_kind != "diarization" and not reference_text:
                raise ValueError(f"Row {index} is missing reference_text")

            file_path = _resolve_input_path(raw_file_path, csv_dir)
            timestamps_start = _safe_json_list(row.get("timestamps_start"))
            timestamps_end = _safe_json_list(row.get("timestamps_end"))
            speakers = _safe_json_list(row.get("speakers"))

            extra_metadata = {
                key: value
                for key, value in row.items()
                if key not in {"file_path", "audio_path", "reference_text", "reference", "sample_id", "id", "timestamps_start", "timestamps_end", "speakers"}
                and value not in {None, ""}
            }

            samples.append(
                BenchmarkSample(
                    sample_id=sample_id,
                    dataset_key=dataset_config.dataset_key,
                    dataset_label=dataset_config.report_label,
                    test_category=dataset_config.test_category,
                    benchmark_kind=dataset_config.benchmark_kind,
                    file_path=file_path,
                    reference_text=reference_text,
                    timestamps_start=timestamps_start,
                    timestamps_end=timestamps_end,
                    speakers=speakers,
                    metadata=extra_metadata,
                    raw_row=dict(row),
                )
            )

    return samples

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_MATRIX: Dict[str, DatasetConfig] = {
    "librispeech_other": DatasetConfig(
        dataset_key="librispeech_other",
        csv_path=PROJECT_ROOT / "datasets" / "Librispeech_other" / "transcriptions.csv",
        report_label="Test Category: API Accuracy Benchmark | Dataset: Librispeech Other (en-US, noisy audio, WAV 16kHz)",
        test_category="API Accuracy Benchmark",
        benchmark_kind="asr",
        language="en",
    ),
    "librispeech_test_clean": DatasetConfig(
        dataset_key="librispeech_test_clean",
        csv_path=PROJECT_ROOT / "datasets" / "librispeech_test_clean" / "transcriptions.csv",
        report_label="Test Category: API Accuracy Benchmark | Dataset: Librispeech Test Clean (en-US, clean audio, WAV 16kHz)",
        test_category="API Accuracy Benchmark",
        benchmark_kind="asr",
        language="en",
    ),
    "vlsp2020_vinai_100h": DatasetConfig(
        dataset_key="vlsp2020_vinai_100h",
        csv_path=PROJECT_ROOT / "datasets" / "vlsp2020_vinai_100h" / "transcriptions.csv",
        report_label="Test Category: API Accuracy Benchmark | Dataset: VLSP 2020 (vi-VN, no code-switching, WAV 16kHz)",
        test_category="API Accuracy Benchmark",
        benchmark_kind="asr",
        language="vi",
    ),
    "talkbank_callhome": DatasetConfig(
        dataset_key="talkbank_callhome",
        csv_path=PROJECT_ROOT / "datasets" / "talkbank_callhome" / "transcriptions.csv",
        report_label="Test Category: API Diarization & Semantic Benchmark | Dataset: Talkbank Callhome (Diarization audio, WAV 16kHz)",
        test_category="API Diarization & Semantic Benchmark",
        benchmark_kind="diarization",
        language="en",
    ),
}

DEFAULT_DATASET_KEYS = list(DATASET_MATRIX.keys())