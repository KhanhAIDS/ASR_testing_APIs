"""Network client for ASR batch and streaming API calls."""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import queue
import ssl
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
from requests import Session

from scripts.test_models_and_reports import _extract_job_status, _extract_transcript_text, _extract_segments
from scripts.test_models_and_reports import _extract_job_id
from scripts.response_utils import extract_job_id_from_response
from scripts.test_models_and_reports import (
    DEFAULT_SELECT_ASR_ENDPOINT,
    DEFAULT_TRANSCRIBE_FILE_ENDPOINT,
    DEFAULT_TRANSCRIBE_YOUTUBE_ENDPOINT,
)

try:
    import websocket  # type: ignore
except Exception:  # pragma: no cover
    websocket = None

logger = logging.getLogger(__name__)

DEFAULT_HEALTH_ENDPOINT = "/healthz"
DEFAULT_PIPELINE_CONFIG_ENDPOINT = "/pipeline/config"
DEFAULT_UPLOAD_ENDPOINT = "/jobs/upload"
DEFAULT_JOB_ENDPOINT = "/jobs/{job_id}"
STREAM_ENDPOINT_ENV = "ASR_STREAM_ENDPOINT"


def _get_stream_endpoint() -> str:
    return os.getenv(STREAM_ENDPOINT_ENV, "").strip()


def _build_url(base_url: str, endpoint: str) -> str:
    return f"{base_url.rstrip('/')}{endpoint}"


def _build_ws_url(base_url: str, endpoint: str) -> str:
    base = base_url.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base[len("https://") :]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://") :]
    return f"{base}{endpoint}"


def _guess_content_type(file_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(file_path))
    return mime_type or "application/octet-stream"


def _normalize_text(text: str) -> str:
    return " ".join(str(text).split()).replace("\u00a0", " ").strip()


def _extract_submit_job_id(response: requests.Response) -> str:
    for header_name in ("Location", "X-Job-Id", "Job-Id", "Job-ID"):
        header_value = response.headers.get(header_name, "").strip()
        if not header_value:
            continue
        candidate = header_value.split("?", 1)[0].rstrip("/").split("/")[-1].strip()
        if candidate:
            return candidate
    return ""


def _read_wav_duration(file_path: Path) -> Optional[float]:
    try:
        with wave.open(str(file_path), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
            if frames and rate:
                return float(frames) / float(rate)
    except Exception:
        return None
    return None


class ApiClient:
    def __init__(self, base_url: str, jwt_token: str, verify_tls: bool, request_timeout_sec: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.verify_tls = verify_tls
        self.request_timeout_sec = request_timeout_sec
        self.jwt_token = jwt_token
        self.session: Session = requests.Session()
        self.session.verify = verify_tls
        self.session.headers.update({"User-Agent": "ASR-API-MasterGUI/1.0"})
        if jwt_token:
            self.session.headers.update({"Authorization": f"Bearer {jwt_token}"})
        if not verify_tls:
            requests.packages.urllib3.disable_warnings()  # type: ignore[attr-defined]

    def health_check(self) -> Tuple[bool, int, str]:
        url = _build_url(self.base_url, DEFAULT_HEALTH_ENDPOINT)
        try:
            response = self.session.get(url, timeout=self.request_timeout_sec)
            if response.status_code == 200:
                return True, response.status_code, response.text.strip()
            return False, response.status_code, response.text.strip()
        except Exception as exc:
            return False, 0, str(exc)

    def configure_pipeline(self, payload: Dict[str, Any]) -> Tuple[int, str]:
        url = _build_url(self.base_url, DEFAULT_PIPELINE_CONFIG_ENDPOINT)
        response = self.session.post(url, json=payload, timeout=self.request_timeout_sec)
        response_text = response.text.strip()
        if response.status_code >= 400:
            raise RuntimeError(f"Pipeline config failed with HTTP {response.status_code}: {response_text}")
        return response.status_code, response_text

    def select_asr(self, payload: Dict[str, Any]) -> Tuple[int, str]:
        url = _build_url(self.base_url, DEFAULT_SELECT_ASR_ENDPOINT)
        response = self.session.post(url, json=payload, timeout=self.request_timeout_sec)
        response_text = response.text.strip()
        if response.status_code >= 400:
            raise RuntimeError(f"ASR selection failed with HTTP {response.status_code}: {response_text}")
        return response.status_code, response_text

    def upload_file(self, file_path: Path, extra_form: Optional[Dict[str, Any]] = None) -> Tuple[requests.Response, float]:
        url = _build_url(self.base_url, DEFAULT_UPLOAD_ENDPOINT)
        started = time.perf_counter()
        with file_path.open("rb") as file_handle:
            response = self.session.post(
                url,
                files={"file": (file_path.name, file_handle, _guess_content_type(file_path))},
                data=extra_form or None,
                timeout=self.request_timeout_sec,
            )
        return response, (time.perf_counter() - started) * 1000.0

    def upload_file_contract(self, file_path: Path, extra_form: Optional[Dict[str, Any]] = None) -> Tuple[requests.Response, float, str, str]:
        response, elapsed_ms = self.upload_file(file_path, extra_form=extra_form)
        contract_status, contract_message = _validate_job_submit_contract(response)
        return response, elapsed_ms, contract_status, contract_message

    def transcribe_file(self, file_path: Path, extra_form: Optional[Dict[str, Any]] = None) -> Tuple[requests.Response, float]:
        url = _build_url(self.base_url, DEFAULT_TRANSCRIBE_FILE_ENDPOINT)
        started = time.perf_counter()
        with file_path.open("rb") as file_handle:
            response = self.session.post(
                url,
                files={"file": (file_path.name, file_handle, _guess_content_type(file_path))},
                data=extra_form or None,
                timeout=self.request_timeout_sec,
            )
        return response, (time.perf_counter() - started) * 1000.0

    def transcribe_file_contract(self, file_path: Path, extra_form: Optional[Dict[str, Any]] = None) -> Tuple[requests.Response, float, str, str]:
        response, elapsed_ms = self.transcribe_file(file_path, extra_form=extra_form)
        contract_status, contract_message = _validate_transcribe_contract(response)
        return response, elapsed_ms, contract_status, contract_message

    def transcribe_youtube(self, youtube_url: str, extra_payload: Optional[Dict[str, Any]] = None) -> Tuple[requests.Response, float]:
        if not youtube_url or not str(youtube_url).strip():
            raise ValueError("Youtube URL khong duoc de trong")
        url = _build_url(self.base_url, DEFAULT_TRANSCRIBE_YOUTUBE_ENDPOINT)
        payload: Dict[str, Any] = {"url": str(youtube_url).strip()}
        if extra_payload:
            payload.update(extra_payload)
        started = time.perf_counter()
        response = self.session.post(url, json=payload, timeout=self.request_timeout_sec)
        return response, (time.perf_counter() - started) * 1000.0

    def transcribe_youtube_contract(
        self, youtube_url: str, extra_payload: Optional[Dict[str, Any]] = None
    ) -> Tuple[requests.Response, float, str, str]:
        response, elapsed_ms = self.transcribe_youtube(youtube_url, extra_payload=extra_payload)
        contract_status, contract_message = _validate_youtube_contract(response)
        return response, elapsed_ms, contract_status, contract_message

    def poll_job(self, job_id: str, poll_interval_sec: int, max_wait_sec: int, stop_event: threading.Event) -> Tuple[Dict[str, Any], int, float]:
        url = _build_url(self.base_url, DEFAULT_JOB_ENDPOINT.format(job_id=job_id))
        deadline = time.perf_counter() + max_wait_sec
        last_status_code = 0
        started = time.perf_counter()

        while time.perf_counter() < deadline:
            if stop_event.is_set():
                raise KeyboardInterrupt("Run interrupted")

            response = self.session.get(url, timeout=self.request_timeout_sec)
            last_status_code = response.status_code
            if response.status_code == 404:
                raise RuntimeError(f"Job not found while polling: {job_id}")
            if response.status_code >= 400:
                raise RuntimeError(f"Polling failed with HTTP {response.status_code}: {response.text}")

            payload = response.json()
            if not isinstance(payload, dict):
                payload = {"raw": payload}

            status = _extract_job_status(payload)
            if status in {"completed", "failed", "partial"}:
                return payload, last_status_code, (time.perf_counter() - started) * 1000.0

            time.sleep(poll_interval_sec)

        raise TimeoutError(f"Job {job_id} did not complete within {max_wait_sec}s")

    def delete_job(self, job_id: str) -> Tuple[int, str]:
        url = _build_url(self.base_url, DEFAULT_JOB_ENDPOINT.format(job_id=job_id))
        response = self.session.delete(url, timeout=self.request_timeout_sec)
        response_text = response.text.strip()
        if response.status_code >= 400:
            raise RuntimeError(f"Job delete failed with HTTP {response.status_code}: {response_text}")
        return response.status_code, response_text

    def stream_wav_file(
        self,
        file_path: Path,
        *,
        session_id: str,
        language: str,
        diarization_enabled: bool,
        stop_event: threading.Event,
        log_sink: Callable[[str], None],
        ui_event_sink: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        ws_module = self._require_websocket_module()
        stream_endpoint = _get_stream_endpoint()
        if not stream_endpoint:
            raise RuntimeError(
                "Streaming endpoint is not configured. Set ASR_STREAM_ENDPOINT to a route supported by the server contract."
            )

        ws_url = _build_ws_url(self.base_url, stream_endpoint)
        headers = ["Content-Type: application/json"]
        if self.jwt_token:
            headers.append(f"Authorization: Bearer {self.jwt_token}")

        ws = ws_module.create_connection(
            ws_url,
            timeout=self.request_timeout_sec,
            header=headers,
            sslopt={"cert_reqs": ssl.CERT_NONE} if not self.verify_tls else None,
        )
        ws.settimeout(0.5)

        config_payload = {
            "session_id": session_id,
            "language": language,
            "diarization_enabled": diarization_enabled,
        }
        ws.send(json.dumps(config_payload, ensure_ascii=False))
        log_sink(f"[WS-CONNECT] session_id={session_id} url={ws_url}")

        events: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        receiver_stop = threading.Event()
        connection_error: List[Optional[str]] = [None]
        final_segments: List[Dict[str, Any]] = []
        raw_messages: List[str] = []
        latest_interim = ""

        def emit_ui(kind: str, **payload: Any) -> None:
            if ui_event_sink is None:
                return
            try:
                ui_event_sink(kind, payload)
            except Exception:
                logger.exception("UI sink failure for %s", kind)

        def parse_payload(raw_message: Any) -> Tuple[str, Dict[str, Any]]:
            text_message = raw_message.decode("utf-8", errors="replace") if isinstance(raw_message, (bytes, bytearray)) else str(raw_message)
            try:
                payload = json.loads(text_message)
                if not isinstance(payload, dict):
                    payload = {"type": "message", "payload": payload}
            except Exception:
                payload = {"type": "message", "text": text_message}
            return text_message, payload

        def receiver() -> None:
            while not receiver_stop.is_set() and not stop_event.is_set():
                try:
                    incoming = ws.recv()
                except Exception as exc:
                    if receiver_stop.is_set() or stop_event.is_set():
                        break
                    connection_error[0] = str(exc)
                    events.put(("error", str(exc)))
                    break
                if incoming is None:
                    break
                events.put(("message", incoming))

        receiver_thread = threading.Thread(target=receiver, daemon=True)
        receiver_thread.start()

        try:
            with wave.open(str(file_path), "rb") as wav_file:
                channels = wav_file.getnchannels()
                sample_width = wav_file.getsampwidth()
                framerate = wav_file.getframerate()
                total_frames = wav_file.getnframes()

                if channels != 1 or sample_width != 2:
                    raise ValueError(f"Streaming requires PCM mono 16-bit WAV. Got channels={channels}, sample_width={sample_width}")
                if framerate <= 0:
                    raise ValueError(f"Invalid WAV sample rate: {framerate}")

                audio_duration_seconds = float(total_frames) / float(framerate) if total_frames > 0 else 0.0
                chunk_frames = max(1, int(framerate * 0.1))
                expected_total_chunks = max(1, (total_frames + chunk_frames - 1) // chunk_frames)
                sent_chunks = 0
                total_bytes = 0

                def drain_events() -> None:
                    nonlocal latest_interim
                    while True:
                        try:
                            kind, payload = events.get_nowait()
                        except queue.Empty:
                            break
                        if kind == "error":
                            log_sink(f"[WS-ERROR] {payload}")
                            continue

                        raw_text, parsed = parse_payload(payload)
                        raw_messages.append(raw_text)
                        message_type = _normalize_text(str(parsed.get("type") or parsed.get("event") or "")).lower()
                        message_text = _normalize_text(str(parsed.get("text") or parsed.get("transcript") or parsed.get("full_text") or parsed.get("message") or ""))

                        if message_type == "interim":
                            if message_text:
                                latest_interim = message_text
                                log_sink(f"[WS-INTERIM] {message_text}")
                                emit_ui("preview", text=message_text, latest_interim=message_text)
                        elif message_type == "segment":
                            speaker = _normalize_text(str(parsed.get("speaker") or parsed.get("speaker_label") or parsed.get("speaker_name") or "speaker_A"))
                            segment_text = message_text or latest_interim
                            segment = {"speaker": speaker or "speaker_A", "text": segment_text, "start": parsed.get("start", 0.0), "end": parsed.get("end", 0.0)}
                            final_segments.append(segment)
                            log_sink(f'[WS-SEGMENT-FINAL] {segment["speaker"]}: "{segment_text}"')
                            emit_ui("segment", speaker=segment["speaker"], text=segment_text, segment=segment)
                        else:
                            log_sink(f"[WS-MESSAGE] {raw_text}")

                while True:
                    if stop_event.is_set():
                        raise KeyboardInterrupt("Run interrupted")

                    chunk_start = time.perf_counter()
                    audio_chunk = wav_file.readframes(chunk_frames)
                    if not audio_chunk:
                        break

                    ws.send(audio_chunk, opcode=ws_module.ABNF.OPCODE_BINARY)
                    sent_chunks += 1
                    total_bytes += len(audio_chunk)
                    sent_frames = sent_chunks * chunk_frames
                    sent_seconds = min(audio_duration_seconds, float(sent_frames) / float(framerate)) if audio_duration_seconds else 0.0
                    progress_text = f"Đang stream: Đã gửi chunk {sent_chunks}/{expected_total_chunks} ({len(audio_chunk)} bytes) | Tốc độ: 1.0x"
                    emit_ui(
                        "progress",
                        text=progress_text,
                        sent_chunks=sent_chunks,
                        total_chunks=expected_total_chunks,
                        sent_bytes=total_bytes,
                        elapsed_audio_seconds=sent_seconds,
                        realtime_factor=1.0,
                    )
                    log_sink(f"[WS-PROGRESS] {progress_text}")
                    drain_events()

                    chunk_duration_sec = len(audio_chunk) / float(framerate * channels * sample_width)
                    sleep_for = chunk_duration_sec - (time.perf_counter() - chunk_start)
                    if sleep_for > 0:
                        time.sleep(sleep_for)

                finish_deadline = time.perf_counter() + 2.5
                while time.perf_counter() < finish_deadline and receiver_thread.is_alive():
                    drain_events()
                    time.sleep(0.05)
                drain_events()

        finally:
            receiver_stop.set()
            try:
                ws.close()
            except Exception:
                pass
            receiver_thread.join(timeout=2.0)

        final_text = " ".join(segment.get("text", "").strip() for segment in final_segments if str(segment.get("text", "")).strip())
        if not final_text:
            final_text = latest_interim.strip()
        if not final_text and connection_error[0]:
            raise RuntimeError(connection_error[0])

        return {
            "session_id": session_id,
            "final_text": final_text,
            "segments": final_segments,
            "raw_messages": raw_messages,
            "latest_interim": latest_interim,
            "audio_duration_seconds": _read_wav_duration(file_path),
        }

    def stream_microphone(
        self,
        *,
        session_id: str,
        language: str,
        diarization_enabled: bool,
        stop_event: threading.Event,
        log_sink: Callable[[str], None],
        ui_event_sink: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        sample_rate: int = 16000,
        chunk_ms: float = 100.0,
    ) -> Dict[str, Any]:
        ws_module = self._require_websocket_module()
        stream_endpoint = _get_stream_endpoint()
        if not stream_endpoint:
            raise RuntimeError(
                "Streaming endpoint is not configured. Set ASR_STREAM_ENDPOINT to a route supported by the server contract."
            )

        try:
            import sounddevice as sd  # type: ignore
        except Exception as exc:
            raise RuntimeError("Microphone streaming requires the 'sounddevice' package.") from exc

        ws_url = _build_ws_url(self.base_url, stream_endpoint)
        headers = ["Content-Type: application/json"]
        if self.jwt_token:
            headers.append(f"Authorization: Bearer {self.jwt_token}")

        ws = ws_module.create_connection(
            ws_url,
            timeout=self.request_timeout_sec,
            header=headers,
            sslopt={"cert_reqs": ssl.CERT_NONE} if not self.verify_tls else None,
        )
        ws.settimeout(0.5)

        config_payload = {
            "session_id": session_id,
            "language": language,
            "diarization_enabled": diarization_enabled,
        }
        ws.send(json.dumps(config_payload, ensure_ascii=False))
        log_sink(f"[WS-CONNECT] session_id={session_id} url={ws_url}")

        events: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        receiver_stop = threading.Event()
        connection_error: List[Optional[str]] = [None]
        final_segments: List[Dict[str, Any]] = []
        raw_messages: List[str] = []
        latest_interim = ""

        def emit_ui(kind: str, **payload: Any) -> None:
            if ui_event_sink is None:
                return
            try:
                ui_event_sink(kind, payload)
            except Exception:
                logger.exception("UI sink failure for %s", kind)

        def parse_payload(raw_message: Any) -> Tuple[str, Dict[str, Any]]:
            text_message = raw_message.decode("utf-8", errors="replace") if isinstance(raw_message, (bytes, bytearray)) else str(raw_message)
            try:
                payload = json.loads(text_message)
                if not isinstance(payload, dict):
                    payload = {"type": "message", "payload": payload}
            except Exception:
                payload = {"type": "message", "text": text_message}
            return text_message, payload

        def receiver() -> None:
            while not receiver_stop.is_set() and not stop_event.is_set():
                try:
                    incoming = ws.recv()
                except Exception as exc:
                    if receiver_stop.is_set() or stop_event.is_set():
                        break
                    connection_error[0] = str(exc)
                    events.put(("error", str(exc)))
                    break
                if incoming is None:
                    break
                events.put(("message", incoming))

        receiver_thread = threading.Thread(target=receiver, daemon=True)
        receiver_thread.start()

        chunk_frames = max(1, int(sample_rate * (chunk_ms / 1000.0)))
        sample_width = 2
        channels = 1
        sent_chunks = 0
        total_bytes = 0
        total_frames = 0

        def drain_events() -> None:
            nonlocal latest_interim
            while True:
                try:
                    kind, payload = events.get_nowait()
                except queue.Empty:
                    break
                if kind == "error":
                    log_sink(f"[WS-ERROR] {payload}")
                    continue

                raw_text, parsed = parse_payload(payload)
                raw_messages.append(raw_text)
                message_type = _normalize_text(str(parsed.get("type") or parsed.get("event") or "")).lower()
                message_text = _normalize_text(str(parsed.get("text") or parsed.get("transcript") or parsed.get("full_text") or parsed.get("message") or ""))

                if message_type == "interim":
                    if message_text:
                        latest_interim = message_text
                        log_sink(f"[WS-INTERIM] {message_text}")
                        emit_ui("preview", text=message_text, latest_interim=message_text)
                elif message_type == "segment":
                    speaker = _normalize_text(str(parsed.get("speaker") or parsed.get("speaker_label") or parsed.get("speaker_name") or "speaker_A"))
                    segment_text = message_text or latest_interim
                    segment = {
                        "speaker": speaker or "speaker_A",
                        "text": segment_text,
                        "start": parsed.get("start", 0.0),
                        "end": parsed.get("end", 0.0),
                    }
                    final_segments.append(segment)
                    log_sink(f'[WS-SEGMENT-FINAL] {segment["speaker"]}: "{segment_text}"')
                    emit_ui("segment", speaker=segment["speaker"], text=segment_text, segment=segment)
                else:
                    log_sink(f"[WS-MESSAGE] {raw_text}")

        try:
            with sd.RawInputStream(
                samplerate=sample_rate,
                channels=channels,
                dtype="int16",
                blocksize=chunk_frames,
            ) as stream:
                log_sink("[MIC] Streaming started (microphone input)")
                while not stop_event.is_set():
                    audio_chunk, overflowed = stream.read(chunk_frames)
                    if overflowed:
                        log_sink("[MIC] Input overflow detected")
                    if not audio_chunk:
                        continue
                    if not isinstance(audio_chunk, (bytes, bytearray)):
                        audio_chunk = audio_chunk.tobytes()

                    ws.send(audio_chunk, opcode=ws_module.ABNF.OPCODE_BINARY)
                    sent_chunks += 1
                    total_bytes += len(audio_chunk)
                    total_frames += chunk_frames
                    elapsed_audio_seconds = float(total_frames) / float(sample_rate)
                    progress_text = f"Đang stream mic: chunk {sent_chunks} | elapsed {elapsed_audio_seconds:.1f}s"
                    emit_ui(
                        "progress",
                        text=progress_text,
                        sent_chunks=sent_chunks,
                        total_chunks=0,
                        sent_bytes=total_bytes,
                        elapsed_audio_seconds=elapsed_audio_seconds,
                        indeterminate=True,
                    )
                    log_sink(f"[WS-PROGRESS] {progress_text}")
                    drain_events()

                finish_deadline = time.perf_counter() + 2.5
                while time.perf_counter() < finish_deadline and receiver_thread.is_alive():
                    drain_events()
                    time.sleep(0.05)
                drain_events()

        finally:
            receiver_stop.set()
            try:
                ws.close()
            except Exception:
                pass
            receiver_thread.join(timeout=2.0)

        final_text = " ".join(segment.get("text", "").strip() for segment in final_segments if str(segment.get("text", "")).strip())
        if not final_text:
            final_text = latest_interim.strip()
        if not final_text and connection_error[0]:
            raise RuntimeError(connection_error[0])

        audio_duration_seconds = float(total_frames) / float(sample_rate) if total_frames > 0 else 0.0
        return {
            "session_id": session_id,
            "final_text": final_text,
            "segments": final_segments,
            "raw_messages": raw_messages,
            "latest_interim": latest_interim,
            "audio_duration_seconds": audio_duration_seconds,
        }

    def _require_websocket_module(self):
        if websocket is None:
            raise RuntimeError("Streaming ASR requires the 'websocket-client' package.")
        return websocket


def _validate_job_submit_contract(response: requests.Response) -> Tuple[str, str]:
    if response.status_code not in {200, 202}:
        return "failed", f"unexpected_status_{response.status_code}"

    body = response.text.strip()
    payload: Dict[str, Any] = {}
    if body:
        try:
            payload = response.json()
        except Exception:
            return "failed", "invalid_json"

        if not isinstance(payload, dict):
            return "failed", "json_not_object"

    # prefer payload-based extraction, then headers
    if _extract_job_id(payload):
        return "passed", "json_contract_ok"

    if extract_job_id_from_response(response, payload):
        return "passed", "header_or_payload_contract_ok"

    if not body:
        return "failed", "empty_response_body"

    return "failed", "missing_job_id"


def _validate_transcribe_contract(response: requests.Response) -> Tuple[str, str]:
    if response.status_code not in {200, 202}:
        return "failed", f"unexpected_status_{response.status_code}"

    body = response.text.strip()
    if not body:
        return "failed", "empty_response_body"

    try:
        payload = response.json()
    except Exception:
        return "failed", "invalid_json"

    if not isinstance(payload, dict):
        return "failed", "json_not_object"

    if _extract_transcript_text(payload) or _extract_segments(payload):
        return "passed", "json_contract_ok"

    return "warning", "json_shape_minimal"


def _validate_youtube_contract(response: requests.Response) -> Tuple[str, str]:
    if response.status_code not in {200, 202}:
        return "failed", f"unexpected_status_{response.status_code}"

    if extract_job_id_from_response(response):
        return "passed", "job_id_header_or_payload"

    body = response.text.strip()
    if not body:
        return "warning", "empty_response_body"

    try:
        payload = response.json()
    except Exception:
        return "failed", "invalid_json"

    if not isinstance(payload, dict):
        return "failed", "json_not_object"

    if _extract_transcript_text(payload) or _extract_segments(payload):
        return "passed", "json_contract_ok"

    if extract_job_id_from_response(response, payload):
        return "passed", "job_id_payload"

    return "warning", "json_shape_minimal"