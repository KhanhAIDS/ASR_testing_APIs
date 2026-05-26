"""Core ASR test orchestration."""

from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.api_client import ApiClient
from scripts.response_utils import extract_job_id_from_response
from scripts.metrics_utils import compute_der_from_intervals, compute_wer_metrics, normalize_text_for_wer
from scripts.test_models_and_reports import (
    API_TYPE_BATCH,
    API_TYPE_SYNC,
    API_TYPE_STREAMING,
    API_TYPE_YOUTUBE,
    DEFAULT_OUTPUT_DIR,
    MASTER_ERROR_LOG_PATH,
    MASTER_REPORT_PATH,
    BenchmarkSample,
    DatasetConfig,
    MasterReportWriter,
    MasterResult,
    MasterState,
    _build_pipeline_config_payload,
    _build_select_asr_payload,
    _clean_previous_reports,
    _extract_error_message,
    _extract_job_id,
    _extract_job_status,
    _extract_segments,
    _extract_transcript_text,
    _load_env_or_default,
    _parse_bool,
    _read_audio_duration_seconds,
    _safe_json_dumps,
    _safe_json_list,
    _first_non_empty,
    _resolve_input_path,
    _utc_now_iso,
    load_samples_from_csv,
)

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://192.168.3.251:8000"
DEFAULT_TIMEOUT_SEC = 30
DEFAULT_POLL_INTERVAL_SEC = 2
DEFAULT_MAX_WAIT_SEC = 300
DEFAULT_CONCURRENCY = 32

TEST_MODE_SEQUENTIAL = "Sequential Accuracy Benchmark"
TEST_MODE_PARALLEL = "Parallel Load/Stress Test"


class MasterEngine:
    def __init__(
        self,
        *,
        base_url: str,
        jwt_token: str,
        verify_tls: bool,
        request_timeout_sec: int,
        poll_interval_sec: int,
        max_wait_sec: int,
        concurrency: int,
        delete_jobs_after_run: bool,
        report_writer: MasterReportWriter,
        log_sink: Callable[[str], None],
        ui_event_sink: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.request_timeout_sec = request_timeout_sec
        self.poll_interval_sec = poll_interval_sec
        self.max_wait_sec = max_wait_sec
        self.concurrency = concurrency
        self.delete_jobs_after_run = delete_jobs_after_run
        self.report_writer = report_writer
        self.log_sink = log_sink
        self.ui_event_sink = ui_event_sink
        self.sync_model_id = _load_env_or_default("ASR_MODEL_ID", "")
        self.client = ApiClient(
            base_url=base_url,
            jwt_token=jwt_token,
            verify_tls=verify_tls,
            request_timeout_sec=request_timeout_sec,
        )

    def run(
        self,
        *,
        mode: str,
        api_processing_type: str,
        dataset_configs: List[DatasetConfig],
        max_samples: Optional[int],
        stop_event: threading.Event,
        streaming_file: Optional[Path] = None,
        streaming_language: str = "vi",
        streaming_source: str = "microphone",
        diarization_enabled: bool = False,
        youtube_url: str = "",
        youtube_language: str = "vi",
    ) -> MasterState:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        if api_processing_type == API_TYPE_STREAMING:
            selected_dataset = "streaming_microphone" if streaming_source == "microphone" else "streaming_manual"
        elif api_processing_type == API_TYPE_YOUTUBE:
            selected_dataset = "youtube_url"
        else:
            selected_dataset = "all" if len(dataset_configs) > 1 else dataset_configs[0].dataset_key
        state = MasterState(
            run_id=run_id,
            mode=mode,
            api_processing_type=api_processing_type,
            selected_dataset=selected_dataset,
            base_url=self.base_url,
            concurrency=self.concurrency,
            request_timeout_sec=self.request_timeout_sec,
            max_samples=max_samples,
        )
        self.report_writer.initialize(state)

        healthy, health_status_code, health_message = self.client.health_check()
        self._emit(f"[HEALTH] {'OK' if healthy else 'WARNING'} {health_status_code} {health_message}")
        if not healthy:
            self._emit("[HEALTH] Server không khỏe nhưng vẫn tiếp tục chạy test.")

        started = time.perf_counter()
        if api_processing_type == API_TYPE_YOUTUBE:
            normalized_url = (youtube_url or "").strip()
            if not normalized_url:
                raise ValueError("Youtube URL khong duoc de trong")

            dataset_config = DatasetConfig(
                dataset_key="youtube_url",
                csv_path=Path("youtube"),
                report_label="youtube_url",
                test_category="youtube",
                benchmark_kind="youtube",
                language=youtube_language,
            )
            sample = BenchmarkSample(
                sample_id="youtube",
                dataset_key=dataset_config.dataset_key,
                dataset_label=dataset_config.report_label,
                test_category=dataset_config.test_category,
                benchmark_kind=dataset_config.benchmark_kind,
                file_path=Path("youtube"),
                reference_text="",
            )
            state.total_samples += 1

            self._emit("")
            self._emit(f"[YOUTUBE] url={normalized_url}")

            pipeline_payload = _build_pipeline_config_payload(dataset_config)
            pipeline_payload["diarization_enabled"] = diarization_enabled
            pipeline_status_code, pipeline_message = self.client.configure_pipeline(pipeline_payload)
            self._emit(
                f"[PIPELINE] OK {pipeline_status_code} language={dataset_config.language} diarization_enabled={pipeline_payload['diarization_enabled']} {pipeline_message}"
            )

            result = self._evaluate_youtube_sample(
                sample,
                dataset_config,
                stop_event,
                mode,
                youtube_url=normalized_url,
            )
            self._after_result(result, state, index=1, total=1)
        elif api_processing_type == API_TYPE_STREAMING:
            stream_label = "streaming_microphone" if streaming_source == "microphone" else "streaming_manual"
            dataset_config = DatasetConfig(
                dataset_key=stream_label,
                csv_path=streaming_file or Path("microphone"),
                report_label=stream_label,
                test_category="streaming",
                benchmark_kind="streaming",
                language=streaming_language,
            )
            if streaming_source == "file":
                if streaming_file is None:
                    raise ValueError("Streaming file is required when streaming_source='file'")
                sample_path = streaming_file
                sample_id = streaming_file.stem
            else:
                sample_path = Path("microphone")
                sample_id = "microphone"

            sample = BenchmarkSample(
                sample_id=sample_id,
                dataset_key=dataset_config.dataset_key,
                dataset_label=dataset_config.report_label,
                test_category=dataset_config.test_category,
                benchmark_kind=dataset_config.benchmark_kind,
                file_path=sample_path,
                reference_text="",
            )
            samples = [sample]
            state.total_samples += len(samples)

            self._emit("")
            self._emit(
                f"[STREAMING] source={streaming_source} language={streaming_language} diarization_enabled={diarization_enabled}"
            )
            if mode == TEST_MODE_PARALLEL:
                self._run_parallel_dataset(
                    dataset_config,
                    samples,
                    state,
                    stop_event,
                    api_processing_type,
                    streaming_source=streaming_source,
                    diarization_enabled=diarization_enabled,
                )
            else:
                self._run_streaming_dataset(
                    dataset_config,
                    samples,
                    state,
                    stop_event,
                    api_processing_type,
                    streaming_source=streaming_source,
                    diarization_enabled=diarization_enabled,
                )
        else:
            for dataset_config in dataset_configs:
                if stop_event.is_set():
                    state.interrupted = True
                    break

                self._emit("")
                self._emit(f"[DATASET] {dataset_config.dataset_key} -> {dataset_config.csv_path}")

                samples = load_samples_from_csv(dataset_config.csv_path, dataset_config)
                if max_samples is not None and max_samples >= 0:
                    samples = samples[:max_samples]
                state.total_samples += len(samples)

                if api_processing_type == API_TYPE_STREAMING:
                    self._emit(
                        f"[STREAM-CONFIG] language={dataset_config.language} diarization_enabled={dataset_config.benchmark_kind == 'diarization'}"
                    )
                    if mode == TEST_MODE_PARALLEL:
                        self._run_parallel_dataset(dataset_config, samples, state, stop_event, api_processing_type)
                    else:
                        self._run_streaming_dataset(dataset_config, samples, state, stop_event, api_processing_type)
                elif api_processing_type == API_TYPE_SYNC:
                    if not self.sync_model_id:
                        raise RuntimeError("ASR_MODEL_ID is required for Synchronous ASR (REST) mode")

                    pipeline_payload = _build_pipeline_config_payload(dataset_config)
                    pipeline_payload["diarization_enabled"] = diarization_enabled
                    pipeline_status_code, pipeline_message = self.client.configure_pipeline(pipeline_payload)
                    self._emit(
                        f"[PIPELINE] OK {pipeline_status_code} language={dataset_config.language} diarization_enabled={pipeline_payload['diarization_enabled']} {pipeline_message}"
                    )

                    select_payload = _build_select_asr_payload(dataset_config, self.sync_model_id)
                    select_status_code, select_message = self.client.select_asr(select_payload)
                    self._emit(
                        f"[ASR-SELECT] OK {select_status_code} model_id={self.sync_model_id} language={dataset_config.language} {select_message}"
                    )

                    if mode == TEST_MODE_PARALLEL:
                        self._run_parallel_dataset(dataset_config, samples, state, stop_event, api_processing_type)
                    else:
                        self._run_sync_dataset(dataset_config, samples, state, stop_event, api_processing_type)
                else:
                    pipeline_payload = _build_pipeline_config_payload(dataset_config)
                    pipeline_payload["diarization_enabled"] = diarization_enabled
                    pipeline_status_code, pipeline_message = self.client.configure_pipeline(pipeline_payload)
                    self._emit(
                        f"[PIPELINE] OK {pipeline_status_code} language={dataset_config.language} diarization_enabled={pipeline_payload['diarization_enabled']} {pipeline_message}"
                    )
                    if mode == TEST_MODE_PARALLEL:
                        self._run_parallel_dataset(dataset_config, samples, state, stop_event, api_processing_type)
                    else:
                        self._run_batch_dataset(dataset_config, samples, state, stop_event, api_processing_type)

        if stop_event.is_set():
            state.interrupted = True

        state.finalize()
        self.report_writer.append_summary(state)
        elapsed = time.perf_counter() - started
        self._emit("")
        self._emit(
            f"[DONE] completed={state.completed_samples}/{state.total_samples} passed={state.succeeded_samples} failed={state.failed_samples} interrupted={state.interrupted} elapsed={elapsed:.1f}s"
        )
        return state

    def _run_batch_dataset(
        self,
        dataset_config: DatasetConfig,
        samples: List[BenchmarkSample],
        state: MasterState,
        stop_event: threading.Event,
        api_processing_type: str,
    ) -> None:
        for index, sample in enumerate(samples, start=1):
            if stop_event.is_set():
                return
            result = self._evaluate_sample(sample, dataset_config, stop_event, mode=TEST_MODE_SEQUENTIAL, api_processing_type=api_processing_type)
            self._after_result(result, state, index=index, total=len(samples))

    def _run_streaming_dataset(
        self,
        dataset_config: DatasetConfig,
        samples: List[BenchmarkSample],
        state: MasterState,
        stop_event: threading.Event,
        api_processing_type: str,
        *,
        streaming_source: str = "microphone",
        diarization_enabled: bool = False,
    ) -> None:
        for index, sample in enumerate(samples, start=1):
            if stop_event.is_set():
                return
            result = self._evaluate_sample(
                sample,
                dataset_config,
                stop_event,
                mode=TEST_MODE_SEQUENTIAL,
                api_processing_type=api_processing_type,
                streaming_source=streaming_source,
                diarization_enabled=diarization_enabled,
            )
            self._after_result(result, state, index=index, total=len(samples))

    def _run_sync_dataset(
        self,
        dataset_config: DatasetConfig,
        samples: List[BenchmarkSample],
        state: MasterState,
        stop_event: threading.Event,
        api_processing_type: str,
    ) -> None:
        for index, sample in enumerate(samples, start=1):
            if stop_event.is_set():
                return
            result = self._evaluate_sample(sample, dataset_config, stop_event, mode=TEST_MODE_SEQUENTIAL, api_processing_type=api_processing_type)
            self._after_result(result, state, index=index, total=len(samples))

    def _run_parallel_dataset(
        self,
        dataset_config: DatasetConfig,
        samples: List[BenchmarkSample],
        state: MasterState,
        stop_event: threading.Event,
        api_processing_type: str,
        *,
        streaming_source: str = "microphone",
        diarization_enabled: bool = False,
    ) -> None:
        with ThreadPoolExecutor(max_workers=max(1, self.concurrency)) as executor:
            future_map = {
                executor.submit(
                    self._evaluate_sample,
                    sample,
                    dataset_config,
                    stop_event,
                    TEST_MODE_PARALLEL,
                    api_processing_type,
                    streaming_source,
                    diarization_enabled,
                ): sample
                for sample in samples
            }
            completed = 0
            for future in as_completed(future_map):
                completed += 1
                if stop_event.is_set():
                    return
                sample = future_map[future]
                try:
                    result = future.result()
                except KeyboardInterrupt:
                    stop_event.set()
                    return
                except Exception as exc:
                    result = MasterResult(
                        sample_id=sample.sample_id,
                        dataset_key=sample.dataset_key,
                        dataset_label=sample.dataset_label,
                        mode=TEST_MODE_PARALLEL,
                        benchmark_kind=sample.benchmark_kind,
                        file_path=str(sample.file_path),
                        reference_text=sample.reference_text,
                        status="failed",
                        error_stage="future",
                        error_code=exc.__class__.__name__,
                        error_message=str(exc),
                        raw_response_text=str(exc),
                        debug_traceback=traceback.format_exc(),
                    )
                self._after_result(result, state, index=completed, total=len(samples))

    def _after_result(self, result: MasterResult, state: MasterState, *, index: int, total: int) -> None:
        state.update(result)
        self.report_writer.append_row(result)
        status_label = "PASS" if result.status in {"passed", "completed"} else "FAIL"
        wer_text = f"WER={result.wer:.4f}" if result.wer is not None else "WER=n/a"
        der_text = f"DER={result.der:.4f}" if result.der is not None else "DER=n/a"
        self._emit(
            f"[SAMPLE {index}/{total}] {status_label} dataset={result.dataset_key} sample_id={result.sample_id} job_id={result.job_id or 'n/a'} {wer_text} {der_text} total={result.total_latency_ms:.1f}ms"
        )
        if result.status not in {"passed", "completed"}:
            self._emit(
                f"  -> stage={result.error_stage or 'unknown'} code={result.error_code or 'n/a'} message={result.error_message}"
            )

    def _evaluate_sample(
        self,
        sample: BenchmarkSample,
        dataset_config: DatasetConfig,
        stop_event: threading.Event,
        mode: str,
        api_processing_type: str,
        streaming_source: str = "microphone",
        diarization_enabled: bool = False,
    ) -> MasterResult:
        if api_processing_type == API_TYPE_STREAMING:
            return self._evaluate_streaming_sample(
                sample,
                dataset_config,
                stop_event,
                mode,
                streaming_source=streaming_source,
                diarization_enabled=diarization_enabled,
            )
        if api_processing_type == API_TYPE_SYNC:
            return self._evaluate_sync_sample(sample, dataset_config, stop_event, mode)
        return self._evaluate_batch_sample(sample, dataset_config, stop_event, mode)

    def _cleanup_job_if_needed(self, job_id: str) -> None:
        if not self.delete_jobs_after_run or not job_id:
            return
        try:
            status_code, response_text = self.client.delete_job(job_id)
            self._emit(f"[JOB-DELETE] OK {status_code} job_id={job_id} {response_text}")
        except Exception as exc:
            self._emit(f"[JOB-DELETE] FAIL job_id={job_id} {exc}")

    def _evaluate_youtube_sample(
        self,
        sample: BenchmarkSample,
        dataset_config: DatasetConfig,
        stop_event: threading.Event,
        mode: str,
        *,
        youtube_url: str,
    ) -> MasterResult:
        started_at = time.perf_counter()
        job_id = ""
        poll_status_code = 0

        try:
            if stop_event.is_set():
                raise KeyboardInterrupt("Run interrupted")

            self._emit("[YOUTUBE] Starting transcription")
            response, submit_latency_ms, contract_status, contract_message = self.client.transcribe_youtube_contract(youtube_url)
            submit_status_code = response.status_code

            if submit_status_code not in {200, 202}:
                response_text = response.text.strip()
                return MasterResult(
                    sample_id=sample.sample_id,
                    dataset_key=sample.dataset_key,
                    dataset_label=sample.dataset_label,
                    mode=mode,
                    benchmark_kind=sample.benchmark_kind,
                    file_path=youtube_url,
                    reference_text=sample.reference_text,
                    status="failed",
                    api_endpoint="/transcribe/youtube",
                    submit_status_code=submit_status_code,
                    total_latency_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                    api_response_json=response_text,
                    contract_status=contract_status,
                    contract_message=contract_message,
                    error_stage="transcribe",
                    error_code=str(submit_status_code),
                    error_message=f"YouTube transcribe failed with HTTP {submit_status_code}: {response_text or 'empty response'}",
                    raw_response_text=response_text,
                )

            try:
                payload = response.json()
                if not isinstance(payload, dict):
                    payload = {"raw": payload}
            except Exception:
                response_text = response.text.strip()
                payload = {"text": response_text}

            job_id = extract_job_id_from_response(response, payload)
            final_payload = payload
            processing_latency_ms = 0.0

            if job_id and (submit_status_code == 202 or not _extract_transcript_text(payload)):
                completed_payload, poll_status_code, poll_elapsed_ms = self.client.poll_job(
                    job_id=job_id,
                    poll_interval_sec=self.poll_interval_sec,
                    max_wait_sec=self.max_wait_sec,
                    stop_event=stop_event,
                )
                final_payload = completed_payload
                processing_latency_ms = poll_elapsed_ms

            job_status = _extract_job_status(final_payload) or "completed"
            if job_status not in {"completed", "partial"}:
                response_text = _safe_json_dumps(final_payload)
                return MasterResult(
                    sample_id=sample.sample_id,
                    dataset_key=sample.dataset_key,
                    dataset_label=sample.dataset_label,
                    mode=mode,
                    benchmark_kind=sample.benchmark_kind,
                    file_path=youtube_url,
                    reference_text=sample.reference_text,
                    status="failed",
                    api_endpoint="/transcribe/youtube",
                    job_id=job_id,
                    job_status=job_status,
                    submit_status_code=submit_status_code,
                    poll_status_code=poll_status_code,
                    submit_latency_ms=round(submit_latency_ms, 3),
                    processing_latency_ms=round(processing_latency_ms, 3),
                    total_latency_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                    api_response_json=response_text,
                    contract_status=contract_status,
                    contract_message=contract_message,
                    error_stage="job_status",
                    error_code=job_status.upper(),
                    error_message=f"Job status: {job_status}",
                    raw_response_text=response_text,
                )

            transcript_text = _extract_transcript_text(final_payload) or response.text.strip()
            api_segments = _extract_segments(final_payload)
            total_latency_ms = (time.perf_counter() - started_at) * 1000.0

            result = MasterResult(
                sample_id=sample.sample_id,
                dataset_key=sample.dataset_key,
                dataset_label=sample.dataset_label,
                mode=mode,
                benchmark_kind=sample.benchmark_kind,
                file_path=youtube_url,
                reference_text=sample.reference_text,
                status="completed",
                api_endpoint="/transcribe/youtube",
                job_id=job_id,
                job_status=job_status,
                submit_status_code=submit_status_code,
                poll_status_code=poll_status_code,
                submit_latency_ms=round(submit_latency_ms, 3),
                processing_latency_ms=round(processing_latency_ms, 3),
                total_latency_ms=round(total_latency_ms, 3),
                hypothesis_text=transcript_text,
                api_response_json=_safe_json_dumps(final_payload),
                api_segments_json=_safe_json_dumps(api_segments),
                contract_status=contract_status,
                contract_message=contract_message,
                comparison_status="youtube_completed",
                raw_response_text=response.text,
            )

            self._emit(f"[COMPLETED] youtube job={job_id or 'n/a'}")
            return result

        except KeyboardInterrupt:
            raise
        except Exception as exc:
            return MasterResult(
                sample_id=sample.sample_id,
                dataset_key=sample.dataset_key,
                dataset_label=sample.dataset_label,
                mode=mode,
                benchmark_kind=sample.benchmark_kind,
                file_path=youtube_url,
                reference_text=sample.reference_text,
                status="failed",
                api_endpoint="/transcribe/youtube",
                job_id=job_id,
                total_latency_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                error_stage="youtube",
                error_code=exc.__class__.__name__,
                error_message=str(exc),
                raw_response_text=str(exc),
                debug_traceback=traceback.format_exc(),
            )

    def _evaluate_sync_sample(
        self,
        sample: BenchmarkSample,
        dataset_config: DatasetConfig,
        stop_event: threading.Event,
        mode: str,
    ) -> MasterResult:
        started_at = time.perf_counter()

        if not sample.file_path.exists():
            return MasterResult(
                sample_id=sample.sample_id,
                dataset_key=sample.dataset_key,
                dataset_label=sample.dataset_label,
                mode=mode,
                benchmark_kind=sample.benchmark_kind,
                file_path=str(sample.file_path),
                reference_text=sample.reference_text,
                status="failed",
                error_stage="file_check",
                error_code="FILE_NOT_FOUND",
                error_message=f"Audio file not found: {sample.file_path}",
            )

        try:
            if stop_event.is_set():
                raise KeyboardInterrupt("Run interrupted")

            self._emit(f"[SAMPLE {sample.sample_id}] Khởi chạy")
            self._emit("[TRANSCRIBE] Starting REST transcription")
            # Build optional per-request pipeline fields if provided in sample metadata
            extra_form: Dict[str, Any] = {}
            for field in ("beam_size", "vad_filter", "preprocess_audio"):
                try:
                    v = sample.metadata.get(field)
                except Exception:
                    v = None
                if v is not None:
                    extra_form[field] = v

            if not extra_form:
                extra_form = None

            transcribe_response, transcribe_latency_ms, contract_status, contract_message = self.client.transcribe_file_contract(sample.file_path, extra_form=extra_form)
            transcribe_status_code = transcribe_response.status_code

            if transcribe_status_code not in {200, 202}:
                response_text = transcribe_response.text.strip()
                return MasterResult(
                    sample_id=sample.sample_id,
                    dataset_key=sample.dataset_key,
                    dataset_label=sample.dataset_label,
                    mode=mode,
                    benchmark_kind=sample.benchmark_kind,
                    file_path=str(sample.file_path),
                    reference_text=sample.reference_text,
                    status="failed",
                    api_endpoint="/transcribe/file",
                    submit_status_code=transcribe_status_code,
                    total_latency_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                    api_response_json=response_text,
                    contract_status=contract_status,
                    contract_message=contract_message,
                    error_stage="transcribe",
                    error_code=str(transcribe_status_code),
                    error_message=f"Transcribe failed with HTTP {transcribe_status_code}: {response_text or 'empty response'}",
                    raw_response_text=response_text,
                )

            try:
                payload = transcribe_response.json()
                if not isinstance(payload, dict):
                    payload = {"raw": payload}
            except Exception:
                response_text = transcribe_response.text.strip()
                payload = {"text": response_text}

            transcript_text = _extract_transcript_text(payload) or transcribe_response.text.strip()
            api_segments = _extract_segments(payload)

            total_latency_ms = (time.perf_counter() - started_at) * 1000.0
            audio_duration_seconds = _read_audio_duration_seconds(sample.file_path)
            rtf = None
            if audio_duration_seconds and audio_duration_seconds > 0:
                rtf = round((total_latency_ms / 1000.0) / audio_duration_seconds, 6)

            result = MasterResult(
                sample_id=sample.sample_id,
                dataset_key=sample.dataset_key,
                dataset_label=sample.dataset_label,
                mode=mode,
                benchmark_kind=sample.benchmark_kind,
                file_path=str(sample.file_path),
                reference_text=sample.reference_text,
                status="completed",
                api_endpoint="/transcribe/file",
                job_id=extract_job_id_from_response(transcribe_response, payload) or self.sync_model_id,
                submit_status_code=transcribe_status_code,
                processing_latency_ms=round(transcribe_latency_ms, 3),
                total_latency_ms=round(total_latency_ms, 3),
                audio_duration_seconds=round(audio_duration_seconds, 6) if audio_duration_seconds is not None else None,
                rtf=rtf,
                hypothesis_text=transcript_text,
                api_response_json=_safe_json_dumps(payload),
                api_segments_json=_safe_json_dumps(api_segments),
                contract_status=contract_status,
                contract_message=contract_message,
                comparison_status="transcript_present",
                raw_response_text=transcribe_response.text,
            )

            if dataset_config.benchmark_kind == "diarization" and sample.timestamps_start:
                der_score, der_miss, der_fa, der_conf = compute_der_from_intervals(
                    sample.timestamps_start,
                    sample.timestamps_end,
                    sample.speakers,
                    api_segments,
                )
                result.der = der_score
                result.der_miss = der_miss
                result.der_false_alarm = der_fa
                result.der_confusion = der_conf
                result.comparison_status = "der_computed" if der_score is not None else "der_unavailable"
                if der_score is None:
                    result.status = "failed"
                    result.error_stage = "der"
                    result.error_code = "DER_UNAVAILABLE"
                    result.error_message = "Khong the tinh DER tu REST response"
            else:
                normalized_reference = normalize_text_for_wer(sample.reference_text)
                normalized_hypothesis = normalize_text_for_wer(transcript_text)
                if not normalized_reference or not normalized_hypothesis:
                    result.status = "failed"
                    result.error_stage = "validate"
                    result.error_code = "EMPTY_TEXT"
                    result.error_message = "Reference hoac transcript rong sau chuan hoa"
                else:
                    wer_metric = compute_wer_metrics([normalized_reference], [normalized_hypothesis])
                    result.wer = round(float(wer_metric.value), 6)
                    result.reference_word_count = int(wer_metric.total_words)
                    result.substitutions = int(wer_metric.substitutions)
                    result.deletions = int(wer_metric.deletions)
                    result.insertions = int(wer_metric.insertions)

            self._emit(f"[COMPLETED] rest session={self.sync_model_id or 'n/a'} sample={sample.sample_id}")
            return result

        except KeyboardInterrupt:
            raise
        except Exception as exc:
            return MasterResult(
                sample_id=sample.sample_id,
                dataset_key=sample.dataset_key,
                dataset_label=sample.dataset_label,
                mode=mode,
                benchmark_kind=sample.benchmark_kind,
                file_path=str(sample.file_path),
                reference_text=sample.reference_text,
                status="failed",
                total_latency_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                error_stage="transcribe",
                error_code=exc.__class__.__name__,
                error_message=str(exc),
                raw_response_text=str(exc),
                debug_traceback=traceback.format_exc(),
            )

    def _evaluate_batch_sample(
        self,
        sample: BenchmarkSample,
        dataset_config: DatasetConfig,
        stop_event: threading.Event,
        mode: str,
    ) -> MasterResult:
        started_at = time.perf_counter()
        submit_status_code = 0
        poll_status_code = 0
        job_id = ""

        if not sample.file_path.exists():
            return MasterResult(
                sample_id=sample.sample_id,
                dataset_key=sample.dataset_key,
                dataset_label=sample.dataset_label,
                mode=mode,
                benchmark_kind=sample.benchmark_kind,
                file_path=str(sample.file_path),
                reference_text=sample.reference_text,
                status="failed",
                api_endpoint="/jobs/upload",
                error_stage="file_check",
                error_code="FILE_NOT_FOUND",
                error_message=f"Audio file not found: {sample.file_path}",
            )

        try:
            if stop_event.is_set():
                raise KeyboardInterrupt("Run interrupted")

            self._emit(f"[SAMPLE {sample.sample_id}] Khởi chạy")
            self._emit("[SUBMITTING...]")
            submit_response, submit_latency_ms, contract_status, contract_message = self.client.upload_file_contract(sample.file_path)
            submit_status_code = submit_response.status_code

            if submit_status_code not in {200, 202}:
                try:
                    payload = submit_response.json()
                except Exception:
                    payload = {}
                error_message = _extract_error_message(payload) if isinstance(payload, dict) else ""
                error_message = error_message or submit_response.text or f"HTTP {submit_status_code}"
                return MasterResult(
                    sample_id=sample.sample_id,
                    dataset_key=sample.dataset_key,
                    dataset_label=sample.dataset_label,
                    mode=mode,
                    benchmark_kind=sample.benchmark_kind,
                    file_path=str(sample.file_path),
                    reference_text=sample.reference_text,
                    status="failed",
                    api_endpoint="/jobs/upload",
                    submit_status_code=submit_status_code,
                    total_latency_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                    api_response_json=_safe_json_dumps(payload),
                    contract_status=contract_status,
                    contract_message=contract_message,
                    error_stage="submit",
                    error_code=str(submit_status_code),
                    error_message=f"Upload failed with HTTP {submit_status_code}: {error_message}",
                    raw_response_text=submit_response.text,
                )

            self._emit(f"[SUBMIT-OK {submit_status_code}]")

            submit_payload: Dict[str, Any] = {}
            submit_text = submit_response.text.strip()
            if submit_text:
                try:
                    submit_payload = submit_response.json()
                    if not isinstance(submit_payload, dict):
                        submit_payload = {"raw": submit_payload}
                except Exception as exc:
                    return MasterResult(
                        sample_id=sample.sample_id,
                        dataset_key=sample.dataset_key,
                        dataset_label=sample.dataset_label,
                        mode=mode,
                        benchmark_kind=sample.benchmark_kind,
                        file_path=str(sample.file_path),
                        reference_text=sample.reference_text,
                        status="failed",
                        api_endpoint="/jobs/upload",
                        submit_status_code=submit_status_code,
                        total_latency_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                        api_response_json=submit_response.text,
                        contract_status=contract_status,
                        contract_message=contract_message,
                        error_stage="submit_parse",
                        error_code="INVALID_JSON",
                        error_message=f"Upload response is not valid JSON: {exc}",
                        raw_response_text=submit_response.text,
                        debug_traceback=traceback.format_exc(),
                    )

            job_id = extract_job_id_from_response(submit_response, submit_payload)

            if not job_id:
                response_text = submit_response.text.strip()
                self._cleanup_job_if_needed(job_id)
                return MasterResult(
                    sample_id=sample.sample_id,
                    dataset_key=sample.dataset_key,
                    dataset_label=sample.dataset_label,
                    mode=mode,
                    benchmark_kind=sample.benchmark_kind,
                    file_path=str(sample.file_path),
                    reference_text=sample.reference_text,
                    status="failed",
                    api_endpoint="/jobs/upload",
                    submit_status_code=submit_status_code,
                    total_latency_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                    api_response_json=submit_response.text,
                    contract_status=contract_status,
                    contract_message=contract_message,
                    error_stage="submit",
                    error_code="MISSING_JOB_ID",
                    error_message=f"Upload response did not provide a job id: {response_text or 'empty response'}",
                    raw_response_text=submit_response.text,
                )

            if job_id:
                poll_iteration = 1
                self._emit(f"[POLLING Job {job_id}... (Lần đếm {poll_iteration})]")
                completed_payload, poll_status_code, poll_elapsed_ms = self.client.poll_job(
                    job_id=job_id,
                    poll_interval_sec=self.poll_interval_sec,
                    max_wait_sec=self.max_wait_sec,
                    stop_event=stop_event,
                )
            else:
                completed_payload = submit_payload if isinstance(submit_payload, dict) else {}
                poll_status_code = submit_status_code
                poll_elapsed_ms = 0.0

            job_status = _extract_job_status(completed_payload) or "completed"
            transcript_text = _extract_transcript_text(completed_payload)
            api_segments = _extract_segments(completed_payload)

            total_latency_ms = (time.perf_counter() - started_at) * 1000.0
            processing_latency_ms = max(0.0, total_latency_ms - submit_latency_ms)
            audio_duration_seconds = _read_audio_duration_seconds(sample.file_path)
            rtf = None
            if audio_duration_seconds and audio_duration_seconds > 0:
                rtf = round((processing_latency_ms / 1000.0) / audio_duration_seconds, 6)

            if job_status != "completed":
                self._cleanup_job_if_needed(job_id)
                return MasterResult(
                    sample_id=sample.sample_id,
                    dataset_key=sample.dataset_key,
                    dataset_label=sample.dataset_label,
                    mode=mode,
                    benchmark_kind=sample.benchmark_kind,
                    file_path=str(sample.file_path),
                    reference_text=sample.reference_text,
                    status="failed",
                    api_endpoint="/jobs/upload",
                    job_id=job_id,
                    job_status=job_status,
                    submit_status_code=submit_status_code,
                    poll_status_code=poll_status_code,
                    submit_latency_ms=round(submit_latency_ms, 3),
                    processing_latency_ms=round(processing_latency_ms, 3),
                    total_latency_ms=round(total_latency_ms, 3),
                    audio_duration_seconds=round(audio_duration_seconds, 6) if audio_duration_seconds is not None else None,
                    rtf=rtf,
                    hypothesis_text=transcript_text,
                    api_response_json=_safe_json_dumps(completed_payload),
                    api_segments_json=_safe_json_dumps(api_segments),
                    contract_status=contract_status,
                    contract_message=contract_message,
                    error_stage="job_status",
                    error_code=job_status.upper(),
                    error_message=f"Job status: {job_status}",
                    raw_response_text=_safe_json_dumps(completed_payload),
                )

            self._cleanup_job_if_needed(job_id)

            result = MasterResult(
                sample_id=sample.sample_id,
                dataset_key=sample.dataset_key,
                dataset_label=sample.dataset_label,
                mode=mode,
                benchmark_kind=sample.benchmark_kind,
                file_path=str(sample.file_path),
                reference_text=sample.reference_text,
                status="passed",
                api_endpoint="/jobs/upload",
                job_id=job_id,
                job_status=job_status,
                submit_status_code=submit_status_code,
                poll_status_code=poll_status_code,
                submit_latency_ms=round(submit_latency_ms, 3),
                processing_latency_ms=round(processing_latency_ms, 3),
                total_latency_ms=round(total_latency_ms, 3),
                audio_duration_seconds=round(audio_duration_seconds, 6) if audio_duration_seconds is not None else None,
                rtf=rtf,
                hypothesis_text=transcript_text,
                api_response_json=_safe_json_dumps(completed_payload),
                api_segments_json=_safe_json_dumps(api_segments),
                contract_status=contract_status,
                contract_message=contract_message,
                comparison_status="transcript_present",
            )

            if dataset_config.benchmark_kind == "diarization":
                der_score, der_miss, der_fa, der_conf = compute_der_from_intervals(
                    sample.timestamps_start,
                    sample.timestamps_end,
                    sample.speakers,
                    api_segments,
                )
                result.der = der_score
                result.der_miss = der_miss
                result.der_false_alarm = der_fa
                result.der_confusion = der_conf
                result.comparison_status = "der_computed" if der_score is not None else "der_unavailable"
                if der_score is None:
                    result.status = "failed"
                    result.error_stage = "der"
                    result.error_code = "DER_UNAVAILABLE"
                    result.error_message = "Khong the tinh DER tu du lieu tham chieu/API"
            else:
                normalized_reference = normalize_text_for_wer(sample.reference_text)
                normalized_hypothesis = normalize_text_for_wer(transcript_text)
                if not normalized_reference or not normalized_hypothesis:
                    result.status = "failed"
                    result.error_stage = "validate"
                    result.error_code = "EMPTY_TEXT"
                    result.error_message = "Reference hoac transcript rong sau chuan hoa"
                else:
                    wer_metric = compute_wer_metrics([normalized_reference], [normalized_hypothesis])
                    result.wer = round(float(wer_metric.value), 6)
                    result.reference_word_count = int(wer_metric.total_words)
                    result.substitutions = int(wer_metric.substitutions)
                    result.deletions = int(wer_metric.deletions)
                    result.insertions = int(wer_metric.insertions)

            self._emit(f"[COMPLETED] Job {job_id or 'n/a'}")
            return result

        except KeyboardInterrupt:
            raise
        except Exception as exc:
            return MasterResult(
                sample_id=sample.sample_id,
                dataset_key=sample.dataset_key,
                dataset_label=sample.dataset_label,
                mode=mode,
                benchmark_kind=sample.benchmark_kind,
                file_path=str(sample.file_path),
                reference_text=sample.reference_text,
                status="failed",
                job_id=job_id,
                submit_status_code=submit_status_code,
                poll_status_code=poll_status_code,
                total_latency_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                error_stage="exception",
                error_code=exc.__class__.__name__,
                error_message=str(exc),
                raw_response_text=str(exc),
                debug_traceback=traceback.format_exc(),
            )

    def _evaluate_streaming_sample(
        self,
        sample: BenchmarkSample,
        dataset_config: DatasetConfig,
        stop_event: threading.Event,
        mode: str,
        *,
        streaming_source: str = "microphone",
        diarization_enabled: bool = False,
    ) -> MasterResult:
        started_at = time.perf_counter()
        session_id = f"sess_{sample.sample_id}_{int(time.time())}"
        if streaming_source == "file" and not sample.file_path.exists():
            return MasterResult(
                sample_id=sample.sample_id,
                dataset_key=sample.dataset_key,
                dataset_label=sample.dataset_label,
                mode=mode,
                benchmark_kind=sample.benchmark_kind,
                file_path=str(sample.file_path),
                reference_text=sample.reference_text,
                status="failed",
                api_endpoint="/api/v1/asr/stream",
                job_id=session_id,
                error_stage="file_check",
                error_code="FILE_NOT_FOUND",
                error_message=f"Audio file not found: {sample.file_path}",
            )

        try:
            if streaming_source == "file":
                transcript = self.client.stream_wav_file(
                    sample.file_path,
                    session_id=session_id,
                    language=dataset_config.language,
                    diarization_enabled=diarization_enabled,
                    stop_event=stop_event,
                    log_sink=self._emit,
                    ui_event_sink=self.ui_event_sink,
                )
            else:
                transcript = self.client.stream_microphone(
                    session_id=session_id,
                    language=dataset_config.language,
                    diarization_enabled=diarization_enabled,
                    stop_event=stop_event,
                    log_sink=self._emit,
                    ui_event_sink=self.ui_event_sink,
                )

            total_latency_ms = (time.perf_counter() - started_at) * 1000.0
            audio_duration_seconds = transcript.get("audio_duration_seconds") or _read_audio_duration_seconds(sample.file_path)
            transcript_text = transcript.get("final_text", "")
            api_segments = transcript.get("segments", [])
            raw_response_text = "\n".join(transcript.get("raw_messages", []))

            result = MasterResult(
                sample_id=sample.sample_id,
                dataset_key=sample.dataset_key,
                dataset_label=sample.dataset_label,
                mode=mode,
                benchmark_kind=sample.benchmark_kind,
                file_path=str(sample.file_path),
                reference_text=sample.reference_text,
                status="completed",
                api_endpoint="/api/v1/asr/stream",
                job_id=session_id,
                job_status="completed",
                submit_status_code=101,
                poll_status_code=0,
                submit_latency_ms=0.0,
                processing_latency_ms=round(total_latency_ms, 3),
                total_latency_ms=round(total_latency_ms, 3),
                audio_duration_seconds=round(audio_duration_seconds, 6) if audio_duration_seconds is not None else None,
                rtf=round((total_latency_ms / 1000.0) / audio_duration_seconds, 6) if audio_duration_seconds and audio_duration_seconds > 0 else None,
                hypothesis_text=transcript_text,
                api_response_json=_safe_json_dumps({"session_id": session_id, "segments": api_segments, "latest_interim": transcript.get("latest_interim", "")}),
                api_segments_json=_safe_json_dumps(api_segments),
                comparison_status="streaming_only",
                raw_response_text=raw_response_text,
            )

            self._emit(f"[COMPLETED] streaming session={session_id}")
            return result

        except KeyboardInterrupt:
            raise
        except Exception as exc:
            return MasterResult(
                sample_id=sample.sample_id,
                dataset_key=sample.dataset_key,
                dataset_label=sample.dataset_label,
                mode=mode,
                benchmark_kind=sample.benchmark_kind,
                file_path=str(sample.file_path),
                reference_text=sample.reference_text,
                status="failed",
                api_endpoint="/api/v1/asr/stream",
                job_id=session_id,
                total_latency_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                error_stage="streaming",
                error_code=exc.__class__.__name__,
                error_message=str(exc),
                raw_response_text=str(exc),
                debug_traceback=traceback.format_exc(),
            )

    def _emit(self, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_sink(f"[{timestamp}] {message}")
