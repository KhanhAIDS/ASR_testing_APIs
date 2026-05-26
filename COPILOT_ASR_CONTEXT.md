# ASR Testing APIs — Copilot Context

**START HERE.** This is your authoritative reference. Use this file first; only read source files when verifying behavior or modifying code.

---

## 1. Cách làm việc nhanh

- [- CURRENT TARGET -] Phase 4: Integration testing, live-server verification, and edge-case hardening.
- Bắt đầu từ [01.SRS-Audio-ASR.md](01.SRS-Audio-ASR.md) và [openapi.json](openapi.json).
- Ưu tiên làm việc trên những file hoạt động trong `scripts/` (ví dụ: [scripts/api_client.py](scripts/api_client.py), [scripts/api_test_engine.py](scripts/api_test_engine.py), [scripts/metrics_utils.py](scripts/metrics_utils.py), [scripts/test_models_and_reports.py](scripts/test_models_and_reports.py), [scripts/run_api_gui.py](scripts/run_api_gui.py), [scripts/response_utils.py](scripts/response_utils.py), [scripts/terminal_smoke_test.py](scripts/terminal_smoke_test.py)), nhưng không bị giới hạn chỉ vào chúng — mở rộng phạm vi khi cần để giữ modularity và code health.
- Ưu tiên luồng: `/transcribe/file` -> `/jobs/upload` -> `GET /jobs/{job_id}` -> DER -> `/pipeline/config` + `/asr/select` -> `/transcribe/youtube`.
- Khi sửa code, giữ thay đổi nhỏ, có mục tiêu, và kiểm tra ngay sau mỗi chỉnh sửa. Allow creating new files when necessary for proper modularization and system scalability. Avoid creating empty or redundant boilerplate files like generic __init__.py unless required by the runtime environment.
- Batch/sync có thể nhận `job_id` từ JSON lồng nhau, header `Location` / `X-Job-Id`, hoặc body mỏng chỉ có status/text.
- Ghi chú này là để Copilot làm việc đúng phạm vi của repo hiện tại; dùng nó làm hướng dẫn chứ không phải tuyệt đối.

**Active codebase status (Hardened & Integrated):**
- Added `scripts/response_utils.py` with `extract_job_id_from_response()` to centralize robust job-id and meeting-id extraction from headers and nested JSON response payloads.
- `scripts/api_client.py` updated to accept per-request multipart form fields (e.g. `extra_form`) so pipeline/model overrides can be sent with `POST /transcribe/file`.
- `scripts/api_test_engine.py` updated to pass per-sample pipeline fields to `transcribe_file`, support ad-hoc streaming audio file input, and use the centralized job-id extractor.
- `scripts/run_api_gui.py` updated to add streaming audio input and streaming language options and to align UI enable/disable semantics with engine behavior.
- `scripts/terminal_smoke_test.py` houses 11 offline contract validation cases, ensuring correctness of client-side error handling, JSON shape parsing, and header mapping.

---

## 2. What This Workspace Is

This repo is a **test harness for ASR (Automatic Speech Recognition) API validation**.

**Workflow:**
1. Read `01.SRS-Audio-ASR.md` for business requirements
2. Read `openapi.json` for endpoint contract
3. Use `scripts/` to execute contract checks, ASR accuracy validation, diarization checks, report generation

**Core Principle:** SRS → defines requirements | OpenAPI → defines endpoints | Test plan → maps requirement → endpoint → assertion

---

## 3. Ground Truth Sources

- `01.SRS-Audio-ASR.md` — Business/technical requirements
- `openapi.json` — Actual endpoint contract surface (Ground Truth)

> [!WARNING]
> **Prefix Route Conflict**: The SRS describes endpoints prefixed with `/api/v1/asr/` (e.g., `/api/v1/asr/batch`). The actual server `openapi.json` and our active `scripts/` utilize root-level routes (e.g., `/jobs/upload`). **Always prioritize openapi.json and the active codebase pathing.**

---

## 4. Implementation Status

**Active & Fully Completed:**
- WER (Word Error Rate) computation on ASR datasets (`librispeech_other`, `librispeech_test_clean`, `vlsp2020_vinai_100h`).
- DER (Diarization Error Rate) computation on diarization datasets (`talkbank_callhome`).
- Latency and RTF (real-time factor) measurement.
- Report generation (Markdown + JSON snapshots + developer error log).
- YouTube Transcription (`/transcribe/youtube`) — fully implemented and tested.
- Tkinter GUI (`scripts/run_api_gui.py`) — full control panel supporting sequential and parallel benchmarks, streaming, and YouTube transcription.

**Incomplete / Needs Verification (Làm rồi nhưng chưa chạy test runtime với server thật):**
- Batch ASR via `/jobs/upload` — robustness improved by centralizing job-id extraction; client/server interaction still needs runtime validation.
- Synchronous file transcription via `/transcribe/file` — response-parsing hardened and per-request pipeline/model overrides supported via multipart `extra_form`; runtime verification pending.

**Not Yet Implemented / Out of Scope (Backend/Server capabilities not in OpenAPI or out of harness focus):**
- WebSocket streaming `/api/v1/asr/stream` — client-ready but NOT in OpenAPI.
- `hot_words` / vocabulary boosting — SRS has it, OpenAPI does not expose it clearly.
- `/summarize/speakers` & `/summarize/meeting` — out of active ASR testing harness scope.
- `noise_suppression` request handling — SRS has it, OpenAPI does not expose it clearly.

---

## 5. ASR Endpoints (Current OpenAPI Contract)

These endpoints matter for ASR testing and are actively supported by our test scripts:

- `POST /transcribe/file` — Synchronous file transcription
- `POST /jobs/upload` — Batch job submission
- `GET /jobs/{job_id}` — Poll job status
- `DELETE /jobs/{job_id}` — Cancel/Delete job
- `POST /transcribe/youtube` — YouTube URL transcription
- `POST /pipeline/config` — Configure ASR pipeline
- `POST /asr/select` — Select ASR model
- `GET /asr/config` — Get current config

---

## 6. Roadmap Items (Not Yet Grounded)

- `WebSocket /api/v1/asr/stream` — SRS describes; client supports; but not in OpenAPI.
- `hot_words` / vocabulary boosting — SRS has it; OpenAPI does not expose it clearly.
- `POST /summarize/speakers` & `POST /summarize/meeting` — not in OpenAPI or out of scope.
- `noise_suppression` request field — SRS has it; OpenAPI does not expose it clearly.

---

## 7. Active File Responsibilities

### 7.1 `scripts/api_client.py`

Owns all network calls and direct endpoint integrations.

**Key methods:**
- Health check via `/healthz`
- Pipeline config `/pipeline/config`
- ASR model selection `/asr/select`
- File upload `/jobs/upload` (multipart)
- Sync transcription `/transcribe/file` (multipart with `extra_form` parameters)
- YouTube transcription `/transcribe/youtube`
- Job polling `/jobs/{job_id}`
- Job deletion `/jobs/{job_id}`
- WebSocket streaming (if `ASR_STREAM_ENDPOINT` set)

---

### 7.2 `scripts/response_utils.py`

Owns robust response parsing and ID extraction logic.

**Key functions:**
- `extract_job_id_from_response(response, payload)`: Robustly parses response bodies (flat/nested JSON) and HTTP headers (`Location`, `X-Job-Id`, `Job-Id`, `Job-ID`, `X-Meeting-Id`, `Meeting-Id`) to retrieve job or meeting identifiers. Prevents client failures when backend schemas shift slightly.

---

### 7.3 `scripts/api_test_engine.py`

Owns benchmark execution and test orchestration.

**Key responsibilities:**
- Selects mode: batch, sync REST, streaming, or YouTube URL.
- Loads CSV-based datasets sequentially or in parallel.
- Passes per-sample metadata configuration (like `beam_size`, `vad_filter`, `preprocess_audio`) dynamically as multipart form data during synchronous file uploads.
- Computes real-time accuracy and performance metrics (WER, DER, Latency, RTF).
- Records execution progress and outputs master results and logs.

---

### 7.4 `scripts/test_models_and_reports.py`

Owns shared dataclasses, CSV loaders, path resolvers, and report writing.

**Key components:**
- Dataclasses: `DatasetConfig`, `BenchmarkSample`, `MasterResult`, `MasterState`.
- CSV loader with relative file path resolution.
- `MasterReportWriter`: Generates markdown summaries (`reports/master_test_report.md`) and diagnostic logs (`reports/master_dev_error.log`).

---

### 7.5 `scripts/metrics_utils.py`

Owns mathematical computations for ASR evaluations.

**Key metrics:**
- **WER (Word Error Rate)**: Computes word insertions, deletions, and substitutions via `jiwer`. Automatically normalizes text by removing speaker labels (e.g. `speaker_A:`) first.
- **DER (Diarization Error Rate)**: Maps speaker intervals by temporal overlap matrix computations and calculates miss, false alarm, and confusion rates.

---

### 7.6 `scripts/terminal_smoke_test.py`

Owns offline contract validation and verification.

**Key responsibilities:**
- Executes 11 comprehensive offline unit checks verifying:
  - Correct header parsing (`Location`, `X-Job-Id`).
  - Nested response payload ID parsing.
  - JSON shape warning boundaries.
  - Microphone streaming exception triggers.
- Supports optional `--live` arguments for server health checks.

---

### 7.7 `scripts/run_api_gui.py`

Tkinter-based Graphical User Interface.

**Key responsibilities:**
- Exposes controls for selecting ASR Modes (Batch, Sync, Streaming, YouTube), languages, and parameters.
- Features real-time UI logging and interactive transcription previews.
- Disables/enables options dynamically to match the active engine mode.

---

### 7.8 Redundant OpenAPI Surfaces

These are defined in `openapi.json` but are not part of the core ASR test harness flow.

**STRICTLY OUT OF SCOPE - Do not implement or test these unless explicitly instructed:**
- `/logs`
- `/summarize/meeting`
- `/summarize/speakers`
- `/data/export`, `/data/stats`, `/data/by-device`, `/data/samples`
- `/device/register`, `/device`, `/device/{device_id}`
- `/auth/login`, `/auth/logout`, `/auth/me`
- `/users`, `/users/{user_id}`, `/users/{user_id}/deactivate`
- `/admin/seed`
- `/org/tree`, `/org/units`, `/org/units/{unit_id}`, `/org/units/{unit_id}/members`
- `/bugs`, `/bugs-admin`
- `GET /jobs` (list all jobs)

---

## 8. Dataset Map

| Dataset | Type | Purpose | CSV Columns |
|---------|------|---------|------------|
| `librispeech_test_clean` | ASR | English clean accuracy | `file_path`, `reference_text` |
| `Librispeech_other` | ASR | English noisy accuracy | `file_path`, `reference_text` |
| `vlsp2020_vinai_100h` | ASR | Vietnamese accuracy | `file_path`, `reference_text` |
| `talkbank_callhome` | Diarization | Speaker diarization eval | `file_path`, `timestamps_start`, `timestamps_end`, `speakers` |

---

## 9. What Gets Measured

The active engine measures:
- HTTP status codes and contract compliance validations.
- WER (Word Error Rate) for accuracy datasets.
- DER (Diarization Error Rate) for diarization datasets.
- Latency (submit latency, processing latency, and total latency).
- RTF (Real-Time Factor) for performance scaling.

---

## 10. Codebase Cleanup Checklist

- [x] The old `src/` design layer has been fully removed from the workspace.
- [x] OpenAPI-only admin/data/auth endpoints are ignored.
- [x] `/summarize/meeting` support has been removed.
- [x] Added `scripts/response_utils.py` and `scripts/terminal_smoke_test.py` as fully integrated modules.

---

## 11. Recommended Implementation Priority

### Phase 1: Live Verification & Integration Testing
- Verify ASR Client/Server multipart form custom configurations and response ID mapping against a live server matching the `openapi.json` contract.

### Phase 2: Denoising Preprocessing Validations
- Conduct audio noise profiling and RNNoise/DeepFilterNet evaluations.

### Phase 3: WebSockets Streaming Endpoint Sync
- Coordinate with the platform team to include the streaming route `/api/v1/asr/stream` inside `openapi.json`.

### Phase 4: Hot-Words & Vocabulary Boosting
- Add support for `/api/v1/asr/vocabulary` configurations when backend capabilities are finalized.

### Phase 5: Advanced Edge Cases
- Incorporate assertions checking corrupt audios and PII redactions.

---

## 12. Why This Organization

1. **`scripts/` is active** — Handles all pipeline orchestration, GUI triggers, metrics, and logs.
2. **Modular Utilities** — Parsing, mathematics, and data loaders are clearly segmented to keep the test engine lean and maintainable.
3. **OpenAPI-Driven** — Client actions and validation rules directly match `openapi.json` parameters.

---

## 13. When to Update This File

Update when:
- A new file/utility is added under `scripts/`.
- Endpoint parameters are added/modified in `openapi.json`.
- Roadmap elements are fully integrated into the code.
- Cleanup items are finalized.

---

## 14. Minimal Summary

The repo is a **functional, hardened test harness** for ASR API validation. The active scripts are solid, modular, and directly aligned with the server's `openapi.json` contract. Future iterations should focus on integration testing and resolving the WebSocket schema alignment.