"""Terminal smoke tests for ASR harness (offline + optional live checks)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Tuple

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests

from scripts.api_client import (
    ApiClient,
    _validate_job_submit_contract,
    _validate_transcribe_contract,
    _validate_youtube_contract,
)
from scripts.response_utils import extract_job_id_from_response


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}")


def _build_response(
    *,
    status_code: int,
    json_body: Any | None = None,
    text: str | None = None,
    headers: Dict[str, str] | None = None,
) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response.headers = headers or {}
    if json_body is not None:
        response._content = json.dumps(json_body).encode("utf-8")
        response.headers.setdefault("Content-Type", "application/json")
    else:
        response._content = (text or "").encode("utf-8")
    response.encoding = "utf-8"
    return response


def _record(results: List[Tuple[str, bool, str]], name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    status = "PASS" if ok else "FAIL"
    suffix = f" - {detail}" if detail else ""
    _log(f"[{status}] {name}{suffix}")


def run_offline_tests() -> bool:
    _log("Running offline edge-case tests")
    results: List[Tuple[str, bool, str]] = []

    # Job submit contract: job id in JSON
    resp = _build_response(status_code=202, json_body={"job_id": "job_123"})
    status, message = _validate_job_submit_contract(resp)
    _record(results, "job_submit_json_job_id", status == "passed", f"{status}:{message}")

    # Job submit contract: job id in headers only
    resp = _build_response(status_code=202, text="", headers={"Location": "/jobs/job_456"})
    status, message = _validate_job_submit_contract(resp)
    _record(results, "job_submit_header_job_id", status == "passed", f"{status}:{message}")

    # Job submit contract: missing job id
    resp = _build_response(status_code=202, json_body={"status": "queued"})
    status, message = _validate_job_submit_contract(resp)
    _record(results, "job_submit_missing_job_id", status == "failed", f"{status}:{message}")

    # Transcribe contract: invalid json
    resp = _build_response(status_code=200, text="not json")
    status, message = _validate_transcribe_contract(resp)
    _record(results, "transcribe_invalid_json", status == "failed", f"{status}:{message}")

    # Transcribe contract: minimal json (warning)
    resp = _build_response(status_code=200, json_body={"status": "ok"})
    status, message = _validate_transcribe_contract(resp)
    _record(results, "transcribe_minimal_json", status == "warning", f"{status}:{message}")

    # Transcribe contract: transcript present
    resp = _build_response(status_code=200, json_body={"text": "hello"})
    status, message = _validate_transcribe_contract(resp)
    _record(results, "transcribe_with_text", status == "passed", f"{status}:{message}")

    # YouTube contract: job id in headers
    resp = _build_response(status_code=202, text="", headers={"X-Job-Id": "yt_001"})
    status, message = _validate_youtube_contract(resp)
    _record(results, "youtube_header_job_id", status == "passed", f"{status}:{message}")

    # YouTube contract: transcript present
    resp = _build_response(status_code=200, json_body={"text": "yt transcript"})
    status, message = _validate_youtube_contract(resp)
    _record(results, "youtube_with_text", status == "passed", f"{status}:{message}")

    # Extract job id from nested payload
    payload = {"data": {"job": {"job_id": "nested_789"}}}
    resp = _build_response(status_code=200, json_body=payload)
    found = extract_job_id_from_response(resp, payload)
    _record(results, "extract_job_id_nested", found == "nested_789", f"found={found}")

    # YouTube client validation: missing URL
    try:
        client = ApiClient(base_url="https://example.com", jwt_token="", verify_tls=True, request_timeout_sec=5)
        client.transcribe_youtube("")
        _record(results, "youtube_missing_url", False, "expected ValueError")
    except ValueError:
        _record(results, "youtube_missing_url", True)
    except Exception as exc:  # pragma: no cover
        _record(results, "youtube_missing_url", False, f"unexpected {exc}")

    # Microphone streaming: missing endpoint should error before opening mic
    endpoint_backup = os.getenv("ASR_STREAM_ENDPOINT")
    try:
        if "ASR_STREAM_ENDPOINT" in os.environ:
            del os.environ["ASR_STREAM_ENDPOINT"]
        client = ApiClient(base_url="https://example.com", jwt_token="", verify_tls=True, request_timeout_sec=5)
        try:
            import threading

            client.stream_microphone(
                session_id="sess_test",
                language="vi",
                diarization_enabled=False,
                stop_event=threading.Event(),
                log_sink=_log,
            )
            _record(results, "stream_mic_no_endpoint", False, "expected RuntimeError")
        except RuntimeError:
            _record(results, "stream_mic_no_endpoint", True)
    finally:
        if endpoint_backup is not None:
            os.environ["ASR_STREAM_ENDPOINT"] = endpoint_backup

    failed = [name for name, ok, _ in results if not ok]
    _log(f"Offline tests: {len(results) - len(failed)}/{len(results)} passed")
    if failed:
        _log(f"Failed cases: {', '.join(failed)}")
    return not failed


def run_live_tests(base_url: str, jwt_token: str, verify_tls: bool, youtube_url: str) -> bool:
    if not base_url:
        _log("Live tests skipped: base_url is empty")
        return True

    client = ApiClient(base_url=base_url, jwt_token=jwt_token, verify_tls=verify_tls, request_timeout_sec=30)
    healthy, status_code, message = client.health_check()
    _log(f"[LIVE] health_check status={status_code} ok={healthy} msg={message}")
    if not healthy:
        return False

    if youtube_url:
        _log(f"[LIVE] transcribe_youtube url={youtube_url}")
        response, elapsed_ms, contract_status, contract_message = client.transcribe_youtube_contract(youtube_url)
        _log(
            f"[LIVE] youtube status={response.status_code} contract={contract_status}:{contract_message} elapsed_ms={elapsed_ms:.1f}"
        )

    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="ASR terminal smoke tests")
    parser.add_argument("--live", action="store_true", help="Run live health/youtube checks")
    parser.add_argument("--base-url", default=os.getenv("ASR_BASE_URL", ""), help="Base URL for live checks")
    parser.add_argument("--jwt", default=os.getenv("ASR_JWT_TOKEN", ""), help="JWT token for live checks")
    parser.add_argument("--verify-tls", action="store_true", help="Verify TLS for live checks")
    parser.add_argument("--youtube-url", default="", help="YouTube URL for live check")
    args = parser.parse_args()

    offline_ok = run_offline_tests()
    live_ok = True
    if args.live:
        live_ok = run_live_tests(args.base_url, args.jwt, args.verify_tls, args.youtube_url)

    if offline_ok and live_ok:
        _log("All requested tests completed")
        return 0

    _log("Some tests failed")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
