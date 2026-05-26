"""Utilities for robust extraction of identifiers and common response parsing helpers."""
from __future__ import annotations

from typing import Any, Dict, Optional

import json
import requests

from scripts.test_models_and_reports import _extract_job_id as _extract_job_id_from_payload


_HEADER_CANDIDATES = ("Location", "X-Job-Id", "Job-Id", "Job-ID", "X-Meeting-Id", "Meeting-Id")


def _extract_job_id_from_headers(response: requests.Response) -> str:
    for header_name in _HEADER_CANDIDATES:
        header_value = response.headers.get(header_name, "")
        if not header_value:
            continue
        header_value = header_value.strip()
        # Strip query params, trailing slashes, take last path component
        candidate = header_value.split("?", 1)[0].rstrip("/").split("/")[-1].strip()
        if candidate:
            return candidate
    return ""


def extract_job_id_from_response(response: requests.Response, payload: Optional[Dict[str, Any]] = None) -> str:
    """Attempt to extract a job/meeting id from response headers or JSON payload.

    Order:
    1. Provided payload dict (flat or nested) via `_extract_job_id_from_payload`
    2. Response JSON parsed from body (if payload not provided)
    3. Response headers (Location, X-Job-Id, ...)

    Returns empty string if not found.
    """
    # 1. payload param (already-parsed JSON)
    if isinstance(payload, dict):
        found = _extract_job_id_from_payload(payload)
        if found:
            return found

    # 2. attempt to parse JSON body
    try:
        body_text = response.text.strip()
        if body_text:
            parsed = response.json()
            if isinstance(parsed, dict):
                found = _extract_job_id_from_payload(parsed)
                if found:
                    return found
    except Exception:
        # ignore parse errors; fall through to headers
        pass

    # 3. headers
    found = _extract_job_id_from_headers(response)
    if found:
        return found

    return ""
