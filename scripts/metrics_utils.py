"""Pure metric helpers for ASR evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations, permutations
from typing import Any, Dict, List, Optional, Tuple

from jiwer import (
    Compose,
    ReduceToListOfListOfWords,
    RemoveMultipleSpaces,
    RemovePunctuation,
    Strip,
    ToLowerCase,
    process_words,
)

TRANSCRIPT_SPEAKER_PREFIX = re.compile(r"(?m)^\s*[A-Za-z_][A-Za-z0-9_\-]{0,40}:\s+")
TEXT_TRANSFORM = Compose(
    [ToLowerCase(), RemovePunctuation(), RemoveMultipleSpaces(), Strip(), ReduceToListOfListOfWords()]
)


@dataclass(frozen=True)
class WERMetrics:
    value: float
    total_words: int
    substitutions: int
    deletions: int
    insertions: int


def normalize_text_for_wer(text: str) -> str:
    if not text:
        return ""
    cleaned_lines: List[str] = []
    for line in text.splitlines():
        cleaned_lines.append(TRANSCRIPT_SPEAKER_PREFIX.sub("", line).strip())
    return " ".join(part for part in cleaned_lines if part).replace("\u00a0", " ")


def compute_wer_metrics(references: List[str], hypotheses: List[str]) -> WERMetrics:
    if len(references) != len(hypotheses):
        raise ValueError(f"References and hypotheses must have same length: {len(references)} vs {len(hypotheses)}")
    if not references:
        raise ValueError("Empty reference list")

    total_words = 0
    total_substitutions = 0
    total_deletions = 0
    total_insertions = 0

    for reference_text, hypothesis_text in zip(references, hypotheses):
        reference_value = normalize_text_for_wer(reference_text)
        hypothesis_value = normalize_text_for_wer(hypothesis_text)

        output = process_words(
            reference_value,
            hypothesis_value,
            truth_transform=TEXT_TRANSFORM,
            hypothesis_transform=TEXT_TRANSFORM,
        )

        total_words += int(getattr(output, "reference_length", 0))
        total_substitutions += int(getattr(output, "substitutions", 0))
        total_deletions += int(getattr(output, "deletions", 0))
        total_insertions += int(getattr(output, "insertions", 0))

    total_errors = total_substitutions + total_deletions + total_insertions
    value = 0.0 if total_words <= 0 else float(total_errors) / float(total_words)

    return WERMetrics(
        value=value,
        total_words=total_words,
        substitutions=total_substitutions,
        deletions=total_deletions,
        insertions=total_insertions,
    )


def _coerce_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _normalize_speaker_label(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    return re.sub(r"\s+", "_", text)


def _build_reference_segments(starts: List[Any], ends: List[Any], speakers: List[Any]) -> List[Tuple[float, float, str]]:
    count = min(len(starts), len(ends))
    segments: List[Tuple[float, float, str]] = []
    for idx in range(count):
        start = _coerce_float(starts[idx])
        end = _coerce_float(ends[idx])
        if start is None or end is None or end <= start:
            continue
        speaker = "speaker_unknown"
        if idx < len(speakers) and str(speakers[idx]).strip():
            speaker = _normalize_speaker_label(speakers[idx])
        segments.append((start, end, speaker))
    return segments


def _build_hyp_segments(api_segments: List[Dict[str, Any]]) -> List[Tuple[float, float, str]]:
    segments: List[Tuple[float, float, str]] = []
    for item in api_segments:
        if not isinstance(item, dict):
            continue
        start = _coerce_float(item.get("start"))
        end = _coerce_float(item.get("end"))
        if start is None or end is None or end <= start:
            continue
        speaker = _normalize_speaker_label(item.get("speaker") or "speaker_unknown")
        segments.append((start, end, speaker))
    return segments


def _speaker_at_time(segments: List[Tuple[float, float, str]], t: float) -> Optional[str]:
    for start, end, speaker in segments:
        if start <= t < end:
            return speaker
    return None


def _segment_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _build_overlap_matrix(
    ref_segments: List[Tuple[float, float, str]],
    hyp_segments: List[Tuple[float, float, str]],
) -> Dict[Tuple[str, str], float]:
    matrix: Dict[Tuple[str, str], float] = {}
    for r_start, r_end, r_spk in ref_segments:
        for h_start, h_end, h_spk in hyp_segments:
            overlap = _segment_overlap(r_start, r_end, h_start, h_end)
            if overlap <= 0:
                continue
            key = (h_spk, r_spk)
            matrix[key] = matrix.get(key, 0.0) + overlap
    return matrix


def _best_hyp_to_ref_mapping(
    ref_labels: List[str],
    hyp_labels: List[str],
    overlap_matrix: Dict[Tuple[str, str], float],
) -> Dict[str, str]:
    if not ref_labels or not hyp_labels:
        return {}

    if len(ref_labels) == 1:
        only_ref = ref_labels[0]
        return {hyp: only_ref for hyp in hyp_labels}

    if len(ref_labels) > 7 or len(hyp_labels) > 7:
        mapping: Dict[str, str] = {}
        for hyp in hyp_labels:
            best_ref = ""
            best_score = -1.0
            for ref in ref_labels:
                score = overlap_matrix.get((hyp, ref), 0.0)
                if score > best_score:
                    best_ref = ref
                    best_score = score
            if best_ref:
                mapping[hyp] = best_ref
        return mapping

    best_mapping: Dict[str, str] = {}
    best_score = -1.0

    ref_count = len(ref_labels)
    hyp_count = len(hyp_labels)
    assign_size = min(ref_count, hyp_count)

    for hyp_subset in combinations(hyp_labels, assign_size):
        for ref_perm in permutations(ref_labels, assign_size):
            mapping = {hyp_subset[i]: ref_perm[i] for i in range(assign_size)}
            score = 0.0
            for hyp, ref in mapping.items():
                score += overlap_matrix.get((hyp, ref), 0.0)
            if score > best_score:
                best_score = score
                best_mapping = mapping

    if not best_mapping:
        return {}

    for hyp in hyp_labels:
        if hyp not in best_mapping:
            best_ref = ""
            best_local = -1.0
            for ref in ref_labels:
                score = overlap_matrix.get((hyp, ref), 0.0)
                if score > best_local:
                    best_local = score
                    best_ref = ref
            if best_ref:
                best_mapping[hyp] = best_ref

    return best_mapping


def compute_der_from_intervals(
    expected_starts: List[Any],
    expected_ends: List[Any],
    expected_speakers: List[Any],
    api_segments: List[Dict[str, Any]],
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    ref_segments = _build_reference_segments(expected_starts, expected_ends, expected_speakers)
    hyp_segments = _build_hyp_segments(api_segments)

    if not ref_segments:
        return None, None, None, None

    if not hyp_segments:
        ref_total = sum(end - start for start, end, _ in ref_segments)
        if ref_total <= 0:
            return None, None, None, None
        return 1.0, 1.0, 0.0, 0.0

    ref_labels = sorted({speaker for _, _, speaker in ref_segments})
    hyp_labels = sorted({speaker for _, _, speaker in hyp_segments})
    overlap_matrix = _build_overlap_matrix(ref_segments, hyp_segments)
    mapping = _best_hyp_to_ref_mapping(ref_labels, hyp_labels, overlap_matrix)

    boundaries = sorted(
        {
            *[start for start, _, _ in ref_segments],
            *[end for _, end, _ in ref_segments],
            *[start for start, _, _ in hyp_segments],
            *[end for _, end, _ in hyp_segments],
        }
    )

    if len(boundaries) < 2:
        return None, None, None, None

    miss = 0.0
    false_alarm = 0.0
    confusion = 0.0
    ref_total = 0.0

    for idx in range(len(boundaries) - 1):
        start = boundaries[idx]
        end = boundaries[idx + 1]
        if end <= start:
            continue

        mid = (start + end) / 2.0
        duration = end - start

        ref_spk = _speaker_at_time(ref_segments, mid)
        hyp_spk_raw = _speaker_at_time(hyp_segments, mid)
        hyp_spk = mapping.get(hyp_spk_raw, hyp_spk_raw) if hyp_spk_raw else None

        if ref_spk is None and hyp_spk is None:
            continue
        if ref_spk is None and hyp_spk is not None:
            false_alarm += duration
            continue
        if ref_spk is not None:
            ref_total += duration
            if hyp_spk is None:
                miss += duration
            elif hyp_spk != ref_spk:
                confusion += duration

    if ref_total <= 0:
        return None, None, None, None

    der = (miss + false_alarm + confusion) / ref_total
    return (
        round(der, 6),
        round(miss / ref_total, 6),
        round(false_alarm / ref_total, 6),
        round(confusion / ref_total, 6),
    )